"""M1-T2: ``vllm-managed`` assembly — a supervised serve becomes an OpenAI client.

Zero GPU: a fake supervisor stands in for ServeSupervisor, so these tests pin
the runtime's parsing contract (required model_path / gpu_memory_utilization,
the 0.95 budget gate at assembly, serve_args passthrough, open-kwargs policy
for the client half) and the run-owned supervisor lifecycle in
_assemble_parts / _release_parts. The real serve launch/health contract lives
in tests/backends/test_supervisor.py (T1).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from eyas.backends.base import ChatRequest, ChatResponse, system_message, user_message
from eyas.backends.normalize import NormalizingBackend
from eyas.backends.openai_api import OpenAIBackend
from eyas.backends.supervisor import ServeSpec
from eyas.core.objective import Objective
from eyas.engine.runtime import (
    _assemble_parts,
    _release_parts,
    _RunParts,
    build_context_from_config,
)
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant


@pytest.fixture(autouse=True)
def _isolated_logging():
    _reset()
    yield
    _reset()


@register_task("toy_managed")
class ToyManaged(Task):
    name = "toy_managed"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify the animal."

    def load_split(self, split: str) -> Sequence[Sample]:
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response: ChatResponse, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


class FakeSupervisor:
    """Records ensure() specs; hands back a fixed fake serve. No processes."""

    def __init__(self) -> None:
        self.specs: list[ServeSpec] = []
        self.stopped = 0

    def ensure(self, spec: ServeSpec) -> SimpleNamespace:
        self.specs.append(spec)
        return SimpleNamespace(base_url="http://127.0.0.1:8123/v1/", served_model="Qwen3.5-2B")

    def stop_all(self) -> None:
        self.stopped += 1


def _cfg(params: dict[str, object]) -> dict[str, object]:
    return {
        "run": {"name": "managed_run", "seed": 0},
        "task": {"name": "toy_managed", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {"name": "vllm-managed", "params": params},
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {
            "name": "cot",
            "params": {"base_prompt": "Classify the animal.", "cot_suffix": "Think step by step."},
        },
    }


def _params(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "model_path": "/models/Qwen3.5-2B",
        "gpu_memory_utilization": 0.5,
    }
    base.update(overrides)
    return base


def _build(params: dict[str, object], supervisor: FakeSupervisor, tmp_path: Path):
    return build_context_from_config(_cfg(params), supervisor=supervisor, run_dir=tmp_path)


def test_missing_gpu_memory_utilization_is_refused(tmp_path):
    sup = FakeSupervisor()
    params = _params()
    del params["gpu_memory_utilization"]
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        _build(params, sup, tmp_path)
    assert sup.specs == []  # refused before any serve is launched


def test_missing_model_path_is_refused(tmp_path):
    sup = FakeSupervisor()
    params = _params()
    del params["model_path"]
    with pytest.raises(ValueError, match="model_path"):
        _build(params, sup, tmp_path)
    assert sup.specs == []


def test_budget_over_cap_is_refused_at_assembly(tmp_path):
    sup = FakeSupervisor()
    with pytest.raises(ValueError, match="0.95"):
        _build(_params(gpu_memory_utilization=0.96), sup, tmp_path)
    assert sup.specs == []


def test_vllm_sugar_assembles_the_managed_path(tmp_path):
    """RULING: backend.name 'vllm' is sugar for 'vllm-managed' — the identical
    supervised-serve assembly, not the deleted in-process engine."""
    sup = FakeSupervisor()
    cfg = _cfg(_params())
    cfg["backend"]["name"] = "vllm"
    ctx = build_context_from_config(cfg, supervisor=sup, run_dir=tmp_path)
    assert len(sup.specs) == 1
    assert isinstance(ctx.evaluator.backend.inner, OpenAIBackend)


def test_vllm_sugar_with_legacy_engine_kwargs_dies_loudly(tmp_path):
    """No silent migration: an old in-process config (engine_kwargs) must fail
    at assembly, not half-apply."""
    sup = FakeSupervisor()
    cfg = _cfg(_params(engine_kwargs={"enforce_eager": True}))
    cfg["backend"]["name"] = "vllm"
    with pytest.raises(TypeError):
        build_context_from_config(cfg, supervisor=sup, run_dir=tmp_path)


def test_vllm_sugar_gets_a_run_owned_supervisor(tmp_path, monkeypatch):
    created: list[FakeSupervisor] = []

    class RecordingSupervisor(FakeSupervisor):
        def __init__(self, run_dir, *, health_timeout_sec=1200.0, **kwargs):
            super().__init__()
            created.append(self)

    import eyas.backends.supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod, "ServeSupervisor", RecordingSupervisor)
    parts = _RunParts()
    cfg = _cfg(_params())
    cfg["backend"]["name"] = "vllm"
    _assemble_parts(cfg, tmp_path, parts)
    assert len(created) == 1
    _release_parts(parts)
    assert created[0].stopped == 1


def test_managed_assembles_openai_client_on_the_supervised_serve(tmp_path, monkeypatch):
    monkeypatch.delenv("EYAS_MAX_INFLIGHT", raising=False)
    sup = FakeSupervisor()
    ctx = _build(
        _params(
            tp_size=2,
            device="0,1",
            serve_args=["--enforce-eager", "--max-num-seqs", "512"],
            serve_timeout_sec=5.0,
            max_inflight=7,
            timeout=12.0,
        ),
        sup,
        tmp_path,
    )
    assert sup.specs == [
        ServeSpec(
            model_path="/models/Qwen3.5-2B",
            gpu_memory_utilization=0.5,
            tp_size=2,
            device="0,1",
            serve_args=("--enforce-eager", "--max-num-seqs", "512"),
        )
    ]
    backend = ctx.evaluator.backend
    assert isinstance(backend, NormalizingBackend)
    core = backend.inner
    assert isinstance(core, OpenAIBackend)
    assert core.base_url == "http://127.0.0.1:8123/v1/"
    assert core.model == "Qwen3.5-2B"
    # client-side params pass through; serve-side params never reach the client
    assert core.max_inflight == 7
    assert core.timeout == 12.0


def test_unknown_param_dies_with_constructor_typeerror(tmp_path):
    sup = FakeSupervisor()
    with pytest.raises(TypeError):
        _build(_params(engine_kwargs={"enforce_eager": True}), sup, tmp_path)


def test_managed_without_supervisor_fails_fast(tmp_path):
    with pytest.raises(RuntimeError, match="supervisor"):
        build_context_from_config(_cfg(_params()), run_dir=tmp_path)


def test_trace_wrap_chain_is_preserved(tmp_path):
    from eyas.runtime.trace import TracedBackend

    sup = FakeSupervisor()
    recorder = SimpleNamespace()  # construction only; no traffic in this test
    ctx = build_context_from_config(
        _cfg(_params()), supervisor=sup, run_dir=tmp_path, trace_recorder=recorder
    )
    backend = ctx.evaluator.backend
    assert isinstance(backend, NormalizingBackend)
    assert isinstance(backend.inner, TracedBackend)
    assert isinstance(backend.inner.inner, OpenAIBackend)


def _spec_key(path: str = "/models/Qwen3.5-2B", gmu: float = 0.5) -> str:
    return ServeSpec(model_path=path, gpu_memory_utilization=gmu).key()


def _attached(**overrides: object):
    from eyas.backends.attach import AttachedServe

    fields: dict[str, object] = {
        "spec_key": _spec_key(),
        "base_url": "http://127.0.0.1:8401/v1/",
        "served_model": "Qwen3.5-2B",
        "model_path": "/models/Qwen3.5-2B",
        "device": None,
        "gpu_memory_utilization": 0.5,
        "tp_size": 1,
        "port": 8401,
        "log": "/tmp/attach/serve.log",
        "started_at": 1000.0,
    }
    fields.update(overrides)
    return AttachedServe(**fields)


def test_attach_hit_rides_the_parent_serve_without_a_supervisor(tmp_path):
    """Parallel child: a spec-key hit points the client at the parent's
    base_url — no supervisor needed, no serve launched."""
    sup = FakeSupervisor()
    ctx = build_context_from_config(
        _cfg(_params()), supervisor=sup, run_dir=tmp_path, attach={_spec_key(): _attached()}
    )
    assert sup.specs == []  # ensure never called
    core = ctx.evaluator.backend.inner
    assert isinstance(core, OpenAIBackend)
    assert core.base_url == "http://127.0.0.1:8401/v1/"
    assert core.model == "Qwen3.5-2B"


def test_attach_miss_keeps_the_supervisor_requirement(tmp_path):
    sup = FakeSupervisor()
    with pytest.raises(RuntimeError, match="supervisor"):
        build_context_from_config(
            _cfg(_params()),
            run_dir=tmp_path,
            attach={_spec_key(path="/models/Other-2B"): _attached()},
        )
    assert sup.specs == []


def test_attach_hit_skips_the_budget_preflight(tmp_path):
    """The parent already budget-checked every distinct spec; a child riding
    it must not re-run the check (and must not refuse its own declared 0.96)."""
    ctx = build_context_from_config(
        _cfg(_params(gpu_memory_utilization=0.96)),
        run_dir=tmp_path,
        attach={_spec_key(gmu=0.96): _attached(gpu_memory_utilization=0.96)},
    )
    assert isinstance(ctx.evaluator.backend.inner, OpenAIBackend)


def test_assembly_attaches_without_creating_a_supervisor(tmp_path, monkeypatch):
    """A child process with the parent snapshot in the environment must never
    construct a ServeSupervisor nor stop anything at release."""
    import json
    from dataclasses import asdict

    monkeypatch.setenv("EYAS_ATTACH_SERVES", json.dumps([asdict(_attached())]))
    import eyas.backends.supervisor as supervisor_mod

    monkeypatch.setattr(
        supervisor_mod,
        "ServeSupervisor",
        lambda *a, **k: pytest.fail("attach must not self-launch"),
    )
    parts = _RunParts()
    _assemble_parts(_cfg(_params()), tmp_path, parts)
    assert parts.supervisor is None
    assert parts.attached is not None
    assert isinstance(parts.ctx.evaluator.backend.inner, OpenAIBackend)
    _release_parts(parts)  # nothing owned; must not raise


def test_assembly_creates_run_owned_supervisor_and_release_stops_it(tmp_path, monkeypatch):
    created: list[FakeSupervisor] = []

    class RecordingSupervisor(FakeSupervisor):
        def __init__(self, run_dir, *, health_timeout_sec=1200.0, **kwargs):
            super().__init__()
            self.run_dir = run_dir
            self.health_timeout_sec = health_timeout_sec
            created.append(self)

    import eyas.backends.supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod, "ServeSupervisor", RecordingSupervisor)
    parts = _RunParts()
    cfg = _cfg(_params(serve_timeout_sec=5.0))
    _assemble_parts(cfg, tmp_path, parts)
    assert len(created) == 1
    sup = created[0]
    assert sup.run_dir == tmp_path
    assert sup.health_timeout_sec == 5.0
    assert parts.supervisor is sup
    assert len(sup.specs) == 1
    assert sup.stopped == 0
    _release_parts(parts)
    assert sup.stopped == 1
    # idempotent release path: a second release must not double-stop
    _release_parts(parts)
    assert sup.stopped == 1


def test_assembly_defaults_serve_timeout_to_1200(tmp_path, monkeypatch):
    created: list[FakeSupervisor] = []

    class RecordingSupervisor(FakeSupervisor):
        def __init__(self, run_dir, *, health_timeout_sec=1200.0, **kwargs):
            super().__init__()
            self.health_timeout_sec = health_timeout_sec
            created.append(self)

    import eyas.backends.supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod, "ServeSupervisor", RecordingSupervisor)
    parts = _RunParts()
    _assemble_parts(_cfg(_params()), tmp_path, parts)
    assert created[0].health_timeout_sec == 1200.0
    _release_parts(parts)
