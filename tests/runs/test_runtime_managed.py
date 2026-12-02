"""Task 3: auto_size wiring, ``backend.resolved`` and the fp8 KV policy.

Zero GPU: the probe is monkeypatched and the model footprints come from the
metadata-only checkpoint fixtures, so the assembly contract (explicit values
win, impossible declarations fail with the available number, auto_size=False
skips the probe entirely) is pinned without a card.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import pytest

from eyas.backends.probe import DeviceInfo
from eyas.backends.sizing import SizingConflict
from eyas.backends.supervisor import ServeSpec
from eyas.core.objective import Objective
from eyas.engine.runtime import (
    _config_identity,
    build_context_from_config,
    resolve_managed,
    run_experiment,
)
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "checkpoints"
Q2B = FIXTURES / "q2b_bf16"
Q9B = FIXTURES / "q9b_bf16"
Q27B_INT4 = FIXTURES / "q27b_int4"


def _dev(
    total_gb: float,
    *,
    name: str = "NVIDIA L20",
    sm: int = 92,
    cap: tuple[int, int] = (8, 9),
) -> DeviceInfo:
    return DeviceInfo(0, name, total_gb, total_gb, sm, cap)


def _probe_to(device: DeviceInfo):
    def _probe(visible: str | None = None):
        return [device]

    return _probe


def _section(model_path: Path, **params: object) -> dict:
    return {
        "name": "vllm",
        "params": {"model_path": str(model_path), **params},
    }


def test_explicit_sequences_win_and_are_marked(monkeypatch) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(8, sm=34)))
    spec, client, _timeout, profile = resolve_managed(
        _section(Q2B, gpu_memory_utilization=0.9, max_num_seqs=4, max_inflight=9)
    )
    assert spec.max_num_seqs == 4
    assert profile is not None and profile.sources["max_num_seqs"] == "declared"
    assert spec.kv_cache_dtype == "fp8"  # derived: 8 GB is tight, card is >= 8.9
    assert client["max_inflight"] == 9


def test_conflicting_sequences_fail_with_the_available_number(monkeypatch) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(8, sm=34)))
    with pytest.raises(SizingConflict) as exc:
        resolve_managed(_section(Q2B, gpu_memory_utilization=0.9, max_num_seqs=512))
    assert exc.value.available == 5
    assert "max_num_seqs=512" in str(exc.value)
    assert "5" in str(exc.value)


def test_assembly_surfaces_the_conflict(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    cfg = _cfg(Q9B, max_num_seqs=512)
    with pytest.raises(SizingConflict):
        build_context_from_config(cfg, supervisor=object(), run_dir=tmp_path)


def test_auto_size_false_skips_the_probe(monkeypatch) -> None:
    def _boom(visible: str | None = None):
        raise AssertionError("probe must not run when auto_size is false")

    monkeypatch.setattr("eyas.backends.probe.probe_devices", _boom)
    section = _section(Q2B, auto_size=False, gpu_memory_utilization=0.5)
    spec, _client, _timeout, profile = resolve_managed(section)
    assert profile is None
    assert "resolved" not in section
    assert spec == ServeSpec(model_path=str(Q2B), gpu_memory_utilization=0.5)


def test_auto_size_false_still_requires_utilization() -> None:
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        resolve_managed(_section(Q2B, auto_size=False))


def test_explicit_sizing_fields_reach_the_spec(monkeypatch) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    spec, _client, _timeout, profile = resolve_managed(
        _section(
            Q9B,
            gpu_memory_utilization=0.8,
            max_model_len=4096,
            max_num_seqs=8,
            max_num_batched_tokens=4096,
            kv_cache_dtype="fp16",
        )
    )
    assert (spec.max_model_len, spec.max_num_seqs, spec.max_num_batched_tokens) == (4096, 8, 4096)
    assert spec.kv_cache_dtype == "fp16"
    assert profile is not None and profile.sources["max_model_len"] == "declared"


def test_tight_ada_card_gets_fp8_and_says_so(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger="eyas")
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    spec, _client, _timeout, profile = resolve_managed(_section(Q9B, gpu_memory_utilization=0.9))
    assert spec.kv_cache_dtype == "fp8"
    assert profile is not None and profile.sources["kv_cache_dtype"] == "derived"
    assert any("fp8 KV" in record.message for record in caplog.records)


def test_v100_keeps_fp16_and_records_the_skip(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger="eyas")
    v100 = _dev(32, name="V100-32G", sm=80, cap=(7, 0))
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(v100))
    spec, _client, _timeout, profile = resolve_managed(
        _section(Q27B_INT4, gpu_memory_utilization=0.9)
    )
    assert spec.kv_cache_dtype == "auto"
    assert profile is not None and any("skipped" in note for note in profile.notes)
    assert any("skipped" in record.message for record in caplog.records)


def test_resolved_block_is_written_on_the_backend_section(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    section = _section(Q9B, gpu_memory_utilization=0.9)
    resolve_managed(section)
    resolved = section["resolved"]
    payload = json.loads(json.dumps(resolved))  # must be JSON-safe for the dump
    assert payload["device"]["name"] == "NVIDIA L20"
    assert payload["profile"]["max_model_len"] == 8192
    assert payload["profile"]["sources"]["max_num_seqs"] == "derived"
    assert payload["profile"]["cell_parallel"] == 2


def test_config_fingerprint_ignores_the_resolved_block() -> None:
    cfg = _cfg(Q9B, gpu_memory_utilization=0.9)
    cfg["backends"] = {
        "aux": {"name": "vllm", "params": {"model_path": str(Q9B), "gpu_memory_utilization": 0.5}}
    }
    before = _config_identity(cfg)
    cfg["backend"]["resolved"] = {"profile": {"max_num_seqs": 42}, "sources": {}}
    cfg["backends"]["aux"]["resolved"] = {"profile": {"max_num_seqs": 7}}
    assert _config_identity(cfg) == before


@register_task("toy_managed_run")
class _ToyManagedRun(Task):
    name = "toy_managed_run"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify."

    def load_split(self, split: str) -> Sequence[Sample]:
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt: str, sample: Sample, variant: Variant):
        from eyas.backends.base import ChatRequest, system_message, user_message

        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


def _cfg(model_path: Path, **params: object) -> dict:
    return {
        "run": {"name": "managed_auto", "seed": 0},
        "task": {"name": "toy_managed_run", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": _section(model_path, **params),
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "raw"},
    }


def test_run_config_json_keeps_the_resolved_block(tmp_path: Path) -> None:
    _reset()
    try:
        cfg = _cfg(Q9B, auto_size=False, gpu_memory_utilization=0.5)
        cfg["backend"] = {"name": "mock", "params": {"responses": ["cat"], "cycle": True}}
        cfg["backend"]["resolved"] = {"sources": {"max_num_seqs": "declared"}, "x": 1}
        run_experiment(cfg, output_dir=tmp_path)
        payload = json.loads((tmp_path / "run_config.json").read_text())
        assert payload["backend"]["resolved"]["sources"]["max_num_seqs"] == "declared"
    finally:
        _reset()


class _FakeServe:
    def __init__(self) -> None:
        self.base_url = "http://127.0.0.1:9/v1/"
        self.served_model = "q9b"
        self.calibration = None


class _FakeSupervisor:
    def __init__(self) -> None:
        self.serve = _FakeServe()
        self.spec = None

    def ensure(self, spec):
        self.spec = spec
        return self.serve


def _chat_ok(_request):
    import httpx

    return httpx.Response(
        200,
        json={
            "id": "c1",
            "choices": [
                {"message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _managed_backend(section, monkeypatch):
    import httpx

    from eyas.engine.runtime import _build_managed_backend

    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    section["params"]["transport"] = httpx.MockTransport(_chat_ok)
    supervisor = _FakeSupervisor()
    return _build_managed_backend(section, supervisor), section, supervisor


def test_calibration_runs_fifty_requests_and_records_the_window(monkeypatch) -> None:
    hits = []

    def counting(request):
        hits.append(request)
        return _chat_ok(request)

    import httpx

    section = _section(Q9B, gpu_memory_utilization=0.9)
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    section["params"]["transport"] = httpx.MockTransport(counting)
    backend = __import__("eyas.engine.runtime", fromlist=["_build_managed_backend"])
    backend = backend._build_managed_backend(section, _FakeSupervisor())
    assert len(hits) == 50
    calibration = section["resolved"]["calibration"]
    assert calibration["recommended_inflight"] >= 1
    assert calibration["failed"] == 0
    assert section["resolved"]["profile"]["sources"]["max_inflight"] == "calibrated"
    assert backend.max_inflight == calibration["recommended_inflight"]


def test_calibration_can_be_disabled(monkeypatch) -> None:
    def _boom(_request):
        raise AssertionError("calibrate: false must not send traffic")

    import httpx

    section = _section(Q9B, gpu_memory_utilization=0.9, calibrate=False)
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    section["params"]["transport"] = httpx.MockTransport(_boom)
    runtime = __import__("eyas.engine.runtime", fromlist=["_build_managed_backend"])
    runtime._build_managed_backend(section, _FakeSupervisor())
    assert "calibration" not in section["resolved"]


def test_explicit_inflight_survives_calibration(monkeypatch) -> None:
    section = _section(Q9B, gpu_memory_utilization=0.9, max_inflight=9)
    backend, section, _supervisor = _managed_backend(section, monkeypatch)
    assert section["resolved"]["calibration"]["recommended_inflight"] >= 1
    assert section["resolved"]["profile"]["sources"]["max_inflight"] == "declared"
    assert backend.max_inflight == 9


def test_calibration_failure_only_warns(monkeypatch, caplog) -> None:
    def _refuse(_request):
        import httpx

        return httpx.Response(500, text="boom")

    import httpx

    section = _section(Q9B, gpu_memory_utilization=0.9)
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _probe_to(_dev(48)))
    section["params"]["transport"] = httpx.MockTransport(_refuse)
    runtime = __import__("eyas.engine.runtime", fromlist=["_build_managed_backend"])
    backend = runtime._build_managed_backend(section, _FakeSupervisor())
    assert "calibration" not in section["resolved"]
    assert backend.max_inflight >= 1
