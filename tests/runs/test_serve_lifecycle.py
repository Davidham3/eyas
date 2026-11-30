"""M1-T3: serve lifecycle across runs — sweep/plan reuse, full-path teardown,
and the serves echo in result.json / status.json.

Zero GPU / zero network: the supervisor is the REAL ServeSupervisor wired
with T1's spawn/probe fakes, and the OpenAI client rides an httpx
MockTransport passed through backend params — so the full run loop executes
against a canned serve while launch/reuse/teardown stay the real logic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

import eyas.backends.supervisor as supervisor_mod
from eyas.backends.base import ChatRequest, ChatResponse, system_message, user_message
from eyas.backends.supervisor import ServeSupervisor
from eyas.core.objective import Objective
from eyas.engine.runtime import run_experiment, run_plan, run_sweep
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant
from tests.backends.test_supervisor import SpawnRecorder


@pytest.fixture(autouse=True)
def _isolated_logging():
    _reset()
    yield
    _reset()


@register_task("toy_serve_lc")
class ToyServeLC(Task):
    name = "toy_serve_lc"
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


def _handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "cmpl-1",
            "choices": [
                {"message": {"role": "assistant", "content": "cat"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


def _managed_cfg(
    name: str, model_path: str = "/models/Qwen3.5-2B", budget: float = 0.4
) -> dict[str, object]:
    return {
        "run": {"name": name, "seed": 0},
        "task": {"name": "toy_serve_lc", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {
            "name": "vllm-managed",
            "params": {
                "model_path": model_path,
                "gpu_memory_utilization": budget,
                "transport": httpx.MockTransport(_handler),
            },
        },
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {
            "name": "cot",
            "params": {"base_prompt": "Classify the animal.", "cot_suffix": "Think step by step."},
        },
    }


@pytest.fixture
def fake_serves(monkeypatch):
    """Every ServeSupervisor the runtime creates is the real class wired with
    one shared SpawnRecorder — launch counts and proc liveness stay real."""
    spawn = SpawnRecorder()
    created: list[ServeSupervisor] = []

    def factory(run_dir, **kwargs):
        sup = ServeSupervisor(run_dir, spawn=spawn, probe=lambda url: True, poll_sec=0.01, **kwargs)
        created.append(sup)
        return sup

    monkeypatch.setattr(supervisor_mod, "ServeSupervisor", factory)
    return spawn, created


def _result(run_dir: Path) -> dict:
    return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))


def test_sweep_shared_supervisor_launches_one_serve_for_identical_specs(tmp_path, fake_serves):
    spawn, created = fake_serves
    dirs = run_sweep(
        [_managed_cfg("a"), _managed_cfg("b")], tmp_path / "sweep", share_backends=True
    )
    assert len(created) == 1  # one supervisor for the whole sweep
    assert len(spawn.calls) == 1  # one weight load per model tag
    for run_dir in dirs:
        assert _result(run_dir)["serves"], "each run echoes the serve it rode"
    assert spawn.last.terminated  # sweep finally stopped the shared serve


def test_sweep_distinct_model_paths_launch_two_serves(tmp_path, fake_serves):
    spawn, created = fake_serves
    run_sweep(
        [_managed_cfg("a"), _managed_cfg("b", model_path="/models/Other-2B")],
        tmp_path / "sweep",
        share_backends=True,
    )
    assert len(created) == 1
    assert len(spawn.calls) == 2
    assert spawn.last.terminated


def test_sweep_preflight_refuses_co_resident_budget_overflow(tmp_path, fake_serves):
    spawn, _ = fake_serves
    with pytest.raises(ValueError, match="0.95"):
        run_sweep(
            [
                _managed_cfg("a", budget=0.5),
                _managed_cfg("b", model_path="/models/Other-2B", budget=0.5),
            ],
            tmp_path / "sweep",
            share_backends=True,
        )
    assert spawn.calls == []  # refused before any serve launched


def test_sweep_reused_spec_is_not_double_counted_in_budget(tmp_path, fake_serves):
    spawn, _ = fake_serves
    # identical specs reuse ONE serve, so 0.9 + 0.9 must not read as 1.8
    run_sweep(
        [_managed_cfg("a", budget=0.9), _managed_cfg("b", budget=0.9)],
        tmp_path / "sweep",
        share_backends=True,
    )
    assert len(spawn.calls) == 1


def test_sweep_mid_failure_stops_all_serves(tmp_path, fake_serves):
    spawn, _ = fake_serves
    bad = _managed_cfg("bad")
    bad["task"] = {"name": "no_such_task", "params": {"demos": {"n_shots": 0}}}
    with pytest.raises(KeyError, match="no_such_task"):
        run_sweep([_managed_cfg("a"), bad], tmp_path / "sweep", share_backends=True)
    assert len(spawn.calls) == 1
    assert spawn.last.terminated  # the healthy run's serve must not orphan


def test_sweep_without_share_gives_each_run_its_own_supervisor(tmp_path, fake_serves):
    spawn, created = fake_serves
    run_sweep([_managed_cfg("a"), _managed_cfg("b")], tmp_path / "sweep", share_backends=False)
    assert len(created) == 2
    assert len(spawn.calls) == 2
    assert all(s.table()[0]["status"] == "stopped" for s in created)


def test_shared_supervisor_relaunches_dead_serve_between_runs(tmp_path):
    spawn = SpawnRecorder()
    sup = ServeSupervisor(tmp_path, spawn=spawn, probe=lambda url: True, poll_sec=0.01)
    cfg = _managed_cfg("a")
    run_experiment(cfg, output_dir=tmp_path / "r1", supervisor=sup)
    assert len(spawn.calls) == 1
    first = spawn.last
    assert not first.terminated  # shared: the run must NOT stop it
    first.returncode = 1  # serve dies between runs
    run_experiment(cfg, output_dir=tmp_path / "r2", supervisor=sup)
    assert len(spawn.calls) == 2  # ensure relaunched the dead serve
    sup.stop_all()
    assert spawn.last.terminated


def test_result_json_serves_table_is_complete(tmp_path, fake_serves):
    spawn, _ = fake_serves
    run_experiment(_managed_cfg("a"), output_dir=tmp_path / "r")
    rows = _result(tmp_path / "r")["serves"]
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {
        "model_path",
        "served_model",
        "device",
        "gpu_memory_utilization",
        "tp_size",
        "port",
        "log",
        "status",
        "wall_sec",
    }
    assert row["model_path"] == "/models/Qwen3.5-2B"
    assert row["served_model"] == "Qwen3.5-2B"
    assert row["status"] == "running"  # exported before teardown


def test_status_json_carries_serves_without_schema_bump(tmp_path, fake_serves):
    run_experiment(_managed_cfg("a"), output_dir=tmp_path / "r")
    status = json.loads((tmp_path / "r" / "status.json").read_text(encoding="utf-8"))
    assert status["schema_version"] == 1
    assert status["serves"] and status["serves"][0]["model_path"] == "/models/Qwen3.5-2B"


def test_mock_run_serves_field_present_and_empty(tmp_path):
    cfg = _managed_cfg("mock")
    cfg["backend"] = {"name": "mock", "params": {"responses": ["cat"], "cycle": True}}
    run_experiment(cfg, output_dir=tmp_path / "r")
    assert _result(tmp_path / "r")["serves"] == []
    status = json.loads((tmp_path / "r" / "status.json").read_text(encoding="utf-8"))
    assert status["serves"] == []


def test_run_plan_shares_one_supervisor_and_stops_it(tmp_path, fake_serves):
    spawn, created = fake_serves
    outcomes = run_plan(
        [(_managed_cfg("a"), tmp_path / "p1"), (_managed_cfg("b"), tmp_path / "p2")]
    )
    assert outcomes == {str(tmp_path / "p1"): None, str(tmp_path / "p2"): None}
    assert len(created) == 1
    assert len(spawn.calls) == 1
    assert spawn.last.terminated


def test_child_run_attaches_and_echoes_the_parent_serve(tmp_path, fake_serves, monkeypatch):
    """Parallel child: with the parent's snapshot in the env, the run launches
    no serve and its observations carry the parent's row (status as seen)."""
    import time
    from dataclasses import asdict

    from eyas.backends.attach import AttachedServe
    from eyas.backends.supervisor import ServeSpec

    spawn, created = fake_serves
    cfg = _managed_cfg("child")
    params = cfg["backend"]["params"]
    started = time.time() - 42.0
    serve = AttachedServe(
        spec_key=ServeSpec(
            model_path=params["model_path"],
            gpu_memory_utilization=params["gpu_memory_utilization"],
        ).key(),
        base_url="http://127.0.0.1:8401/v1/",
        served_model="Qwen3.5-2B",
        model_path=params["model_path"],
        device=None,
        gpu_memory_utilization=params["gpu_memory_utilization"],
        tp_size=1,
        port=8401,
        log="/parent/serve/ab12cd34.log",
        started_at=started,
    )
    monkeypatch.setenv("EYAS_ATTACH_SERVES", json.dumps([asdict(serve)]))
    run_experiment(cfg, output_dir=tmp_path / "child")

    assert created == []  # no supervisor constructed
    assert spawn.calls == []  # no serve launched
    rows = _result(tmp_path / "child")["serves"]
    assert len(rows) == 1
    assert rows[0]["log"] == "/parent/serve/ab12cd34.log"
    assert rows[0]["status"] == "running"  # parent's serve, observed not owned
    assert rows[0]["wall_sec"] >= 42.0
    status = json.loads((tmp_path / "child" / "status.json").read_text(encoding="utf-8"))
    assert status["serves"] and status["serves"][0]["port"] == 8401


def _routing_cfg(routing: dict[str, str] | None) -> dict[str, object]:
    cfg = _managed_cfg("routing_echo")
    cfg["backend"] = {"name": "mock", "params": {"responses": ["cat"], "cycle": True}}
    if routing is not None:
        cfg["backends"] = {"opt": {"name": "mock", "params": {"responses": ["ok"], "cycle": True}}}
        cfg["routing"] = routing
    return cfg


def test_result_echoes_routing_table(tmp_path):
    run_experiment(_routing_cfg({"generate": "opt"}), output_dir=tmp_path / "r")
    assert _result(tmp_path / "r")["routing"] == {"generate": "opt"}
    # the field is always present (serves precedent): single-role runs echo {}
    run_experiment(_routing_cfg(None), output_dir=tmp_path / "single")
    assert _result(tmp_path / "single")["routing"] == {}


def test_status_echoes_routing_and_serves(tmp_path):
    run_experiment(_routing_cfg({"generate": "opt"}), output_dir=tmp_path / "r")
    status = json.loads((tmp_path / "r" / "status.json").read_text(encoding="utf-8"))
    assert status["schema_version"] == 1  # additive field, no schema bump
    assert status["routing"] == {"generate": "opt"}
    assert status["serves"] == []  # mock run: no supervised serves
    run_experiment(_routing_cfg(None), output_dir=tmp_path / "single")
    status = json.loads((tmp_path / "single" / "status.json").read_text(encoding="utf-8"))
    assert status["routing"] == {}
