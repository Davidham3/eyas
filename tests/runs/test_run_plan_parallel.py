"""Task 5: cell-level parallelism in ``run_plan``.

Zero GPU: the parallel contract (cells overlap, failures stay contained, the
default width is sequential, one shared serve regardless of width) is pinned
against a fake ``run_experiment`` and the real ``ServeSupervisor`` wired with
launch fakes.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

import eyas.backends.supervisor as supervisor_mod
from eyas.backends.base import ChatRequest, system_message, user_message
from eyas.backends.supervisor import ServeSupervisor
from eyas.core.objective import Objective
from eyas.engine import runtime
from eyas.engine.runtime import run_plan
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant
from tests.backends.test_supervisor import SpawnRecorder


@pytest.fixture(autouse=True)
def _isolated_logging():
    _reset()
    yield
    _reset()


def _mock_cfg(name: str) -> dict:
    return {
        "run": {"name": name, "seed": 0},
        "task": {"name": "toy_parallel", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {"name": "mock", "params": {"responses": ["cat"], "cycle": True}},
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "raw"},
    }


@register_task("toy_parallel")
class _ToyParallel(Task):
    name = "toy_parallel"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify."

    def load_split(self, split: str) -> Sequence[Sample]:
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt: str, sample: Sample, variant: Variant):
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


def test_parallel_cells_overlap_and_all_succeed(tmp_path: Path, monkeypatch) -> None:
    intervals: dict[str, tuple[float, float]] = {}
    lock = threading.Lock()
    # A width-2 barrier: two cells must be in flight at once or this breaks
    # after the timeout and fails the test instead of hanging it.
    barrier = threading.Barrier(2)

    def fake_run(cfg, output_dir=None, supervisor=None):
        name = cfg["run"]["name"]
        start = time.monotonic()
        barrier.wait(timeout=5)
        time.sleep(0.05)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with lock:
            intervals[name] = (start, time.monotonic())

    monkeypatch.setattr(runtime, "run_experiment", fake_run)
    entries = [(_mock_cfg(f"r{i}"), tmp_path / f"r{i}") for i in range(4)]
    outcomes = run_plan(entries, parallel=2)

    assert outcomes == {str(tmp_path / f"r{i}"): None for i in range(4)}
    assert all((tmp_path / f"r{i}").is_dir() for i in range(4))
    ordered = sorted(intervals.values())
    assert any(
        next_start < prev_end
        for (_, prev_end), (next_start, _) in zip(ordered, ordered[1:], strict=False)
    )


def test_parallel_contains_one_failure(tmp_path: Path, monkeypatch) -> None:
    def fake_run(cfg, output_dir=None, supervisor=None):
        if cfg["run"]["name"] == "bad":
            raise RuntimeError("boom")
        time.sleep(0.05)
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(runtime, "run_experiment", fake_run)
    entries = [(_mock_cfg("bad"), tmp_path / "bad"), (_mock_cfg("good"), tmp_path / "good")]
    outcomes = run_plan(entries, parallel=2)

    assert outcomes[str(tmp_path / "bad")] == "RuntimeError('boom')"
    assert outcomes[str(tmp_path / "good")] is None
    assert (tmp_path / "good").is_dir()


def test_default_width_is_sequential(tmp_path: Path, monkeypatch) -> None:
    active = 0
    peak = 0
    order: list[str] = []
    lock = threading.Lock()

    def fake_run(cfg, output_dir=None, supervisor=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            order.append(cfg["run"]["name"])
        time.sleep(0.02)
        with lock:
            active -= 1
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(runtime, "run_experiment", fake_run)
    entries = [(_mock_cfg(f"r{i}"), tmp_path / f"r{i}") for i in range(3)]
    outcomes = run_plan(entries)

    assert peak == 1
    assert order == ["r0", "r1", "r2"]
    assert all(value is None for value in outcomes.values())


def test_parallel_rejects_a_zero_width() -> None:
    with pytest.raises(ValueError, match="parallel"):
        run_plan([], parallel=0)


def _chat_ok(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "choices": [
                {"message": {"role": "assistant", "content": "cat"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _managed_cfg(name: str) -> dict:
    return {
        "run": {"name": name, "seed": 0},
        "task": {"name": "toy_parallel", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {
            "name": "vllm-managed",
            "params": {
                "model_path": "/models/Qwen3.5-2B",
                "gpu_memory_utilization": 0.4,
                "auto_size": False,
                "transport": httpx.MockTransport(_chat_ok),
            },
        },
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "raw"},
    }


def test_parallel_cells_share_one_serve(tmp_path: Path, monkeypatch) -> None:
    spawn = SpawnRecorder()

    def factory(run_dir, **kwargs):
        return ServeSupervisor(
            run_dir, spawn=spawn, probe=lambda url: True, poll_sec=0.01, **kwargs
        )

    monkeypatch.setattr(supervisor_mod, "ServeSupervisor", factory)
    entries = [(_managed_cfg(f"m{i}"), tmp_path / f"m{i}") for i in range(4)]
    outcomes = run_plan(entries, parallel=2)

    assert all(value is None for value in outcomes.values())
    assert len(spawn.calls) == 1
    assert spawn.last.terminated


def test_parallel_profiles_stay_in_their_run_dirs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EYAS_PROFILE", "1")
    entries = [(_mock_cfg(f"p{i}"), tmp_path / f"p{i}") for i in range(2)]
    outcomes = run_plan(entries, parallel=2)

    assert all(value is None for value in outcomes.values())
    lines = [(tmp_path / f"p{i}" / "profile.jsonl").read_text(encoding="utf-8") for i in range(2)]
    assert all(str(tmp_path / f"p{i}") in text for i, text in enumerate(lines))
