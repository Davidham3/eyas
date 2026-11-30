"""Parallel sweep/plan orchestration (zero GPU, zero child execution).

The parent owns one shared ServeSupervisor, ensures every distinct serve
once, snapshots it into per-cell manifests and keeps at most ``parallel``
children in flight. Children are faked here: the contract under test is the
parent's bookkeeping (ensure-once, in-flight cap, manifest/env payload,
failure semantics, teardown order), not a child's run — that rides the
attach tests plus the real-process worker smoke below.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eyas.engine.runtime import run_plan, run_sweep
from eyas.logging import _reset


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    _reset()
    # drain_one's poll loop must not make these tests wall-clock bound
    monkeypatch.setattr("eyas.engine.runtime.time.sleep", lambda *_: None)
    yield
    _reset()


class FakeSupervisor:
    def __init__(self) -> None:
        self.ensured: list = []
        self.stopped = 0
        self.events: list[str] = []

    def ensure(self, spec):
        self.ensured.append(spec)
        return SimpleNamespace(base_url=f"http://127.0.0.1:{8000 + len(self.ensured)}/v1/")

    def attach_payload(self):
        return [
            {
                "spec_key": spec.key(),
                "base_url": f"http://127.0.0.1:{8000 + index}/v1/",
                "served_model": Path(spec.model_path).name,
                "model_path": spec.model_path,
                "device": spec.device,
                "gpu_memory_utilization": spec.gpu_memory_utilization,
                "tp_size": spec.tp_size,
                "port": 8000 + index,
                "log": f"/tmp/serve-{index}.log",
                "started_at": 0.0,
            }
            for index, spec in enumerate(self.ensured, 1)
        ]

    def stop_all(self) -> None:
        self.stopped += 1
        self.events.append("stop_all")


@pytest.fixture
def fake_sup(monkeypatch):
    created: list[FakeSupervisor] = []

    def factory(log_dir, **kwargs):
        sup = FakeSupervisor()
        created.append(sup)
        return sup

    import eyas.backends.supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod, "ServeSupervisor", factory)
    return created


class FakeProc:
    def __init__(self, code: int, finish_after: int | None, events: list[str]) -> None:
        self.final = code
        self.returncode: int | None = None
        self.finish_after = finish_after  # None = stays alive until terminated
        self.polls = 0
        self.terminated = False
        self.events = events

    def poll(self):
        if self.returncode is None and self.finish_after is not None:
            self.polls += 1
            if self.polls > self.finish_after:
                self.returncode = self.final
        return self.returncode

    def terminate(self) -> None:
        if not self.terminated:
            self.terminated = True
            self.events.append("terminate")
        if self.returncode is None:
            self.returncode = -15

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout=None):
        return self.returncode


class FakeSpawn:
    def __init__(
        self,
        codes: list[int] | None = None,
        finish_after: int | list[int | None] = 0,
    ) -> None:
        self.codes = list(codes or [])
        self.finish_after = finish_after
        self.cmds: list[list[str]] = []
        self.manifests: list[dict] = []
        self.procs: list[FakeProc] = []
        self.active_at_spawn: list[int] = []
        self.events: list[str] = []

    def __call__(self, cmd: list[str]):
        active = sum(1 for proc in self.procs if proc.returncode is None)
        self.active_at_spawn.append(active + 1)
        schedule = (
            self.finish_after[len(self.procs)]
            if isinstance(self.finish_after, list)
            else self.finish_after
        )
        proc = FakeProc(self.codes.pop(0) if self.codes else 0, schedule, self.events)
        self.procs.append(proc)
        self.cmds.append(cmd)
        self.manifests.append(json.loads(Path(cmd[-1]).read_text(encoding="utf-8")))
        return proc


def _cell(name: str, model: str = "/models/Qwen3.5-2B", budget: float = 0.4) -> dict:
    return {
        "run": {"name": name, "seed": 0},
        "task": {"name": "toy_parallel", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {
            "name": "vllm-managed",
            "params": {"model_path": model, "gpu_memory_utilization": budget},
        },
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "cot", "params": {"base_prompt": "p", "cot_suffix": "s"}},
    }


def test_parallel_ensures_each_distinct_spec_once(tmp_path, fake_sup):
    spawn = FakeSpawn()
    dirs = run_sweep(
        [_cell("a"), _cell("b"), _cell("c", model="/models/Other-2B")],
        tmp_path / "sweep",
        share_backends=True,
        parallel=2,
        _spawn=spawn,
    )
    sup = fake_sup[0]
    assert [spec.model_path for spec in sup.ensured] == [
        "/models/Qwen3.5-2B",
        "/models/Other-2B",
    ]
    assert dirs == [tmp_path / "sweep" / f"0{i}-{n}" for i, n in enumerate("abc")]
    assert len(spawn.cmds) == 3
    assert sup.stopped == 1


def test_parallel_respects_the_in_flight_cap(tmp_path, fake_sup):
    spawn = FakeSpawn(finish_after=1)
    run_sweep(
        [_cell(n) for n in "abcde"],
        tmp_path / "sweep",
        share_backends=True,
        parallel=2,
        _spawn=spawn,
    )
    assert len(spawn.cmds) == 5
    assert max(spawn.active_at_spawn) <= 2


def test_parallel_manifest_carries_config_run_dir_and_attach(tmp_path, fake_sup):
    spawn = FakeSpawn()
    run_sweep(
        [_cell("a"), _cell("b")],
        tmp_path / "sweep",
        share_backends=True,
        parallel=2,
        _spawn=spawn,
    )
    cmd = spawn.cmds[0]
    assert cmd[1:3] == ["-m", "eyas.engine.worker"]
    first = spawn.manifests[0]
    assert first["config"]["run"]["name"] == "a"
    assert first["run_dir"] == str(tmp_path / "sweep" / "00-a")
    attach = first["attach"]
    assert len(attach) == 1
    assert attach[0]["model_path"] == "/models/Qwen3.5-2B"
    assert attach[0]["base_url"].startswith("http://127.0.0.1:")
    assert json.loads(json.dumps(attach)) == attach  # JSON-safe snapshot


def test_parallel_manifests_are_cleaned_up(tmp_path, fake_sup):
    run_sweep([_cell("a")], tmp_path / "sweep", share_backends=True, parallel=2, _spawn=FakeSpawn())
    assert not (tmp_path / "sweep" / ".parallel").exists()


def test_run_plan_parallel_contains_a_failed_child(tmp_path, fake_sup):
    spawn = FakeSpawn(codes=[1])
    outcomes = run_plan(
        [
            (_cell("a"), tmp_path / "p1"),
            (_cell("b"), tmp_path / "p2"),
            (_cell("c"), tmp_path / "p3"),
        ],
        parallel=2,
        _spawn=spawn,
    )
    assert outcomes == {
        str(tmp_path / "p1"): "child exit 1",
        str(tmp_path / "p2"): None,
        str(tmp_path / "p3"): None,
    }
    assert len(spawn.cmds) == 3  # the plan continued past the failure
    assert fake_sup[0].stopped == 1


def test_sweep_parallel_failure_aborts_and_teardown_order(tmp_path, fake_sup):
    spawn = FakeSpawn(codes=[1, 0], finish_after=[0, None])
    with pytest.raises(RuntimeError, match="child exit 1.*aborted"):
        run_sweep(
            [_cell(n) for n in "abcde"],
            tmp_path / "sweep",
            share_backends=True,
            parallel=2,
            _spawn=spawn,
        )
    assert len(spawn.cmds) == 2  # nothing further launched after the failure
    assert spawn.events == ["terminate"]  # the second in-flight child was stopped
    # child teardown precedes serve teardown (never point a child at a dead serve)
    assert fake_sup[0].events == ["stop_all"]
    assert fake_sup[0].stopped == 1


def test_parallel_requires_a_shared_supervisor(tmp_path, fake_sup):
    with pytest.raises(ValueError, match="share_backends"):
        run_sweep([_cell("a")], tmp_path / "sweep", parallel=2, _spawn=FakeSpawn())


def test_parallel_requires_a_managed_backend(tmp_path, fake_sup):
    cfg = _cell("a")
    cfg["backend"] = {"name": "mock", "params": {"responses": ["cat"], "cycle": True}}
    with pytest.raises(ValueError, match="managed"):
        run_plan([(cfg, tmp_path / "p")], parallel=2, _spawn=FakeSpawn())


def test_parallel_rejects_zero(tmp_path, fake_sup):
    with pytest.raises(ValueError, match=">= 1"):
        run_sweep([_cell("a")], tmp_path / "sweep", parallel=0)
    with pytest.raises(ValueError, match=">= 1"):
        run_plan([(_cell("a"), tmp_path / "p")], parallel=0)


def test_worker_entry_reports_usage_without_a_manifest():
    proc = subprocess.run(
        [sys.executable, "-m", "eyas.engine.worker"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "usage:" in proc.stderr


def test_worker_wires_the_attach_env_and_reports_failure(tmp_path, monkeypatch):
    import os

    import eyas.engine.runtime as runtime_mod
    from eyas.engine.worker import main

    seen: dict[str, object] = {}

    def fake_run(cfg, output_dir=None, **kwargs):
        seen["cfg"] = cfg
        seen["dir"] = output_dir
        seen["env"] = os.environ.get("EYAS_ATTACH_SERVES")
        raise RuntimeError("boom")

    monkeypatch.setattr(runtime_mod, "run_experiment", fake_run)
    # worker.main sets os.environ directly; seed the var so teardown restores
    # "absent" (delenv on an absent key registers no undo)
    monkeypatch.setenv("EYAS_ATTACH_SERVES", "")
    attach = [{"spec_key": "k", "base_url": "http://127.0.0.1:1/v1/"}]
    cfg = _cell("a")
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps({"config": cfg, "run_dir": str(tmp_path / "r"), "attach": attach}),
        encoding="utf-8",
    )
    assert main([str(manifest)]) == 1  # the child's exception → nonzero exit
    assert seen["cfg"] == cfg
    assert Path(seen["dir"]) == tmp_path / "r"
    assert json.loads(seen["env"]) == attach
