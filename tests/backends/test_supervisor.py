"""ServeSupervisor fast tests: launch-command construction, health gate,
watchdog bumping, reuse, teardown ladder, budget rule. All through injected
spawn/probe fakes — zero GPU, zero subprocess, zero network."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from eyas.backends.supervisor import (
    ManagedServe,
    ServeSpec,
    ServeSupervisor,
    check_budget,
)


class FakeProc:
    """poll/terminate/kill/wait surface of subprocess.Popen. `hang` makes
    terminate ineffective (wait raises TimeoutExpired until kill)."""

    def __init__(self, *, alive: bool = True, hang: bool = False) -> None:
        self.returncode: int | None = None if alive else 1
        self.hang = hang
        self.terminated = False
        self.killed = False
        self.pid = 4242

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self.hang:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0)
        return self.returncode


class SpawnRecorder:
    def __init__(self, proc: FakeProc | None = None, log_lines: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.proc = proc  # None = mint a fresh live proc per launch
        self.last: FakeProc | None = None
        self.log_lines = log_lines

    def __call__(self, cmd: list[str], env: dict[str, str], log_fh: Any) -> FakeProc:
        self.calls.append({"cmd": cmd, "env": env})
        for i in range(self.log_lines):
            log_fh.write(f"serve log line {i}\n")
        log_fh.flush()
        self.last = self.proc if self.proc is not None else FakeProc()
        return self.last


def spec(**overrides: Any) -> ServeSpec:
    base: dict[str, Any] = {
        "model_path": "/models/Qwen3.5-2B",
        "gpu_memory_utilization": 0.9,
    }
    base.update(overrides)
    return ServeSpec(**base)


def supervisor(tmp_path: Path, spawn: Any, probe: Any, **kwargs: Any) -> ServeSupervisor:
    return ServeSupervisor(tmp_path, spawn=spawn, probe=probe, poll_sec=0.01, **kwargs)


def test_launch_command_golden(tmp_path: Path) -> None:
    spawn = SpawnRecorder()
    sup = supervisor(tmp_path, spawn, lambda url: True)
    serve = sup.ensure(spec(device="1", tp_size=2, serve_args=("--enforce-eager",)))
    assert spawn.calls[0]["cmd"] == [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        "/models/Qwen3.5-2B",
        "--served-model-name",
        "Qwen3.5-2B",
        "--port",
        str(serve.port),
        "--gpu-memory-utilization",
        "0.9",
        "--tensor-parallel-size",
        "2",
        "--enforce-eager",
    ]
    assert spawn.calls[0]["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert serve.served_model == "Qwen3.5-2B"
    assert serve.base_url == f"http://127.0.0.1:{serve.port}/v1/"
    assert serve.log_path.parent == tmp_path / "serve"
    assert serve.log_path.exists()
    sup.stop_all()


def test_no_device_leaves_env_cuda_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    spawn = SpawnRecorder()
    sup = supervisor(tmp_path, spawn, lambda url: True)
    sup.ensure(spec())
    assert spawn.calls[0]["env"]["CUDA_VISIBLE_DEVICES"] == "7"
    sup.stop_all()


def test_health_timeout_raises_with_log_tail_and_stops_proc(tmp_path: Path) -> None:
    spawn = SpawnRecorder(log_lines=80)
    sup = supervisor(tmp_path, spawn, lambda url: False, health_timeout_sec=0.05)
    with pytest.raises(RuntimeError) as excinfo:
        sup.ensure(spec())
    message = str(excinfo.value)
    assert "serve log line 79" in message  # tail of the server log attached
    assert "serve log line 0" not in message  # tail, not the whole file
    assert spawn.last is not None and (spawn.last.terminated or spawn.last.killed)
    sup.stop_all()


def test_process_death_during_health_fails_fast(tmp_path: Path) -> None:
    proc = FakeProc()
    spawn = SpawnRecorder(proc=proc, log_lines=3)
    polls = {"n": 0}

    def probe(url: str) -> bool:
        polls["n"] += 1
        if polls["n"] >= 2:
            proc.returncode = 1  # server died mid-startup
        return False

    sup = supervisor(tmp_path, spawn, probe, health_timeout_sec=5.0)
    with pytest.raises(RuntimeError) as excinfo:
        sup.ensure(spec())
    assert "serve log line 2" in str(excinfo.value)
    sup.stop_all()


def test_watchdog_bumped_while_waiting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bumps: list[str] = []
    monkeypatch.setattr(
        "eyas.backends.supervisor.watchdog.bump", lambda source="": bumps.append(source)
    )
    answers = iter([False, False, True])
    sup = supervisor(tmp_path, SpawnRecorder(), lambda url: next(answers))
    sup.ensure(spec())
    assert len(bumps) >= 2
    assert all(b == "serve-health" for b in bumps)
    sup.stop_all()


def test_same_spec_reuses_live_serve(tmp_path: Path) -> None:
    spawn = SpawnRecorder()
    sup = supervisor(tmp_path, spawn, lambda url: True)
    first = sup.ensure(spec())
    second = sup.ensure(spec())
    assert first is second
    assert len(spawn.calls) == 1
    sup.stop_all()


def test_dead_serve_is_relaunched(tmp_path: Path) -> None:
    spawn = SpawnRecorder()
    sup = supervisor(tmp_path, spawn, lambda url: True)
    first = sup.ensure(spec())
    first.proc.returncode = 1  # died between runs
    second = sup.ensure(spec())
    assert second is not first
    assert len(spawn.calls) == 2
    sup.stop_all()


def test_stop_all_ladder_and_idempotence(tmp_path: Path) -> None:
    proc = FakeProc(hang=True)  # ignores terminate
    sup = supervisor(tmp_path, SpawnRecorder(proc=proc), lambda url: True)
    sup.ensure(spec())
    sup.stop_all()
    assert proc.terminated and proc.killed
    sup.stop_all()  # idempotent: no second terminate/kill cycle
    assert proc.terminated and proc.killed


def test_table_reports_provenance(tmp_path: Path) -> None:
    sup = supervisor(tmp_path, SpawnRecorder(), lambda url: True)
    serve = sup.ensure(spec(device="0"))
    rows = sup.table()
    assert len(rows) == 1
    row = rows[0]
    assert row["model_path"] == "/models/Qwen3.5-2B"
    assert row["device"] == "0"
    assert row["gpu_memory_utilization"] == 0.9
    assert row["port"] == serve.port
    assert row["status"] == "running"
    assert row["wall_sec"] >= 0
    sup.stop_all()
    assert sup.table()[0]["status"] == "stopped"


def test_ports_are_distinct(tmp_path: Path) -> None:
    sup = supervisor(tmp_path, SpawnRecorder(), lambda url: True)
    a = sup.ensure(spec(model_path="/models/a"))
    b = sup.ensure(spec(model_path="/models/b"))
    assert a.port != b.port
    sup.stop_all()


def test_log_names_are_distinct_and_filesystem_safe(tmp_path: Path) -> None:
    # both specs serialize to JSON starting '{"device': a key-prefix name would
    # collide (and overwrite) across every device=None serve
    sup = supervisor(tmp_path, SpawnRecorder(), lambda url: True)
    a = sup.ensure(spec(model_path="/models/a"))
    b = sup.ensure(spec(model_path="/models/b"))
    assert a.log_path != b.log_path
    assert a.log_path.name.endswith(".log")
    assert "{" not in a.log_path.name and '"' not in a.log_path.name
    sup.stop_all()


def test_serve_spec_key_is_canonical() -> None:
    assert spec().key() == spec().key()
    assert spec().key() != spec(gpu_memory_utilization=0.8).key()
    assert json.loads(spec().key())["model_path"] == "/models/Qwen3.5-2B"
    assert spec().key() != spec(max_num_seqs=8).key()
    assert spec().key() != spec(kv_cache_dtype="fp8").key()


def test_launch_command_carries_the_sizing_knobs(tmp_path: Path) -> None:
    spawn = SpawnRecorder()
    sup = supervisor(tmp_path, spawn, lambda url: True)
    sup.ensure(
        spec(
            max_model_len=8192,
            max_num_seqs=42,
            max_num_batched_tokens=16384,
            kv_cache_dtype="fp8",
            serve_args=("--enforce-eager",),
        )
    )
    cmd = spawn.calls[0]["cmd"]
    tail = cmd[cmd.index("--tensor-parallel-size") :]
    assert tail == [
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "42",
        "--max-num-batched-tokens",
        "16384",
        "--kv-cache-dtype",
        "fp8",
        "--enforce-eager",
    ]
    sup.stop_all()


def test_kv_dtype_reaches_vllm_in_its_own_spelling(tmp_path: Path) -> None:
    """The sizer speaks fp16/bf16; vLLM's argparse only accepts float16/bfloat16."""
    for ours, theirs in (("fp16", "float16"), ("bf16", "bfloat16"), ("fp8", "fp8")):
        spawn = SpawnRecorder()
        sup = supervisor(tmp_path, spawn, lambda url: True)
        sup.ensure(spec(kv_cache_dtype=ours))
        cmd = spawn.calls[0]["cmd"]
        assert cmd[cmd.index("--kv-cache-dtype") + 1] == theirs
        sup.stop_all()


def test_budget_sum_over_cap_refused() -> None:
    with pytest.raises(ValueError, match="0.95"):
        check_budget([spec(gpu_memory_utilization=0.5), spec(gpu_memory_utilization=0.46)])


def test_budget_rfc_example_passes() -> None:
    # 0.5 + 0.45 = 0.95 must pass despite binary float representation
    check_budget([spec(gpu_memory_utilization=0.5), spec(gpu_memory_utilization=0.45)])


def test_budget_groups_by_device() -> None:
    check_budget(
        [
            spec(gpu_memory_utilization=0.9, device="0"),
            spec(gpu_memory_utilization=0.9, device="1"),
        ]
    )
    with pytest.raises(ValueError):
        check_budget(
            [
                spec(gpu_memory_utilization=0.9),
                spec(gpu_memory_utilization=0.9),
            ]
        )


def test_budget_single_over_cap_refused() -> None:
    with pytest.raises(ValueError):
        check_budget([spec(gpu_memory_utilization=0.96)])


def test_managed_serve_dataclass_fields(tmp_path: Path) -> None:
    sup = supervisor(tmp_path, SpawnRecorder(), lambda url: True)
    serve = sup.ensure(spec())
    assert isinstance(serve, ManagedServe)
    assert serve.spec == spec()
    assert serve.started_at > 0
    sup.stop_all()


def _scripted_spawn(script: list[tuple[str, FakeProc]]) -> SpawnRecorder:
    """Spawn fake whose successive launches write different log text and return
    different procs ("die at startup, then come up healthy")."""

    class ScriptedSpawn(SpawnRecorder):
        def __init__(self) -> None:
            super().__init__()
            self._pending = iter(script)

        def __call__(self, cmd: list[str], env: dict[str, str], log_fh: Any) -> FakeProc:
            self.calls.append({"cmd": cmd, "env": env})
            text, proc = next(self._pending)
            if text:
                log_fh.write(text)
            log_fh.flush()
            return proc

    return ScriptedSpawn()


def test_startup_injects_the_vllm_startup_plan_cache(tmp_path: Path) -> None:
    spawn = SpawnRecorder()
    sup = supervisor(tmp_path, spawn, lambda url: True)
    sup.ensure(spec())
    assert spawn.calls[0]["env"]["VLLM_ENABLE_STARTUP_PLAN"] == "1"
    sup.stop_all()


def test_cuda_graph_failure_relaunches_once_with_enforce_eager(tmp_path: Path) -> None:
    spawn = _scripted_spawn(
        [
            ("RuntimeError: CUDA graph capture failed for batch size 512\n", FakeProc(alive=False)),
            ("", FakeProc()),
        ]
    )
    sup = supervisor(tmp_path, spawn, lambda url: True)
    serve = sup.ensure(spec())
    assert len(spawn.calls) == 2
    assert "--enforce-eager" not in spawn.calls[0]["cmd"]
    assert spawn.calls[1]["cmd"][-1] == "--enforce-eager"
    assert serve.degraded is True
    assert "CUDA graph" in (serve.degraded_reason or "")
    assert sup.table()[0]["degraded"] is True
    sup.stop_all()


def test_a_second_graph_failure_is_not_retried_again(tmp_path: Path) -> None:
    spawn = _scripted_spawn([("RuntimeError: CUDA graph capture failed\n", FakeProc(alive=False))])
    sup = supervisor(tmp_path, spawn, lambda url: True)
    with pytest.raises(RuntimeError, match="died at startup"):
        sup.ensure(spec(serve_args=("--enforce-eager",)))
    assert len(spawn.calls) == 1


def test_kv_shortfall_raises_with_the_engine_estimate_and_ways_out(tmp_path: Path) -> None:
    spawn = _scripted_spawn(
        [
            (
                "ValueError: To serve at least one request the engine reports"
                " estimated maximum model length is 4096 tokens\n",
                FakeProc(alive=False),
            )
        ]
    )
    sup = supervisor(tmp_path, spawn, lambda url: True)
    with pytest.raises(RuntimeError) as exc:
        sup.ensure(spec())
    message = str(exc.value)
    assert "4096" in message
    assert "max_model_len" in message
    assert "fp8" in message
    assert "GPU" in message
    assert len(spawn.calls) == 1
