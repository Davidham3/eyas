"""Managed-serve supervisor: the single transport's process lifecycle (M1).

`backend.name: vllm` resolves to a supervised local `vllm serve` subprocess
behind the OpenAI HTTP client — the engine process itself never imports vllm.
The supervisor owns launch (free port, run-dir log), the /v1/models health
gate (fail-fast with the server log tail), reuse by serve-spec key across a
sweep, and the terminate→kill teardown ladder on every exit path. spawn and
probe are injection seams: the whole contract is testable with zero GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from eyas import watchdog
from eyas.logging import get_logger, key_event
from eyas.runtime.profile import profiled, profiler_for

__all__ = ["ManagedServe", "ServeSpec", "ServeSupervisor", "check_budget"]

_log = get_logger(__name__)

_LOG_TAIL_LINES = 60
_TERMINATE_WAIT_SEC = 10.0
_BUDGET_EPSILON = 1e-9  # 0.5 + 0.45 must read as 0.95, not 0.9500000000000001
# startup ladder: vLLM 0.29 falls over during CUDA graph capture on some
# driver/container combinations; --enforce-eager trades the graph for a launch.
_EAGER_RETRY_ARG = "--enforce-eager"
_KV_ESTIMATE_RE = re.compile(r"estimated maximum model length is (\d+)", re.IGNORECASE)
_GRAPH_MARKERS = ("cuda graph", "cudagraph")


@dataclass(frozen=True)
class ServeSpec:
    model_path: str
    gpu_memory_utilization: float  # required by the budget rule — no default
    tp_size: int = 1
    device: str | None = None  # CUDA_VISIBLE_DEVICES value for the serve process
    serve_args: tuple[str, ...] = ()  # raw `vllm serve` CLI passthrough
    # Sizing knobs resolved by the preflight sizer; kept apart from serve_args
    # so explicit declarations stay structured (and feed the serve-spec key).
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    kv_cache_dtype: str | None = None

    def key(self) -> str:
        return json.dumps(
            {
                "model_path": self.model_path,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "tp_size": self.tp_size,
                "device": self.device,
                "serve_args": list(self.serve_args),
                "max_model_len": self.max_model_len,
                "max_num_seqs": self.max_num_seqs,
                "max_num_batched_tokens": self.max_num_batched_tokens,
                "kv_cache_dtype": self.kv_cache_dtype,
            },
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass
class ManagedServe:
    spec: ServeSpec
    port: int
    base_url: str
    served_model: str
    log_path: Path
    proc: Any
    started_at: float
    ended_at: float | None = None
    # set when the startup ladder had to relaunch with a fallback flag
    degraded: bool = False
    degraded_reason: str | None = None
    # filled by the client's short calibration; survives across cells that
    # reuse this serve inside one sweep
    calibration: dict[str, Any] | None = None
    _log_fh: Any = field(default=None, repr=False)


class _StartupFailure(RuntimeError):
    """Serve died (or never became healthy); carries the log text so the
    ladder can classify the cause before surfacing it."""

    def __init__(self, message: str, log_text: str) -> None:
        super().__init__(message)
        self.log_text = log_text


def _read_log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _classify_startup_failure(log_text: str) -> str | None:
    """'kv' when vLLM's own estimate says nothing fits; 'graph' when CUDA
    graph capture failed; None when the cause is unrecognised."""
    if _KV_ESTIMATE_RE.search(log_text):
        return "kv"
    low = log_text.lower()
    if any(marker in low for marker in _GRAPH_MARKERS) and (
        "fail" in low or "error" in low or "exception" in low
    ):
        return "graph"
    return None


def _kv_advice(log_text: str) -> str:
    match = _KV_ESTIMATE_RE.search(log_text)
    estimate = match.group(1) if match else "unknown"
    return (
        f"vllm serve cannot hold the requested KV budget: the engine estimates"
        f" a maximum model length of {estimate}. Reduce max_model_len (or let"
        f" auto_size derive it), enable fp8 KV (--kv-cache-dtype fp8), or add a"
        f" GPU (tp_size=2)."
    )


# The sizer and the config speak torch-style dtype names; vLLM's argparse
# takes the long spellings and rejects "fp16"/"bf16" at startup.
_KV_DTYPE_ALIASES = {"fp16": "float16", "fp32": "float32", "bf16": "bfloat16"}


def _kv_dtype_arg(value: str | None) -> str | None:
    return None if value is None else _KV_DTYPE_ALIASES.get(value, value)


def check_budget(specs: Sequence[ServeSpec], cap: float = 0.95) -> None:
    """Per-device sum of declared gpu_memory_utilization must stay under the
    headroom cap. Grouping is by the declared device string (None = the
    ambient visible-device set); tp>1 spans cards, so the string grouping is
    a conservative budget, not a physical per-card map."""
    groups: dict[str, float] = {}
    for spec in specs:
        device = spec.device if spec.device is not None else "default"
        groups[device] = groups.get(device, 0.0) + spec.gpu_memory_utilization
    for device, total in groups.items():
        if total > cap + _BUDGET_EPSILON:
            raise ValueError(
                f"GPU memory budget exceeded on device {device!r}: declared"
                f" gpu_memory_utilization sums to {total:.3f} > {cap} cap"
                " — lower the per-serve budgets or spread roles across devices"
            )


def _default_spawn(cmd: list[str], env: dict[str, str], log_fh: Any) -> subprocess.Popen:
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _default_probe(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url + "models", timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _free_port() -> int:
    # bind-close-then-launch: a race window exists and is accepted — the health
    # gate fails fast with the log tail if another process grabs the port
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _log_tail(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no server log)"
    return "\n".join(lines[-_LOG_TAIL_LINES:])


class ServeSupervisor:
    """Run-owned (or sweep-shared) table of managed serves. ensure() reuses a
    live serve by spec key and relaunches a dead one; stop_all() is the
    idempotent teardown barrier for every exit path."""

    def __init__(
        self,
        run_dir: Path,
        *,
        health_timeout_sec: float = 1200.0,
        spawn: Callable[[list[str], dict[str, str], Any], Any] | None = None,
        probe: Callable[[str], bool] | None = None,
        poll_sec: float = 2.0,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.health_timeout_sec = health_timeout_sec
        self._spawn = spawn or _default_spawn
        self._probe = probe or _default_probe
        self._poll_sec = poll_sec
        self._live: dict[str, ManagedServe] = {}
        self._history: list[ManagedServe] = []
        # Parallel cells call ensure() from several threads: one launch per
        # spec key (a per-key lock makes the others wait for its health gate)
        # and one stop per serve (stop_all may race a launch that is failing).
        self._lock = threading.RLock()
        self._launch_locks: dict[str, threading.Lock] = {}
        # Shared batches point run_dir at the batch root, so serve spans land
        # next to the cells they boot for; ``None`` when profiling is off.
        self.profile = profiler_for(self.run_dir)

    def ensure(self, spec: ServeSpec) -> ManagedServe:
        key = spec.key()
        with self._lock:
            launch_lock = self._launch_locks.setdefault(key, threading.Lock())
        with launch_lock:
            with self._lock:
                existing = self._live.get(key)
                if existing is not None and existing.proc.poll() is None:
                    return existing
                if existing is not None:
                    self._retire(existing)
            serve = self._launch(spec)
            with self._lock:
                self._live[key] = serve
                self._history.append(serve)
            return serve

    def _launch(self, spec: ServeSpec) -> ManagedServe:
        """One launch, plus the startup ladder: a CUDA graph capture failure
        relaunches once with --enforce-eager; a KV shortfall is re-raised with
        the engine's own estimate and the three ways out."""
        try:
            return self._launch_once(spec)
        except _StartupFailure as exc:
            kind = _classify_startup_failure(exc.log_text)
            if kind == "kv":
                raise RuntimeError(f"{_kv_advice(exc.log_text)}\n{exc}") from exc
            if kind == "graph" and _EAGER_RETRY_ARG not in spec.serve_args:
                reason = "CUDA graph capture failed; relaunched with --enforce-eager"
                key_event(_log, "serve startup: %s", reason)
                serve = self._launch_once(
                    replace(spec, serve_args=spec.serve_args + (_EAGER_RETRY_ARG,)),
                    degraded_reason=reason,
                )
                return serve
            raise

    def _launch_once(self, spec: ServeSpec, *, degraded_reason: str | None = None) -> ManagedServe:
        port = _free_port()
        served_model = Path(spec.model_path).name
        base_url = f"http://127.0.0.1:{port}/v1/"
        log_dir = self.run_dir / "serve"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{hashlib.sha256(spec.key().encode()).hexdigest()[:8]}.log"
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            spec.model_path,
            "--served-model-name",
            served_model,
            "--port",
            str(port),
            "--gpu-memory-utilization",
            str(spec.gpu_memory_utilization),
            "--tensor-parallel-size",
            str(spec.tp_size),
        ]
        for flag, value in (
            ("--max-model-len", spec.max_model_len),
            ("--max-num-seqs", spec.max_num_seqs),
            ("--max-num-batched-tokens", spec.max_num_batched_tokens),
            ("--kv-cache-dtype", _kv_dtype_arg(spec.kv_cache_dtype)),
        ):
            if value is not None:
                cmd.extend([flag, str(value)])
        cmd.extend(spec.serve_args)
        env = os.environ.copy()
        if spec.device is not None:
            env["CUDA_VISIBLE_DEVICES"] = spec.device
        # vLLM 0.29 caches its startup profiling (weights, KV, graph memory) in
        # a fingerprint-keyed plan; a changed card or flag set misses it.
        env.setdefault("VLLM_ENABLE_STARTUP_PLAN", "1")
        log_fh = log_path.open("a", encoding="utf-8")
        with profiled(
            self.profile,
            "serve_launch",
            model=Path(spec.model_path).name,
            tp_size=spec.tp_size,
            device=spec.device,
            degraded=degraded_reason is not None,
        ) as launch:
            proc = self._spawn(cmd, env, log_fh)
            serve = ManagedServe(
                spec=spec,
                port=port,
                base_url=base_url,
                served_model=served_model,
                log_path=log_path,
                proc=proc,
                started_at=time.time(),
                degraded=degraded_reason is not None,
                degraded_reason=degraded_reason,
                _log_fh=log_fh,
            )
            launch["port"] = port
            launch["pid"] = getattr(proc, "pid", None)
            self._await_health(serve)
        return serve

    def _await_health(self, serve: ManagedServe) -> None:
        deadline = time.monotonic() + self.health_timeout_sec
        while time.monotonic() < deadline:
            if serve.proc.poll() is not None:
                self._stop_serve(serve)
                raise _StartupFailure(
                    f"vllm serve died at startup (exit {serve.proc.returncode}),"
                    f" log {serve.log_path}:\n{_log_tail(serve.log_path)}",
                    _read_log(serve.log_path),
                )
            if self._probe(serve.base_url):
                return
            # serve startup is minutes-scale on cold checkpoints — the stall
            # watchdog must not kill the run while the health gate waits
            watchdog.bump("serve-health")
            time.sleep(self._poll_sec)
        self._stop_serve(serve)
        raise _StartupFailure(
            f"vllm serve health gate timed out after {self.health_timeout_sec}s"
            f" (port {serve.port}), log {serve.log_path}:\n{_log_tail(serve.log_path)}",
            _read_log(serve.log_path),
        )

    def _retire(self, serve: ManagedServe) -> None:
        with self._lock:
            serve.ended_at = time.time()
            # Identity, not spec key: the startup ladder stores the degraded
            # relaunch (eager args) under the ORIGINAL spec's key.
            for key, live in list(self._live.items()):
                if live is serve:
                    self._live.pop(key, None)
            if serve._log_fh is not None:
                serve._log_fh.close()
                serve._log_fh = None

    def _stop_serve(self, serve: ManagedServe) -> None:
        if self.profile is not None:
            self.profile.emit(
                "serve_stop",
                model=serve.served_model,
                port=serve.port,
                wall_sec=round((serve.ended_at or time.time()) - serve.started_at, 3),
            )
        if serve.proc.poll() is None:
            serve.proc.terminate()
            try:
                serve.proc.wait(timeout=_TERMINATE_WAIT_SEC)
            except subprocess.TimeoutExpired:
                serve.proc.kill()
                serve.proc.wait(timeout=_TERMINATE_WAIT_SEC)
        self._retire(serve)

    def stop_all(self) -> None:
        with self._lock:
            serves = list(self._live.values())
        for serve in serves:
            self._stop_serve(serve)

    def table(self) -> list[dict[str, Any]]:
        rows = []
        with self._lock:
            history = list(self._history)
        for serve in history:
            ended = serve.ended_at
            rows.append(
                {
                    "model_path": serve.spec.model_path,
                    "served_model": serve.served_model,
                    "device": serve.spec.device,
                    "gpu_memory_utilization": serve.spec.gpu_memory_utilization,
                    "tp_size": serve.spec.tp_size,
                    "port": serve.port,
                    "log": str(serve.log_path),
                    "status": "stopped" if ended is not None else "running",
                    "degraded": serve.degraded,
                    "degraded_reason": serve.degraded_reason,
                    "wall_sec": round((ended or time.time()) - serve.started_at, 3),
                }
            )
        return rows
