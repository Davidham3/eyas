"""Experiment entry point: sectioned config → assembly (capability
validation) → OptimizerLoop → persist to disk.

Component factories build task/backend/judge/protocol from the base registry
and strategy/eval_model/budget from the engine registry. Capability validation
happens at assembly time (build_run_context).
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import yaml

import eyas.builtin  # noqa: F401  registers reused components (task/backend/judge/protocol)
import eyas.engine.builtin  # noqa: F401  registers the engine components
from eyas import registry as base_registry
from eyas.backends.base import InferenceBackend, SamplingConfig
from eyas.engine import registry as engine_registry
from eyas.engine import status as status_mod
from eyas.engine.evaluation import SqliteRecordStore
from eyas.engine.strategy import OptimizerLoop, RunResult, build_run_context
from eyas.logging import get_logger, resolve_log_level
from eyas.logging import setup as setup_logging
from eyas.runtime.config import load_plugins
from eyas.runtime.profile import profiler_for
from eyas.tasks.demos import parse_demos

__all__ = [
    "build_context_from_config",
    "load_config",
    "resolve_run_dir",
    "run_experiment",
    "summarize_runs",
    "run_plan",
    "run_sweep",
]

_log = get_logger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a sectioned YAML, validate the required sections
    (task/backend/strategy), and import the ``plugins`` modules (registration
    must precede any registry lookup)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a YAML mapping: {path}")
    for section in ("task", "backend", "strategy"):
        if not isinstance(raw.get(section), dict):
            raise ValueError(
                f"config is missing required section '{section}' (must be a mapping): {path}"
            )
    load_plugins(raw)
    return raw


def _run_name(cfg: dict[str, Any]) -> str:
    """Run name: ``run.name`` when set, else the strategy_task_seed default
    (shared by the run dir layout and status.json so both say the same thing)."""
    run_cfg = cfg.get("run", {})
    name = run_cfg.get("name")
    if name:
        return str(name)
    return "{}_{}_seed{}".format(
        cfg["strategy"].get("name", "unknown"),
        cfg["task"].get("name", "unknown"),
        run_cfg.get("seed", 42),
    )


def resolve_run_dir(cfg: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Run dir for one run: ``outputs/<strategy_task_seed>/<stamp>``."""
    run_cfg = cfg.get("run", {})
    name = _run_name(cfg)
    root = Path(run_cfg.get("output_root", "outputs"))
    if output_dir is not None:
        return Path(output_dir)
    explicit = run_cfg.get("output_dir")
    if explicit:
        return Path(explicit)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = root / name / stamp
    n = 1
    while run_dir.exists():
        n += 1
        run_dir = root / name / f"{stamp}-{n}"
    return run_dir


def _parse_managed_params(params: dict[str, Any]) -> tuple[Any, dict[str, Any], float]:
    """Split ``vllm-managed`` params into (ServeSpec, client kwargs, serve
    timeout) for PREFLIGHT ONLY (budget arithmetic before any launch).

    The spec built here carries just the raw serve identity — sizing knobs and
    the device-derived gpu_memory_utilization are resolved later by
    ``resolve_managed``; a missing utilization reads as the derivative default
    so a plan mixing auto-sized cells can still be budget-checked without a
    GPU. Required keys are validated here so single-run assembly and sweep
    preflight share one parser."""
    from eyas.backends.supervisor import ServeSpec

    params = dict(params)
    if "model_path" not in params:
        raise ValueError("backend 'vllm-managed' requires params.model_path")
    spec = ServeSpec(
        model_path=params.pop("model_path"),
        gpu_memory_utilization=float(params.pop("gpu_memory_utilization", 0.9)),
        tp_size=int(params.pop("tp_size", 1)),
        device=params.pop("device", None),
        serve_args=tuple(params.pop("serve_args", ())),
    )
    serve_timeout_sec = float(params.pop("serve_timeout_sec", 1200.0))
    return spec, params, serve_timeout_sec


#: keys the sizer consumes from ``backend.params``; they are popped before the
#: remaining params pass through to the OpenAI client constructor.
_SIZER_KEYS = (
    "gpu_memory_utilization",
    "tp_size",
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "kv_cache_dtype",
    "max_inflight",
)
_DEFAULT_PROMPT_BOUND = 8192


def resolve_managed(
    section: dict[str, Any], *, prompt_upper_bound: int = _DEFAULT_PROMPT_BOUND
) -> tuple[Any, dict[str, Any], float, Any]:
    """Resolve one managed backend section into (ServeSpec, client kwargs,
    serve timeout, ServingProfile|None).

    With ``params.auto_size`` (default true) the device is probed, the
    checkpoint footprint read, and every unset sizing knob derived from the
    KV budget; the audit trail lands on ``section["resolved"]`` so it follows
    the config into run_config.json. ``auto_size: false`` restores the manual
    contract exactly (explicit values only, no probe, no resolved block).
    Explicit declarations always win; an impossible one raises SizingConflict
    with the number that does fit."""
    from eyas.backends.sizing import read_footprint, size_serving

    params = dict(section.get("params") or {})
    model_path = params.pop("model_path", None)
    if not model_path:
        raise ValueError("backend 'vllm-managed' requires params.model_path")
    prompt_upper_bound = int(params.pop("prompt_upper_bound", prompt_upper_bound))
    auto = bool(params.pop("auto_size", True))
    declared = {key: params[key] for key in _SIZER_KEYS if params.get(key) is not None}

    profile = None
    if auto:
        from eyas.backends import probe as probe_mod

        try:
            devices = probe_mod.probe_devices(params.get("device"))
        except RuntimeError as exc:
            raise RuntimeError(
                f"{exc} — or set backend.params.auto_size: false and declare the"
                " serving parameters explicitly"
            ) from exc
        if not devices:
            raise RuntimeError(
                "auto_size found no probeable GPU"
                f" (device={params.get('device')!r}); set backend.params.auto_size:"
                " false and declare the serving parameters explicitly"
            )
        device = devices[0]
        footprint = read_footprint(model_path)
        profile = size_serving(
            device=device,
            footprint=footprint,
            prompt_upper_bound=prompt_upper_bound,
            declared=declared,
        )
        for note in profile.notes:
            _log.info("auto_size: %s", note)
        _log.info(
            "auto_size on %s: max_model_len=%d max_num_seqs=%d"
            " max_num_batched_tokens=%d kv_cache_dtype=%s tp_size=%d",
            device.name,
            profile.max_model_len,
            profile.max_num_seqs,
            profile.max_num_batched_tokens,
            profile.kv_cache_dtype,
            profile.tp_size,
        )
        section["resolved"] = {
            "model_path": str(model_path),
            "device": {
                "index": device.index,
                "name": device.name,
                "total_memory_gb": device.total_memory_gb,
                "free_memory_gb": device.free_memory_gb,
                "sm_count": device.sm_count,
                "capability": list(device.capability),
            },
            "footprint": {
                "weight_bytes": footprint.weight_bytes,
                "source": footprint.source,
                "quantization": footprint.quantization,
                "layers": footprint.layers,
                "kv_heads": footprint.kv_heads,
                "head_dim": footprint.head_dim,
                "max_position": footprint.max_position,
                "kv_bytes_per_token": footprint.kv_bytes_per_token,
            },
            "profile": {
                "gpu_memory_utilization": profile.gpu_memory_utilization,
                "max_model_len": profile.max_model_len,
                "max_num_seqs": profile.max_num_seqs,
                "max_num_batched_tokens": profile.max_num_batched_tokens,
                "tp_size": profile.tp_size,
                "kv_cache_dtype": profile.kv_cache_dtype,
                "max_inflight": profile.max_inflight,
                "kv_pool_bytes": profile.kv_pool_bytes,
                "sources": dict(profile.sources),
                "notes": list(profile.notes),
            },
        }
        utilization = profile.gpu_memory_utilization
        tp_size = profile.tp_size
        sizing: dict[str, Any] = {
            "max_model_len": profile.max_model_len,
            "max_num_seqs": profile.max_num_seqs,
            "max_num_batched_tokens": profile.max_num_batched_tokens,
            "kv_cache_dtype": profile.kv_cache_dtype,
        }
        for key in _SIZER_KEYS:
            if key == "max_inflight":
                continue  # client-side knob: passes through to OpenAIBackend
            params.pop(key, None)
    else:
        utilization = params.pop("gpu_memory_utilization", None)
        if utilization is None:
            raise ValueError(
                "backend 'vllm-managed' requires params.gpu_memory_utilization"
                " when auto_size is false (per-device declared budgets must sum"
                " to <= 0.95; no default)"
            )
        utilization = float(utilization)
        tp_size = int(params.pop("tp_size", 1))
        sizing = {
            key: params.pop(key, None)
            for key in (
                "max_model_len",
                "max_num_seqs",
                "max_num_batched_tokens",
                "kv_cache_dtype",
            )
        }

    from eyas.backends.supervisor import ServeSpec

    spec = ServeSpec(
        model_path=model_path,
        gpu_memory_utilization=utilization,
        tp_size=tp_size,
        device=params.pop("device", None),
        serve_args=tuple(params.pop("serve_args", ())),
        **sizing,
    )
    serve_timeout_sec = float(params.pop("serve_timeout_sec", 1200.0))
    return spec, params, serve_timeout_sec, profile


def _build_managed_backend(cfg: dict[str, Any], supervisor: Any | None) -> Any:
    """``vllm-managed``: a supervised ``vllm serve`` + an OpenAI client pointed
    at it. Sizing is resolved (and audited on ``backend.resolved``) and the
    budget is checked BEFORE any process launches. A warm serve also gets the
    short calibration burst, once per launch."""
    from eyas.backends.supervisor import check_budget

    params = cfg.setdefault("params", {})
    calibrate = bool(params.pop("calibrate", True))
    # resolve_managed writes ``resolved`` onto this same section, so the audit
    # block reaches run_config.json
    spec, client_params, _timeout, _profile = resolve_managed(cfg)
    check_budget([spec])
    if supervisor is None:
        raise RuntimeError(
            "backend 'vllm-managed' needs a run-owned ServeSupervisor"
            " (assemble via run_experiment / build_context_from_config with supervisor=)"
        )
    serve = supervisor.ensure(spec)
    from eyas.backends.openai_api import OpenAIBackend

    backend = OpenAIBackend(base_url=serve.base_url, model=serve.served_model, **client_params)
    if not calibrate:
        return backend
    calibration = getattr(serve, "calibration", None)
    if calibration is None:
        try:
            calibration = backend.calibrate()
        except Exception as exc:  # noqa: BLE001 — the serve works; calibration is advisory
            _log.warning("calibration skipped: %s", exc)
            calibration = None
        serve.calibration = calibration
    if calibration is None:
        return backend
    resolved = cfg.get("resolved")
    if isinstance(resolved, dict):
        resolved["calibration"] = dict(calibration)
        profile = resolved.get("profile")
        # an explicit max_inflight always wins; otherwise the measured window
        # replaces the sizer's rule-of-thumb and the swap is recorded
        if isinstance(profile, dict) and "max_inflight" not in params:
            previous = profile.get("max_inflight")
            profile["max_inflight"] = backend.max_inflight = int(
                calibration["recommended_inflight"]
            )
            sources = profile.get("sources")
            if isinstance(sources, dict):
                sources["max_inflight"] = "calibrated"
            notes = profile.get("notes")
            if isinstance(notes, list):
                notes.append(
                    f"max_inflight {previous} -> {profile['max_inflight']} from calibration"
                )
    _log.info(
        "calibration: rps=%.2f p50=%.3fs recommended_inflight=%d",
        calibration["rps"],
        calibration["p50_latency_sec"],
        calibration["recommended_inflight"],
    )
    return backend


#: backend names the runtime intercepts as a supervised serve + OpenAI client.
#: "vllm" is sugar for "vllm-managed" (0.2.0 RULING: one transport — the
#: in-process engine is deleted, not deprecated; M0.3 proved byte-identical
#: greedy outputs across the two transports before the flip).
_MANAGED_NAMES = frozenset({"vllm", "vllm-managed"})


def _build_backend(cfg: dict[str, Any], *, supervisor: Any | None = None) -> Any:
    if cfg["name"] in _MANAGED_NAMES:
        return _build_managed_backend(cfg, supervisor)
    backend = base_registry.get("backend", cfg["name"])(**cfg.get("params", {}))
    return backend


def resolve_routing(cfg: dict[str, Any]) -> dict[str, str]:
    """Validate the backends/routing surface at assembly (fail-fast, survives
    -O): routing keys are known tiers, values name declared backends, 'exec'
    is reserved for the execution backend, and aux deployment sampling is an
    explicit M2 boundary (one global deployment sampling: backend.sampling)."""
    from eyas.engine.sampling import DEFAULT_TIERS

    backends = cfg.get("backends") or {}
    routing = cfg.get("routing") or {}
    if "exec" in backends:
        raise ValueError("backends name 'exec' is reserved for the execution backend (backend:)")
    for name, section in backends.items():
        if "sampling" in section:
            raise ValueError(
                f"backends.{name}.sampling is not supported: deployment sampling is global"
                " (backend.sampling); aux roles inherit it"
            )
    unknown_tiers = sorted(set(routing) - set(DEFAULT_TIERS))
    if unknown_tiers:
        raise ValueError(
            f"routing keys {unknown_tiers} are not known tiers; known: {sorted(DEFAULT_TIERS)}"
        )
    unknown_targets = sorted(set(routing.values()) - set(backends))
    if unknown_targets:
        raise ValueError(
            f"routing targets {unknown_targets} name no declared backend; declared: {sorted(backends)}"
        )
    return dict(routing)


def _build_backends(
    cfg: dict[str, Any], *, supervisor: Any | None = None, trace_recorder: Any | None = None
) -> dict[str, Any]:
    """One client per role (exec + backends.*), each wrapped traced→normalized.
    The per-device budget preflight covers EVERY managed spec (distinct specs
    only — identical specs reuse one serve) and runs before any launch."""
    from eyas.backends.normalize import NormalizingBackend
    from eyas.backends.supervisor import check_budget
    from eyas.runtime.trace import TracedBackend

    sections = {"exec": cfg["backend"], **(cfg.get("backends") or {})}
    managed: dict[str, Any] = {}
    for section in sections.values():
        if section.get("name") in _MANAGED_NAMES:
            spec, _, _ = _parse_managed_params(section.get("params", {}))
            managed[spec.key()] = spec
    if managed:
        check_budget(list(managed.values()))
    backends: dict[str, Any] = {}
    for role, section in sections.items():
        backend = _build_backend(section, supervisor=supervisor)
        if trace_recorder is not None:
            backend = TracedBackend(backend, trace_recorder, role=role)
        backends[role] = NormalizingBackend(backend)
    return backends


def _build_task(cfg: dict[str, Any]) -> Any:
    params = dict(cfg.get("params", {}))
    if "demos" not in params:
        raise ValueError(
            f"task {cfg['name']!r}: task.params.demos is required "
            "(declare n_shots: 0 for zero-shot; omission is refused)"
        )
    spec = parse_demos(params.pop("demos"))
    task = base_registry.get("task", cfg["name"])(**params)
    task.demos = spec
    return task


def _build_eval_model(cfg: dict[str, Any], task: Any) -> Any:
    name = cfg.get("name", "absolute")
    # registry lookup first: an unknown name fails fast here, never
    # silently degrades to the absolute model
    cls = engine_registry.get("eval_model", name)
    if name == "compare":
        judge_name = cfg.get("params", {}).get("pairwise_judge")
        pairwise_judge = engine_registry.get("pairwise_judge", judge_name)() if judge_name else None
        return cls(pairwise_judge=pairwise_judge)
    if name == "absolute":
        produces = frozenset({o.key for o in task.objectives} | {"parse_fail"})
        return cls(produces=produces)
    raise ValueError(
        f"eval_model {name!r} is registered but the runtime config builder "
        "cannot construct it from config yet (known limitation: construction "
        "is dispatch-coded for the built-ins; register as built-in or extend "
        "_build_eval_model)"
    )


def _build_budget(cfg: dict[str, Any]) -> Any:
    name = cfg.get("name", "flat")
    budget_cls = engine_registry.get("budget", name)
    return budget_cls(**cfg.get("params", {}))


def _build_judge(cfg: dict[str, Any] | None) -> Any:
    if not cfg:
        return None
    return base_registry.get("judge", cfg["name"])(**cfg.get("params", {}))


def build_context_from_config(
    cfg: dict[str, Any],
    *,
    trace_recorder: Any | None = None,
    artifacts: Any | None = None,
    run_dir: Path | None = None,
    supervisor: Any | None = None,
    profile: Any | None = None,
) -> Any:
    run_cfg = cfg.get("run", {})
    eval_split = run_cfg.get("eval_split", "train")
    final_eval_split = (run_cfg.get("final_eval") or {}).get("split")
    task = _build_task(cfg["task"])
    if task.demos is not None and task.demos.n_shots > 0:
        scoring_splits = {eval_split, final_eval_split} - {None}
        exclude_ids = frozenset(s.id for split in scoring_splits for s in task.load_split(split))
        task.prepare_demos(seed=int(run_cfg.get("seed", 42)), exclude_ids=exclude_ids)
    protocol = base_registry.get("protocol", cfg.get("protocol", {}).get("name", "identity"))()
    routing = resolve_routing(cfg)
    backend: InferenceBackend
    if cfg.get("backends") or routing:
        from eyas.backends.routing import RoutingBackend

        backend = RoutingBackend(
            _build_backends(cfg, supervisor=supervisor, trace_recorder=trace_recorder), routing
        )
    else:
        backend = _build_backend(cfg["backend"], supervisor=supervisor)
        if trace_recorder is not None:
            from eyas.runtime.trace import TracedBackend

            backend = TracedBackend(backend, trace_recorder)
        # Response normalization sits at the outermost layer (single chokepoint):
        # text is always the clean answer; unstripped inline think would pollute
        # parse and the judge prompt.
        from eyas.backends.normalize import NormalizingBackend

        backend = NormalizingBackend(backend)
    judge = _build_judge(cfg.get("judge"))
    eval_model = _build_eval_model(cfg.get("eval_model", {"name": "absolute"}), task)
    budget = _build_budget(cfg.get("budget", {"name": "flat"}))

    strategy_cfg = cfg["strategy"]
    strategy_cls = engine_registry.get("strategy", strategy_cfg["name"])
    strategy_config = strategy_cls.config_cls(**strategy_cfg.get("params", {}))

    sampling = SamplingConfig(**cfg["backend"].get("sampling", {}))
    sampling_profiles = {
        name: SamplingConfig(**params)
        for name, params in (cfg.get("sampling_profiles") or {}).items()
    }
    store_path = run_cfg.get("cache_dir")
    store = None
    if store_path:
        # Cache identity: prompt_id hashes only the prompt text, so the demos
        # identity rides the namespace instead. Zero-shot keeps "default"
        # (its requests are byte-identical; existing caches stay valid).
        namespace = "default"
        if task.demos is not None and task.demos.n_shots > 0:
            identity = {
                "n_shots": task.demos.n_shots,
                "source": task.demos.source,
                "sampling": task.demos.sampling,
                "order": task.demos.order,
                "format": task.demos.format,
                "demo_ids": [s.id for s in task.demo_samples],
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True).encode("utf-8")
            ).hexdigest()[:12]
            namespace = f"demos:{digest}"
        store = SqliteRecordStore(path=Path(store_path), namespace=namespace)

    return build_run_context(
        strategy_cls,
        strategy_config,
        task,
        protocol,
        backend,
        eval_model,
        budget=budget,
        judge=judge,
        store=store,
        artifacts=artifacts,
        sampling=sampling,
        sampling_profiles=sampling_profiles,
        routing=routing,
        eval_split=eval_split,
        final_eval_split=final_eval_split,
        seed=int(run_cfg.get("seed", 42)),
        max_steps=int(run_cfg.get("max_steps", 400)),
        run_dir=run_dir,
        profile=profile,
    )


class _StatusCounters(TypedDict):
    """The live counter sections a status refresh reads off the context."""

    rejections: dict[str, int]
    cache: dict[str, int]


def _live_status_counters(ctx: Any) -> _StatusCounters:
    """Rejection tally + record-store hit/miss read off the assembled context
    (the in-process counter surface). ``ctx`` is None before assembly succeeds — the
    status layer then reports zeroes rather than pretending to have measurements.
    """
    if ctx is None:
        return {"rejections": {}, "cache": {"hits": 0, "misses": 0}}
    evaluator = ctx.evaluator
    store = evaluator.store
    return {
        "rejections": evaluator.planner.reject_counts,
        "cache": {
            "hits": int(getattr(store, "hits", 0)),
            "misses": int(getattr(store, "misses", 0)),
        },
    }


#: Run-section keys that only say WHERE the run lives, never WHAT it is:
#: ``output_dir`` picks the fresh run dir and ``output_root`` roots the fresh
#: run-dir layout (a resume pins the dir itself and reads neither), and
#: ``cache_dir`` is auto-defaulted into the run dir at startup. Exactly these
#: keys are excluded from the resume config fingerprint.
_PATH_ONLY_RUN_KEYS = frozenset({"output_dir", "output_root", "cache_dir"})


def _fingerprint_default(value: Any) -> str:
    """json.dumps fallback for non-JSON config values (mirrors the
    run_config.json dump's ``default=str``). Callables — mock responders in
    library/test configs — get a stable qualified-name identity: their repr
    carries a memory address, so two freshly built identical configs would
    otherwise read as a config change."""
    if callable(value):
        return f"<callable {getattr(value, '__qualname__', type(value).__name__)}>"
    return str(value)


def _without_resolved(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config identity view: drop the auto-sizer's ``resolved`` audit blocks.
    They are machine-derived (probe numbers, free memory) and injected during
    assembly, so they must never shift the resume fingerprint."""
    canonical = dict(cfg)
    backend = canonical.get("backend")
    if isinstance(backend, dict) and "resolved" in backend:
        canonical["backend"] = {k: v for k, v in backend.items() if k != "resolved"}
    backends = canonical.get("backends")
    if isinstance(backends, dict):
        canonical["backends"] = {
            name: (
                {k: v for k, v in section.items() if k != "resolved"}
                if isinstance(section, dict)
                else section
            )
            for name, section in backends.items()
        }
    return canonical


def _config_identity(cfg: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """(whole-config fingerprint, per-top-level-section hashes) of the run
    config minus the path-only run keys. An emptied run section drops out
    entirely, so the startup ``cache_dir`` default (which mutates cfg) can
    never shift the identity — fresh-run and resume sides compute the same
    values from the same user config regardless of when they call this."""
    canonical = _without_resolved(cfg)
    run_section = canonical.get("run")
    if isinstance(run_section, dict):
        trimmed = {k: v for k, v in run_section.items() if k not in _PATH_ONLY_RUN_KEYS}
        if trimmed:
            canonical["run"] = trimmed
        else:
            del canonical["run"]
    sections = {
        name: hashlib.sha256(
            json.dumps(value, sort_keys=True, default=_fingerprint_default).encode("utf-8")
        ).hexdigest()
        for name, value in canonical.items()
    }
    fingerprint = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, default=_fingerprint_default).encode("utf-8")
    ).hexdigest()
    return fingerprint, sections


def _check_resume_config(
    cfg: dict[str, Any], resume_payload: dict[str, Any], ckpt_path: Path
) -> None:
    """The resume config guard: the checkpoint's frozen fingerprint must equal
    the current config's (path-only keys excluded). A mismatch names the changed
    top-level sections via the companion per-section hashes; a checkpoint
    predating the fingerprint field is unverifiable and rejected with re-run
    guidance — never a tolerant resume, never a silent fresh start."""
    fingerprint, sections = _config_identity(cfg)
    stored = resume_payload.get("config_fingerprint")
    if stored == fingerprint:
        return
    if stored is None:
        detail = (
            "the checkpoint carries no config_fingerprint (it predates the resume "
            "config guard), so config identity cannot be verified"
        )
    else:
        stored_sections = resume_payload.get("config_sections")
        if not isinstance(stored_sections, dict):
            stored_sections = {}
        changed = sorted(
            name
            for name in set(sections) | set(stored_sections)
            if sections.get(name) != stored_sections.get(name)
        )
        detail = "changed top-level sections: " + (", ".join(changed) or "<unknown>")
    raise RuntimeError(
        f"resume config mismatch ({detail}) — {ckpt_path} was written under a different "
        "config; resume requires the identical config except the path-only keys "
        "run.output_dir / run.output_root / run.cache_dir; re-run with the original "
        "config, or start a fresh run dir without --resume"
    )


def _startup_run_dir(
    cfg: dict[str, Any], output_dir: str | Path | None, resume: str | Path | None
) -> tuple[Path, dict[str, Any] | None]:
    """Startup phase of a run: resolve the run dir (or the resume dir and its
    checkpoint), create the dir, wire the log file, and default the evaluation
    record cache into the run dir."""
    resume_payload: dict[str, Any] | None = None
    if resume is not None:
        run_dir = Path(resume)
        ckpt_path = run_dir / "checkpoint.json"
        if not ckpt_path.exists():
            raise RuntimeError(
                f"--resume target {run_dir} has no checkpoint.json — refusing a silent "
                "fresh start inside a resume dir (the run never reached a round-end "
                "checkpoint, or this is not a run dir); re-run without --resume to "
                "start fresh"
            )
        try:
            resume_payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"checkpoint at {ckpt_path} is corrupt (truncated/torn JSON: {exc}) — "
                "the evaluation records under the run dir's cache/ survive, but this "
                "checkpoint's loop position is lost (round-end writes are atomic; a "
                "torn file predates that or took external damage)"
            ) from exc
        _check_resume_config(cfg, resume_payload, ckpt_path)
    else:
        run_dir = resolve_run_dir(cfg, output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # Idempotent: a sweep re-calls per run — the file handler follows each run's dir.
    setup_logging(file=run_dir / "framework.log", level=resolve_log_level())

    # Evaluation record cache defaults to living inside the run dir (the cache
    # is checkpointed with the run dir; resubmitting the same name / resuming
    # replays already-burned requests); an explicit run.cache_dir config takes
    # precedence.
    run_section = cfg.setdefault("run", {})
    if not run_section.get("cache_dir"):
        run_section["cache_dir"] = str(run_dir / "cache" / "eyas.sqlite")
    return run_dir, resume_payload


@dataclass
class _RunParts:
    """Mutable assembly state for one run, filled step by step so a failure
    mid-assembly still leaves the pieces the status/close paths must see
    (a half-built ctx must reach both the failed-phase counters and the
    engine release in ``finally``)."""

    recorder: Any | None = None
    ctx: Any = None
    strategy: Any = None
    seeds: list[str] = field(default_factory=list)
    supervisor: Any = None
    supervisor_owned: bool = False
    profile: Any | None = None


class _StatusTracker:
    """status.json (schema v1) bookkeeping for one run: this run loop is the
    file's only writer. Written before assembly so a slow start is never
    mistaken for a run dir that never began. A resume seeds the cumulative
    fields from the file the interrupted run left behind — observation
    continuity across resume (a resumed run never reports round/cost back
    at zero)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        run_dir: Path,
        parts: _RunParts,
        resume_payload: dict[str, Any] | None,
        resume: str | Path | None,
    ) -> None:
        run_section = cfg.get("run", {})
        self._cfg = cfg
        self._run_dir = run_dir
        self._parts = parts
        self._state = status_mod.merge_status(
            status_mod.read_status(run_dir) if resume is not None else None,
            phase="starting",
            round=int(resume_payload.get("round_idx", 0)) if resume_payload else 0,
            run={
                "name": _run_name(cfg),
                "strategy": cfg["strategy"].get("name", "unknown"),
                "task": cfg["task"].get("name", "unknown"),
                "seed": int(run_section.get("seed", 42)),
                "run_dir": str(run_dir),
            },
            budget=self._budget_section(
                resume_payload.get("budget_state") if resume_payload else None
            ),
            cost=status_mod.cost_section(
                resume_payload.get("total_cost") if resume_payload else None
            ),
            cache={"hits": 0, "misses": 0},
            rejections={},
        )
        status_mod.write_status(run_dir, self._state)
        self._t = time.monotonic()

    def _budget_section(self, budget_state: Any) -> dict[str, Any]:
        return status_mod.budget_section(
            engine_registry.get("budget", (self._cfg.get("budget") or {}).get("name", "flat")),
            budget_state,
        )

    def advance(self, next_state: dict[str, Any]) -> None:
        # Rebind the run-local document so each refresh builds on the previous
        # one (history accumulates, keys this version does not know carry
        # forward); the entry just appended reports the interval since the
        # previous refresh — the span being left, not the time spent in the
        # phase being reported — measured on the run's own clock.
        now = time.monotonic()
        next_state["history"][-1]["elapsed_sec"] = round(now - self._t, 3)
        self._t = now
        # additive serves summary on every refresh (schema stays v1): an
        # observer can see which supervised serves the run is riding
        sup = self._parts.supervisor
        next_state["serves"] = sup.table() if sup is not None else []
        # routing echo rides the same additive convention ({} before assembly
        # completes and for single-role runs)
        ctx = self._parts.ctx
        next_state["routing"] = dict(ctx.routing) if ctx is not None else {}
        self._state = next_state
        status_mod.write_status(self._run_dir, next_state)

    def mark_failed(self) -> None:
        # Closed-loop for the started-run invariant: every run that wrote its
        # run-start status ends with either result.json or phase "failed" —
        # the last phase alone cannot tell "still running" from "dead". The
        # caller always re-raises (exception semantics untouched); a failed
        # status write is a lost observation, never a second error.
        try:
            self.advance(
                status_mod.merge_status(
                    self._state,
                    phase="failed",
                    round=int(self._state.get("round", 0)),
                    **_live_status_counters(self._parts.ctx),
                )
            )
        except Exception:
            _log.exception("failed to record status phase=failed in %s", self._run_dir)

    def on_round(self, snapshot: dict[str, Any]) -> None:
        payload = json.dumps(snapshot, ensure_ascii=False)
        status_mod.write_json_atomic(self._run_dir / "checkpoint.json", payload)
        # Round echo → status refresh: the round / cost values the checkpoint
        # just froze are exactly what an observer should see; so does the
        # budget water level, taken from the checkpoint's frozen budget_state.
        self.advance(
            status_mod.merge_status(
                self._state,
                phase="optimizing",
                round=int(snapshot.get("round_idx", 0)),
                budget=self._budget_section(snapshot.get("budget_state")),
                cost=status_mod.cost_section(snapshot.get("total_cost")),
                **_live_status_counters(self._parts.ctx),
            )
        )

    def mark_done(self, result: RunResult) -> None:
        self.advance(
            status_mod.merge_status(
                self._state,
                phase="done",
                round=len(result.history),
                cost=status_mod.cost_section(result.total_cost.to_json()),
                **_live_status_counters(self._parts.ctx),
            )
        )


def _assemble_parts(
    cfg: dict[str, Any],
    run_dir: Path,
    parts: _RunParts,
    resume_payload: dict[str, Any] | None = None,
    *,
    supervisor: Any = None,
) -> None:
    """Build the pieces the loop runs on — trace recorder, watchdog, artifacts,
    run context (backend/judge/eval/budget via build_context_from_config),
    strategy and seeds — filling ``parts`` as each lands."""
    parts.profile = profiler_for(run_dir)
    if parts.profile is not None:
        parts.profile.emit(
            "cell_start",
            run_dir=str(run_dir),
            name=cfg.get("run", {}).get("name"),
            strategy=cfg["strategy"].get("name"),
        )
    # First statements of the failed-phase window: the recorder's eager
    # filesystem IO (mkdir + open) must sit inside the window, otherwise a
    # trace-path failure strands the run at phase "starting" with no
    # result.json (the started-run invariant's hole).
    if cfg.get("run", {}).get("trace"):
        from eyas.runtime.trace import TraceRecorder

        parts.recorder = TraceRecorder(
            run_dir / "trace.jsonl",
            labels={"strategy": cfg["strategy"].get("name", "unknown")},
        )

    from eyas.engine.artifacts import ArtifactStore
    from eyas.watchdog import start_watchdog

    # Hang protection: bump is already stamped in evaluation/loop; here we
    # start the watchdog thread consuming it.
    start_watchdog(cfg.get("run", {}).get("watchdog_stall_sec"))
    artifacts = ArtifactStore(path=run_dir / "artifacts")
    if resume_payload is not None:
        # Reload BEFORE assembly validation: a resumed downstream consumer must
        # find its upstream artifacts (consumes ⊆ available). The checkpoint's
        # frozen manifest is the integrity cross-check — an address it carries
        # that is missing or altered on disk is a genuine inconsistency between
        # the checkpoint and the run dir, so fail fast instead of continuing
        # with an amputated store.
        artifacts.load()
        reloaded = artifacts.manifest()
        for address, digest in (resume_payload.get("artifacts") or {}).items():
            if reloaded.get(address) != digest:
                raise RuntimeError(
                    f"checkpoint artifact {address!r} is missing or altered on disk "
                    f"(checkpoint digest {digest}, found {reloaded.get(address)!r}) — "
                    f"{run_dir / 'artifacts'} no longer matches the checkpoint"
                )
    if cfg.get("backend", {}).get("name") in _MANAGED_NAMES:
        if supervisor is None:
            from eyas.backends.supervisor import ServeSupervisor

            # run-owned: created here, stopped in _release_parts — a serve must
            # never outlive the run that launched it
            supervisor = ServeSupervisor(
                run_dir,
                health_timeout_sec=cfg["backend"]
                .get("params", {})
                .get("serve_timeout_sec", 1200.0),
            )
            parts.supervisor_owned = True
        # a sweep/plan-shared supervisor arrives from the caller: reuse it,
        # and leave its teardown to the batch's finally
        parts.supervisor = supervisor
    parts.ctx = build_context_from_config(
        cfg,
        trace_recorder=parts.recorder,
        artifacts=artifacts,
        run_dir=run_dir,
        supervisor=parts.supervisor,
        profile=parts.profile,
    )
    # the startup config identity rides into every checkpoint snapshot (the
    # resume guard compares against it); path-only keys are excluded, so the
    # startup cache_dir default (a cfg mutation) cannot shift it
    parts.ctx.config_fingerprint, parts.ctx.config_sections = _config_identity(cfg)
    strategy_cls = engine_registry.get("strategy", cfg["strategy"]["name"])
    strategy_config = strategy_cls.config_cls(**cfg["strategy"].get("params", {}))
    parts.strategy = strategy_cls(strategy_config, parts.ctx)
    seeds = cfg["strategy"].get("seeds") or [parts.ctx.task.default_prompt]
    parts.seeds = list(seeds)


def _redacted_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deep copy of the run config for the run_config.json dump: a literal
    ``backend.params.api_key`` is a credential and must never land in the run
    dir in plaintext. Only the dump copy is redacted — the live cfg (resume
    config fingerprint, running backend) keeps the real key. ``api_key_env``
    is an env-var NAME, not a secret, and stays visible."""
    redacted = copy.deepcopy(cfg)
    backend = redacted.get("backend")
    params = backend.get("params") if isinstance(backend, dict) else None
    if isinstance(params, dict) and "api_key" in params:
        params["api_key"] = "***REDACTED***"
    return redacted


def _run_and_finalize(
    cfg: dict[str, Any],
    run_dir: Path,
    parts: _RunParts,
    resume_payload: dict[str, Any] | None,
    tracker: _StatusTracker,
) -> RunResult:
    """Run the loop to completion, then finalize (result.json / run_config.json
    + the "done" status refresh)."""
    result = OptimizerLoop(parts.ctx).run(
        parts.strategy, list(parts.seeds), resume=resume_payload, on_round=tracker.on_round
    )
    # Finalization lives INSIDE the failed-phase window: a result.json /
    # run_config.json write failure (disk full, IO error) after a completed
    # loop is still a lost observation and must leave phase "failed" —
    # otherwise the run dies at "optimizing" with neither close. The live
    # counters are read before the finally chain releases the store/engine.
    result.export(
        run_dir / "result.json",
        serves=parts.supervisor.table() if parts.supervisor is not None else [],
        routing=parts.ctx.routing,
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(_redacted_config(cfg), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    tracker.mark_done(result)
    return result


def _release_parts(parts: _RunParts) -> None:
    """Release the run's backend client at the end of the run. The core is no
    longer a resident in-process engine (0.2.0: one HTTP transport), so the
    per-run close is always correct — there is no shared core to spare. Serve
    teardown is ownership-gated: a run-owned supervisor dies with the run, a
    sweep/plan-shared one is stopped by the batch's finally."""
    if parts.ctx is not None:
        parts.ctx.evaluator.backend.close()
    if parts.supervisor is not None and parts.supervisor_owned:
        # clearing the slot keeps a second release (the finally chain can run
        # twice) from double-stopping
        parts.supervisor.stop_all()
        parts.supervisor = None
    if parts.recorder is not None:
        parts.recorder.close()
    if parts.profile is not None:
        parts.profile.close()


def run_experiment(
    cfg: dict[str, Any],
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
    *,
    supervisor: Any = None,
) -> RunResult:
    """Run an experiment; when ``resume`` points at an existing run dir,
    resume from checkpoint.json.

    Phases: startup (run dir + checkpoint + logging), status bootstrap,
    assembly of the parts, the optimizer loop with finalization — the whole
    span from the run-start status write through finalization is the
    failed-phase window: assembly failures, mid-loop failures, and
    finalization-write failures all leave phase "failed" behind (propagation
    unchanged after; mark_failed treats a failed finalization as a lost
    observation, never as a second error).
    """
    run_dir, resume_payload = _startup_run_dir(cfg, output_dir, resume)
    parts = _RunParts()
    tracker = _StatusTracker(cfg, run_dir, parts, resume_payload, resume)
    try:
        _assemble_parts(cfg, run_dir, parts, resume_payload, supervisor=supervisor)
        result = _run_and_finalize(cfg, run_dir, parts, resume_payload, tracker)
        if parts.profile is not None:
            parts.profile.emit("cell_end", status="ok", run_dir=str(run_dir))
    except BaseException as exc:
        tracker.mark_failed()
        if parts.profile is not None:
            parts.profile.emit("cell_end", status="error", error=repr(exc), run_dir=str(run_dir))
        raise
    finally:
        _release_parts(parts)
    return result


def _shared_supervisor(configs: list[dict[str, Any]], log_dir: Path) -> Any:
    """One ServeSupervisor for a whole sharing sweep/plan, or None when no
    config is managed. Preflight: the DISTINCT specs (identical specs reuse
    one serve, so they must not be double-counted) must fit the per-device
    budget together — co-resident serves are refused before any run starts."""
    managed: list[dict[str, Any]] = []
    for cfg in configs:
        sections = [cfg.get("backend", {}), *(cfg.get("backends") or {}).values()]
        managed.extend(
            section.get("params", {})
            for section in sections
            if section.get("name") in _MANAGED_NAMES
        )
    if not managed:
        return None
    from eyas.backends.supervisor import ServeSupervisor, check_budget

    parsed = [_parse_managed_params(params) for params in managed]
    distinct = {spec.key(): spec for spec, _, _ in parsed}
    check_budget(list(distinct.values()))
    return ServeSupervisor(log_dir, health_timeout_sec=max(t for _, _, t in parsed))


def run_sweep(
    configs: list[dict[str, Any]], output_root: str | Path, *, share_backends: bool = False
) -> list[Path]:
    """Run multiple configs sequentially into ``output_root/<idx>-<name>/``;
    any failure aborts the whole sweep.

    ``share_backends=True`` gives managed backends ONE supervisor whose serves
    are reused across runs by ServeSpec key (one ``vllm serve`` per model tag,
    one weight load per distinct serve spec instead of one per config). Default
    False keeps the fully isolated per-run assembly — including per-run client
    close and per-run serve teardown.
    """
    output_root = Path(output_root)
    entries: list[tuple[dict[str, Any], Path]] = []
    for index, cfg in enumerate(configs):
        name = str(cfg.get("run", {}).get("name", f"run{index}"))
        entries.append((cfg, output_root / f"{index:02d}-{name}"))
    supervisor = _shared_supervisor(configs, output_root) if share_backends else None
    run_dirs: list[Path] = []
    try:
        for cfg, run_dir in entries:
            # failure propagates up; the finally still tears every serve down
            run_experiment(cfg, output_dir=run_dir, supervisor=supervisor)
            run_dirs.append(run_dir)
    finally:
        if supervisor is not None:
            supervisor.stop_all()
    return run_dirs


def run_plan(
    entries: list[tuple[dict[str, Any], Path]],
    *,
    parallel: int = 1,
    continue_on_error: bool = True,
) -> dict[str, str | None]:
    """Execute a sweep PLAN: explicit (config, run_dir) pairs, one process, one
    shared supervisor — the serve weight-load amortizes across the whole plan
    (plans span datasets on purpose: the serve is dataset-independent, so a
    batch of datasets on one model tag pays exactly ONE weight load). One
    ``vllm serve`` per distinct serve spec across the whole plan, torn down in
    the plan's finally.

    ``parallel`` cells run at once (default 1 = sequential). Cells are isolated
    by run dir (checkpoint, records, profile), and a shared serve starts once
    no matter how many cells ensure it concurrently. The width is the caller's
    call: too wide saturates the serve's request slots and per-cell latency
    climbs without throughput gain.

    Unlike run_sweep, a failed run is contained BY DEFAULT: runs are
    checkpoint-isolated (run dir = checkpoint), so one poisoned config must not
    sacrifice an otherwise healthy multi-hour plan. Outcomes map run_dir ->
    None (success) or the error repr; the CLI surfaces any failure as a
    non-zero exit. ``continue_on_error=False`` restores fail-fast (the first
    failure cancels cells that have not started and is re-raised after the
    running ones stop).
    """
    if parallel < 1:
        raise ValueError(f"parallel must be >= 1 (got {parallel})")
    supervisor = _shared_supervisor(
        [cfg for cfg, _ in entries], Path(entries[0][1]).parent if entries else Path(".")
    )
    outcomes: dict[str, str | None] = {}
    outcomes_lock = threading.Lock()

    def _run_one(entry: tuple[dict[str, Any], Path]) -> None:
        cfg, run_dir = entry
        name = str(cfg.get("run", {}).get("name", "unnamed"))
        try:
            run_experiment(cfg, output_dir=run_dir, supervisor=supervisor)
            outcome: str | None = None
        except Exception as exc:  # noqa: BLE001 — contained, counted, re-surfaced by the caller
            outcome = repr(exc)
            _log.error("[plan] run %s failed: %r (plan continues)", name, exc)
            if not continue_on_error:
                raise
        with outcomes_lock:
            outcomes[str(run_dir)] = outcome

    try:
        if parallel == 1:
            for entry in entries:
                _run_one(entry)
        else:
            with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="eyas-cell") as pool:
                futures = [pool.submit(_run_one, entry) for entry in entries]
                failure: BaseException | None = None
                for index, future in enumerate(futures):
                    try:
                        future.result()
                    except BaseException as exc:  # noqa: BLE001 — re-raised below
                        if failure is None:
                            failure = exc
                            for pending in futures[index + 1 :]:
                                pending.cancel()
                if failure is not None:
                    raise failure
    finally:
        if supervisor is not None:
            supervisor.stop_all()
    return outcomes


def summarize_runs(run_dirs: list[Path]) -> str:
    """Cross-run summary markdown (delegates to :mod:`eyas.engine.report`)."""
    from eyas.engine.report import report_runs

    return report_runs(run_dirs, fmt="md")
