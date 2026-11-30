"""Attach mode: a child cell process rides a serve owned by the parent batch.

A parallel sweep/plan keeps ONE ServeSupervisor in the parent (one weight load
per distinct serve spec) and spawns one child process per in-flight cell. The
child must NOT launch a serve of its own — it resolves the spec key against the
parent's snapshot delivered via ``EYAS_ATTACH_SERVES`` (a single JSON array of
serve rows) and points its OpenAI client at that base_url. No ensure, no
budget re-check (the parent preflighted every distinct spec before launch).

The env var is internal plumbing, not a user surface: a row observed here
reports ``status="running"`` as an observation of the parent's serve, never as
ownership — the child never stops it.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["AttachedServe", "ENV_VAR", "load_attach", "rows"]

ENV_VAR = "EYAS_ATTACH_SERVES"


@dataclass(frozen=True)
class AttachedServe:
    spec_key: str
    base_url: str
    served_model: str
    model_path: str
    device: str | None
    gpu_memory_utilization: float
    tp_size: int
    port: int
    log: str
    started_at: float


def load_attach(env: Mapping[str, str] | None = None) -> dict[str, AttachedServe] | None:
    """Parse the parent's snapshot; None when the var is absent/empty. A
    malformed payload fails loudly here — a child silently self-launching a
    second serve is exactly what attach mode exists to prevent."""
    raw = (os.environ if env is None else env).get(ENV_VAR)
    if not raw:
        return None
    entries = json.loads(raw)
    if not isinstance(entries, list):
        raise ValueError(
            f"{ENV_VAR} must be a JSON array of serve rows, got {type(entries).__name__}"
        )
    serves = {entry["spec_key"]: AttachedServe(**entry) for entry in entries}
    return serves or None


def rows(
    attach: Mapping[str, AttachedServe] | None, *, now: float | None = None
) -> list[dict[str, Any]]:
    """Serve rows in the ServeSupervisor.table() shape, as seen from this child
    (wall_sec counts from the parent's launch time)."""
    if not attach:
        return []
    now = time.time() if now is None else now
    return [
        {
            "model_path": serve.model_path,
            "served_model": serve.served_model,
            "device": serve.device,
            "gpu_memory_utilization": serve.gpu_memory_utilization,
            "tp_size": serve.tp_size,
            "port": serve.port,
            "log": serve.log,
            "status": "running",
            "wall_sec": round(now - serve.started_at, 3),
        }
        for serve in attach.values()
    ]
