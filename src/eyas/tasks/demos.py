"""Declarative few-shot demos (M3): ``task.params.demos`` is a required
declaration at the config boundary. Declared zero (``n_shots: 0``) and
omission are different states; assembly only accepts the former."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_FORMAT = "Input: {input}\nOutput: {answer}"

_KEYS = frozenset({"n_shots", "source", "sampling", "order", "format"})
_SAMPLINGS = ("uniform", "stratified")


@dataclass(frozen=True)
class DemoSpec:
    n_shots: int
    source: str = "train"
    sampling: str = "uniform"
    order: str = "seeded_shuffle"
    format: str = DEFAULT_FORMAT


def parse_demos(raw: Any) -> DemoSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"task.params.demos must be a mapping, got {type(raw).__name__}")
    unknown = set(raw) - _KEYS
    if unknown:
        raise ValueError(f"unknown demos keys: {sorted(unknown)} (accepted: {sorted(_KEYS)})")
    if "n_shots" not in raw:
        raise ValueError("demos declaration must set n_shots (0 declares zero-shot)")
    n_shots = raw["n_shots"]
    if isinstance(n_shots, bool) or not isinstance(n_shots, int) or n_shots < 0:
        raise ValueError(f"demos n_shots must be an int >= 0, got {n_shots!r}")
    source = raw.get("source", "train")
    if source != "train":
        raise ValueError(
            f"demos source must be 'train', got {source!r} "
            "(splits are train/test/val; drawing demos from a scoring split leaks answers)"
        )
    sampling = raw.get("sampling", "uniform")
    if sampling not in _SAMPLINGS:
        raise ValueError(f"demos sampling must be one of {_SAMPLINGS}, got {sampling!r}")
    order = raw.get("order", "seeded_shuffle")
    if order != "seeded_shuffle":
        raise ValueError(f"demos order must be 'seeded_shuffle', got {order!r}")
    fmt = raw.get("format", DEFAULT_FORMAT)
    if not isinstance(fmt, str) or "{input}" not in fmt or "{answer}" not in fmt:
        raise ValueError(
            "demos format must be a string containing {input} and {answer} placeholders"
        )
    return DemoSpec(n_shots=n_shots, source=source, sampling=sampling, order=order, format=fmt)
