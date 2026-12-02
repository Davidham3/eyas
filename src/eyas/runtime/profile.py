"""Opt-in phase profiler (``EYAS_PROFILE=1``).

Appends one JSON line per phase span to ``<run_dir>/profile.jsonl``. Every
record carries ``ts`` (epoch seconds) next to ``mono`` (monotonic clock), so
the file joins with the DLC GPU sampler's epoch timestamps on one clock; the
monotonic half keeps in-process durations immune to wall-clock steps.

Profiling is diagnostic plumbing and must never fail a run: write errors are
swallowed, and an unset/zero ``EYAS_PROFILE`` turns every hook into a no-op
``nullcontext``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

__all__ = ["ENV", "Profiler", "profiled", "profiler_for"]

ENV = "EYAS_PROFILE"
_TRUE = {"1", "true", "yes", "on"}


class Profiler:
    """Append-only JSONL writer; one line per event, flushed immediately so a
    killed job still leaves a usable tail."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()  # parallel cells may share a batch profiler

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": time.time(), "mono": time.monotonic(), "event": event}
        record.update(fields)
        self._write(record)

    @contextmanager
    def span(self, event: str, **fields: Any) -> Iterator[dict[str, Any]]:
        """Time one phase. The yielded dict is merged into the closing record,
        so a hook can attach counts known only after the phase ran."""
        record: dict[str, Any] = dict(fields)
        start = time.time()
        mono = time.monotonic()
        record["mono_start"] = mono
        try:
            yield record
        except BaseException as exc:  # noqa: BLE001 — re-raised after recording
            record["status"] = "error"
            record["error"] = repr(exc)
            raise
        finally:
            end = time.time()
            record.setdefault("status", "ok")
            record.update(
                {
                    "ts": end,
                    "mono": time.monotonic(),
                    "event": event,
                    "start": start,
                    "end": end,
                    "duration_s": round(end - start, 6),
                }
            )
            self._write(record)

    def close(self) -> None:
        try:
            with self._lock:
                self._fh.close()
        except OSError:
            pass

    def _write(self, record: dict[str, Any]) -> None:
        try:
            with self._lock:
                self._fh.write(json.dumps(record, default=str) + "\n")
                self._fh.flush()
        except (OSError, ValueError):
            pass


def profiled(profiler: Profiler | None, event: str, **fields: Any) -> Any:
    """``profiler.span(...)`` when profiling is on, a no-op context otherwise."""
    if profiler is None:
        # yields a throwaway dict so hooks can fill fields unconditionally
        return nullcontext({})
    return profiler.span(event, **fields)


def profiler_for(run_dir: str | Path | None) -> Profiler | None:
    """Create the run's profiler when ``EYAS_PROFILE`` is set and a run dir
    exists; ``None`` disables every hook."""
    if run_dir is None:
        return None
    if os.environ.get(ENV, "").strip().lower() not in _TRUE:
        return None
    return Profiler(Path(run_dir) / "profile.jsonl")
