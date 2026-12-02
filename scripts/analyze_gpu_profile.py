#!/usr/bin/env python3
"""Join a job's GPU samples with the engine's phase profile.

Reads, under one directory (a cell run dir, a batch job dir, or any ancestor):

- ``gpu_util.csv``   1 Hz sampler rows (epoch-prefixed new format; the legacy
                     headerless ``timestamp,utilization.gpu,memory.used`` rows
                     are also accepted, interpreted as UTC)
- ``profile.jsonl``  ``EYAS_PROFILE=1`` phase spans (epoch + monotonic clock)
- ``trace.jsonl``    fallback busy map for runs predating the profiler
                     (``llm_batch`` records: ``ts`` epoch, ``latency_ms``)

and reports the idle fraction, the longest idle windows with the phase each
one overlaps, and a per-phase utilization table. Everything joins on epoch
seconds, so the container's TZ never enters the arithmetic.

Width boundary: when cell windows overlap (``eyas sweep --plan --parallel N``
with N > 1), the per-phase util table is withheld and idle attribution turns
job-level, because a sample inside one cell's span may be another cell's
traffic. Job-level util, idle fraction and per-cell wall stay valid. The mode
is detected from the ``cell_start``/``cell_end`` markers, not declared.

Usage:
    python scripts/analyze_gpu_profile.py --run-dir <dir> [--plan plan.tsv]
        [--threshold 20] [--min-idle 5] [--top 10]

A batch job's cells live outside the job dir (one ``outputs/<cell>_s<seed>/``
tree per dataset); pass ``--plan <plan.tsv>`` to fold all of them into the
span search.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Sample:
    epoch: float
    util: float
    mem_used_mib: float | None = None


@dataclass(frozen=True)
class Span:
    name: str
    start: float
    end: float


@dataclass(frozen=True)
class CellWindow:
    name: str
    start: float
    end: float


def _num(raw: str) -> float | None:
    token = raw.strip().split()[0] if raw.strip() else ""
    try:
        return float(token)
    except ValueError:
        return None


def parse_gpu_csv(path: Path) -> list[Sample]:
    """Both sampler generations, sorted by epoch; N/A cells are dropped."""
    rows = [r for r in csv.reader(path.read_text(encoding="utf-8").splitlines()) if r]
    if not rows:
        return []
    samples: list[Sample] = []
    header = rows[0]
    modern = bool(header) and header[0].strip().lower() == "epoch"
    for row in rows[1:] if modern else rows:
        try:
            if modern:
                epoch = float(row[0])
                util = _num(row[2])
                mem = _num(row[3]) if len(row) > 3 else None
            else:
                # nvidia-smi csv timestamp: "2026/12/01 03:14:15.123, 95 %, 123 MiB"
                stamp = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
                epoch = stamp.replace(tzinfo=UTC).timestamp()
                util = _num(row[1])
                mem = _num(row[2]) if len(row) > 2 else None
        except (IndexError, ValueError):
            continue
        if util is None:
            continue
        samples.append(Sample(epoch, util, mem))
    samples.sort(key=lambda s: s.epoch)
    return samples


def parse_profile(path: Path) -> list[Span]:
    spans: list[Span] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        start, end = record.get("start"), record.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        fields = {
            k: v
            for k, v in record.items()
            if k not in {"ts", "mono", "event", "start", "end", "duration_s"}
        }
        label = record.get("event", "?")
        if fields:
            label += "[" + ",".join(f"{k}={v}" for k, v in sorted(fields.items())) + "]"
        spans.append(Span(label, float(start), float(end)))
    return spans


def parse_cell_window(path: Path) -> CellWindow | None:
    """A run's own wall window from its ``cell_start``/``cell_end`` markers.

    A killed run has no ``cell_end``; the file's span extent stands in so a
    crashed cell still counts toward the concurrency check.
    """
    start: float | None = None
    end: float | None = None
    first = last = None
    name = path.parent.name
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = record.get("ts")
        if isinstance(ts, (int, float)):
            first = float(ts) if first is None else min(first, float(ts))
            last = float(ts) if last is None else max(last, float(ts))
        if record.get("event") == "cell_start" and isinstance(ts, (int, float)):
            start = float(ts)
            name = str(record.get("name") or name)
        elif record.get("event") == "cell_end" and isinstance(ts, (int, float)):
            end = float(ts)
    if start is None or last is None:
        return None
    return CellWindow(name, start, max(start, float(end if end is not None else last)))


def max_concurrency(windows: list[CellWindow]) -> int:
    """Peak number of cell windows alive at once (1 = strictly sequential)."""
    events = [(w.start, 1) for w in windows] + [(w.end, -1) for w in windows]
    events.sort(key=lambda e: (e[0], e[1]))  # an end and a start at one epoch touch, not overlap
    active = peak = 0
    for _epoch, delta in events:
        active += delta
        peak = max(peak, active)
    return peak


def _parallel_attribution(window: tuple[float, float, float], cells: list[CellWindow]) -> str:
    start, end, _ = window
    active = [w.name for w in cells if w.start < end and w.end > start]
    if len(active) > 1:
        names = ", ".join(active[:4]) + (", ..." if len(active) > 4 else "")
        return f"ambiguous: {len(active)} cells active ({names}); phase attribution needs width=1"
    if active:
        return f"{active[0]} (only cell active)"
    return "unattributed (no cell window overlaps)"


def parse_trace_busy(path: Path) -> list[Span]:
    """Inference-request windows from trace.jsonl (profiler-less fallback)."""
    spans: list[Span] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("kind") != "llm_batch":
            continue
        end = record.get("ts")  # trace ts is the batch's COMPLETION time
        latency_ms = record.get("latency_ms")
        if not isinstance(end, (int, float)):
            continue
        start = end - (float(latency_ms) / 1000.0 if isinstance(latency_ms, (int, float)) else 0.0)
        spans.append(Span(f"llm_batch(n={record.get('n_requests', '?')})", start, end))
    return spans


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def idle_windows(
    samples: list[Sample], threshold: float, min_sec: float, max_gap: float = 5.0
) -> list[tuple[float, float, float]]:
    """Consecutive low-util samples → (start, end, mean_util) windows."""
    windows: list[list[float]] = []
    current: list[float] = []
    for sample in samples:
        low = sample.util < threshold
        if low and current and sample.epoch - current[2] <= max_gap:
            current[1], current[2] = sample.epoch, sample.epoch
            current[3] += sample.util
            current[4] += 1
        elif low:
            if current:
                windows.append(current)
            current = [sample.epoch, sample.epoch, sample.epoch, sample.util, 1]
        elif current:
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    out = []
    for start, end, _last, total, count in windows:
        # a 1 Hz sample covers the second it starts: the last low sample's
        # window closes one second after its epoch
        if end + 1 - start >= min_sec:
            out.append((start, end + 1, total / count))
    out.sort(key=lambda w: w[1] - w[0], reverse=True)
    return out


def phase_table(samples: list[Sample], spans: list[Span], threshold: float) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for span in spans:
        bucket = merged.setdefault(
            span.name, {"name": span.name, "seconds": 0.0, "util": [], "spans": 0}
        )
        bucket["spans"] += 1
        bucket["seconds"] += span.end - span.start
        for sample in samples:
            if span.start <= sample.epoch <= span.end:
                bucket["util"].append(sample.util)
    rows = []
    for bucket in merged.values():
        utils = bucket["util"]
        rows.append(
            {
                "name": bucket["name"],
                "spans": bucket["spans"],
                "seconds": bucket["seconds"],
                "mean_util": statistics.fmean(utils) if utils else None,
                "idle_pct": (
                    100.0 * sum(u < threshold for u in utils) / len(utils) if utils else None
                ),
            }
        )
    rows.sort(key=lambda r: r["seconds"], reverse=True)
    return rows


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _attribute(window: tuple[float, float, float], spans: list[Span]) -> str:
    start, end, _ = window
    hits = []
    for span in spans:
        covered = _overlap(start, end, span.start, span.end)
        if covered > 0:
            hits.append((covered / (end - start), span.name))
    hits.sort(reverse=True)
    if not hits:
        return "unattributed (no engine span overlaps)"
    return ", ".join(f"{name} {100 * frac:.0f}%" for frac, name in hits[:4])


def parse_plan(plan: Path) -> list[Path]:
    """Run dirs (second TSV column) from a ``gen_batch_plan.py`` plan file."""
    dirs: list[Path] = []
    for line in plan.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1].strip():
            dirs.append(Path(parts[1].strip()))
    return dirs


def analyze(
    run_dir: Path,
    *,
    threshold: float,
    min_idle: float,
    top: int,
    extra_roots: list[Path] | None = None,
) -> dict[str, Any]:
    gpu_files = sorted(run_dir.rglob("gpu_util.csv"))
    search_roots = [run_dir, *(extra_roots or [])]
    profile_files = sorted({p for root in search_roots for p in root.rglob("profile.jsonl")})
    trace_files = sorted({p for root in search_roots for p in root.rglob("trace.jsonl")})
    report: dict[str, Any] = {
        "gpu_files": [str(p) for p in gpu_files],
        "profile_files": [str(p) for p in profile_files],
        "trace_files": [str(p) for p in trace_files],
        "jobs": [],
    }
    for gpu_path in gpu_files:
        samples = parse_gpu_csv(gpu_path)
        if not samples:
            continue
        job_root = gpu_path.parent
        job_profiles = [p for p in profile_files if job_root in p.parents] or profile_files
        profiles = [parse_profile(p) for p in job_profiles]
        cells = [w for w in (parse_cell_window(p) for p in job_profiles) if w is not None]
        concurrency = max_concurrency(cells)
        spans = [s for group in profiles for s in group]
        fallback = False
        if not spans:
            spans = [s for p in trace_files for s in parse_trace_busy(p)]
            fallback = bool(spans)
        utils = [s.util for s in samples]
        windows = idle_windows(samples, threshold, min_idle)[:top]
        job = {
            "gpu_file": str(gpu_path),
            "samples": len(samples),
            "start": samples[0].epoch,
            "end": samples[-1].epoch,
            "mean_util": statistics.fmean(utils),
            "median_util": statistics.median(utils),
            "idle_pct": 100.0 * sum(u < threshold for u in utils) / len(utils),
            "busy_source": "trace" if fallback else ("profile" if spans else "none"),
            "mode": "parallel" if concurrency > 1 else "sequential",
            "max_concurrency": concurrency,
            "cells": [
                {
                    "name": cell.name,
                    "start": cell.start,
                    "end": cell.end,
                    "seconds": cell.end - cell.start,
                }
                for cell in sorted(cells, key=lambda c: c.start)
            ],
            "idle_windows": [
                {
                    "start": start,
                    "end": end,
                    "seconds": end - start,
                    "mean_util": mean,
                    "attribution": (
                        _parallel_attribution((start, end, mean), cells)
                        if concurrency > 1
                        else _attribute((start, end, mean), spans)
                    ),
                }
                for start, end, mean in windows
            ],
            # width>1: overlapping spans make "util during phase X" mix another
            # cell's traffic, so the phase table is withheld rather than fudged
            "phases": (
                phase_table(samples, spans, threshold)
                if spans and not fallback and concurrency <= 1
                else []
            ),
        }
        report["jobs"].append(job)
    report["threshold"] = threshold
    report["min_idle_sec"] = min_idle
    return report


def render(report: dict[str, Any]) -> str:
    lines: list[str] = []
    if not report["gpu_files"]:
        lines.append("no gpu_util.csv found under the given directory")
    for job in report["jobs"]:
        lines.append(f"GPU: {job['gpu_file']}")
        lines.append(
            f"  window {_iso(job['start'])} → {_iso(job['end'])}"
            f"  ({job['end'] - job['start']:.0f}s, {job['samples']} samples)"
        )
        lines.append(
            f"  util mean {job['mean_util']:.1f}% median {job['median_util']:.1f}%"
            f"  idle(<{report['threshold']:.0f}%) {job['idle_pct']:.1f}%"
            f"  busy map: {job['busy_source']}"
        )
        lines.append(f"  mode: {job['mode']} (max cell concurrency {job['max_concurrency']})")
        if job["mode"] == "parallel":
            lines.append(
                "  width>1: per-phase util table withheld (overlapping cells mix);"
                " idle attribution is job-level"
            )
        if job["cells"]:
            lines.append("  cells:")
            for cell in job["cells"]:
                lines.append(
                    f"    {cell['name'][:48]:48s} {cell['seconds']:8.0f}s  {_iso(cell['start'])}"
                )
        if job["idle_windows"]:
            lines.append(f"  idle windows ≥ {report['min_idle_sec']:.0f}s:")
            for window in job["idle_windows"]:
                lines.append(
                    f"    {window['seconds']:6.0f}s  {_iso(window['start'])}"
                    f"  util {window['mean_util']:.1f}%  ← {window['attribution']}"
                )
        if job["phases"]:
            lines.append("  phases:")
            lines.append(f"    {'phase':60s} {'spans':>5s} {'sec':>8s} {'util':>6s} {'idle':>6s}")
            for row in job["phases"]:
                mean = f"{row['mean_util']:.1f}%" if row["mean_util"] is not None else "-"
                idle = f"{row['idle_pct']:.0f}%" if row["idle_pct"] is not None else "-"
                lines.append(
                    f"    {row['name'][:60]:60s} {row['spans']:5d} {row['seconds']:8.1f}"
                    f" {mean:>6s} {idle:>6s}"
                )
    if report["profile_files"]:
        lines.append("profiles: " + ", ".join(report["profile_files"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, type=Path, help="cell/batch/job dir to scan")
    parser.add_argument("--threshold", type=float, default=20.0, help="idle = util below this %%")
    parser.add_argument("--min-idle", type=float, default=5.0, help="report windows ≥ N seconds")
    parser.add_argument("--top", type=int, default=10, help="max idle windows per job")
    parser.add_argument(
        "--plan",
        type=Path,
        help="batch plan TSV: adds its run dirs (second column) to the span search",
    )
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.error(f"--run-dir is not a directory: {args.run_dir}")
    extra = parse_plan(args.plan) if args.plan else []
    # a shared supervisor boots its serves for the whole plan and writes its
    # profile.jsonl one level above the first cell's run dir
    roots = [p for p in extra if p.is_dir()] + sorted({p.parent for p in extra if p.is_dir()})
    report = analyze(
        args.run_dir,
        threshold=args.threshold,
        min_idle=args.min_idle,
        top=args.top,
        extra_roots=roots,
    )
    print(render(report))
    return 0 if report["gpu_files"] else 1


if __name__ == "__main__":
    sys.exit(main())
