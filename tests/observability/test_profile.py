"""Phase profiler contract: env gate, JSONL span shape, epoch clock, and the
GPU/profile join in scripts/analyze_gpu_profile.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from eyas.backends.base import ChatRequest, ChatResponse, system_message, user_message
from eyas.core.objective import Objective
from eyas.engine.runtime import run_experiment
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.runtime.profile import Profiler, profiled, profiler_for
from eyas.tasks.base import Prediction, Sample, Task, Variant

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "analyze_gpu_profile.py"


def _load_analyzer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_gpu_profile", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclass field resolution needs the module registered before exec
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_profiler_for_is_env_gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EYAS_PROFILE", raising=False)
    assert profiler_for(tmp_path) is None
    monkeypatch.setenv("EYAS_PROFILE", "0")
    assert profiler_for(tmp_path) is None
    monkeypatch.setenv("EYAS_PROFILE", "1")
    profiler = profiler_for(tmp_path)
    assert profiler is not None
    assert profiler.path == tmp_path / "profile.jsonl"
    profiler.close()


def test_span_writes_epoch_and_late_fields(tmp_path: Path) -> None:
    profiler = Profiler(tmp_path / "profile.jsonl")
    with profiler.span("eval_generate", split="train") as record:
        record["requests"] = 7
    profiler.close()

    lines = (tmp_path / "profile.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["event"] == "eval_generate"
    assert entry["requests"] == 7
    assert entry["split"] == "train"
    assert entry["status"] == "ok"
    assert entry["start"] <= entry["end"]
    assert entry["ts"] >= entry["start"]
    assert entry["duration_s"] >= 0


def test_span_records_errors_and_reraises(tmp_path: Path) -> None:
    profiler = Profiler(tmp_path / "profile.jsonl")
    with pytest.raises(RuntimeError, match="boom"):
        with profiler.span("optimizer_step", round=3):
            raise RuntimeError("boom")
    profiler.close()
    entry = json.loads((tmp_path / "profile.jsonl").read_text(encoding="utf-8"))
    assert entry["status"] == "error"
    assert "boom" in entry["error"]


def test_profiled_is_noop_when_disabled() -> None:
    with profiled(None, "anything"):
        pass


def test_analyzer_parses_modern_and_legacy_samples(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    modern = tmp_path / "a" / "gpu_util.csv"
    modern.parent.mkdir(parents=True)
    modern.write_text(
        "epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c\n"
        "1000,1970-01-01T00:16:40Z,90,1000,80000,300,1500,60\n"
        "1001,1970-01-01T00:16:41Z,[N/A],1000,80000,300,1500,60\n"
        "1002,1970-01-01T00:16:42Z,10,1000,80000,100,300,45\n",
        encoding="utf-8",
    )
    legacy = tmp_path / "b" / "gpu_util.csv"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        "2026/12/01 00:00:00.000, 95 %, 23456 MiB\n2026/12/01 00:00:01.000, 5 %, 23456 MiB\n",
        encoding="utf-8",
    )
    samples = analyzer.parse_gpu_csv(modern)
    assert [s.util for s in samples] == [90.0, 10.0]
    legacy_samples = analyzer.parse_gpu_csv(legacy)
    assert [s.util for s in legacy_samples] == [95.0, 5.0]
    # nvidia-smi stamps are read as UTC: 2026-12-01T00:00:00Z
    assert legacy_samples[0].epoch == 1796083200.0


def test_analyzer_attributes_idle_window_to_span(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    job = tmp_path / "job"
    job.mkdir()
    (job / "gpu_util.csv").write_text(
        "epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c\n"
        + "".join(f"{1000 + i},x,5,0,0,0,0,0\n" for i in range(30))
        + "".join(f"{1100 + i},x,90,0,0,0,0,0\n" for i in range(10)),
        encoding="utf-8",
    )
    cell = job / "00-run"
    cell.mkdir()
    (cell / "profile.jsonl").write_text(
        json.dumps(
            {
                "ts": 1000.0,
                "mono": 1.0,
                "event": "eval_judge",
                "split": "train",
                "start": 1000.0,
                "end": 1029.0,
                "duration_s": 29.0,
                "status": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = analyzer.analyze(job, threshold=20.0, min_idle=10.0, top=5)
    entry = report["jobs"][0]
    assert entry["busy_source"] == "profile"
    assert entry["idle_pct"] > 50
    assert entry["idle_windows"][0]["seconds"] == pytest.approx(30.0)
    assert "eval_judge" in entry["idle_windows"][0]["attribution"]
    assert entry["phases"][0]["name"].startswith("eval_judge")
    assert entry["phases"][0]["mean_util"] == 5.0


def test_analyzer_falls_back_to_trace_batches(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    job = tmp_path / "job"
    job.mkdir()
    (job / "gpu_util.csv").write_text(
        "epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c\n"
        "1000,x,10,0,0,0,0,0\n1001,x,90,0,0,0,0,0\n",
        encoding="utf-8",
    )
    (job / "trace.jsonl").write_text(
        json.dumps({"kind": "llm_batch", "ts": 1000.5, "latency_ms": 400, "n_requests": 3}) + "\n",
        encoding="utf-8",
    )
    report = analyzer.analyze(job, threshold=20.0, min_idle=0.0, top=5)
    assert report["jobs"][0]["busy_source"] == "trace"
    assert "llm_batch" in report["jobs"][0]["idle_windows"][0]["attribution"]


# ---------------------------------------------------------------------------
# runtime integration: a mock run writes the phase spans (zero GPU)
# ---------------------------------------------------------------------------


@register_task("toy_profile")
class ToyProfile(Task):
    name = "toy_profile"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify the animal."

    def load_split(self, split: str):
        return [
            Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"}),
            Sample(id="q2", inputs={"question": "q2"}, references={"label": "dog"}),
        ]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response: ChatResponse, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


def test_run_experiment_writes_phase_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EYAS_PROFILE", "1")
    cfg = {
        "run": {"name": "toy_profile_run", "seed": 0, "max_steps": 8},
        "task": {"name": "toy_profile", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {"name": "mock", "params": {"responses": ["cat", "dog"], "cycle": True}},
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {
            "name": "hill_climb",
            "params": {"rounds": 2, "keep_size": 2, "per_parent": 2},
        },
    }
    _reset()
    try:
        run_experiment(cfg, output_dir=tmp_path)
    finally:
        _reset()

    profile = next(tmp_path.rglob("profile.jsonl"))
    entries = [json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines()]
    events = [entry["event"] for entry in entries]
    assert events[0] == "cell_start"
    assert events[-1] == "cell_end"
    for expected in ("optimizer_step", "eval_round", "eval_collect", "eval_generate", "eval_judge"):
        assert expected in events, expected
    # every row is epoch-stamped so the GPU sampler join works
    assert all("ts" in entry for entry in entries)
    generate = [entry for entry in entries if entry["event"] == "eval_generate"]
    assert generate[0]["split"] == "train"
    assert generate[0]["requests"] >= 1
    assert entries[-1]["status"] == "ok"


def test_analyzer_parallel_cells_withhold_phase_table(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    job = tmp_path / "job"
    job.mkdir()
    (job / "gpu_util.csv").write_text(
        "epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c\n"
        + "".join(f"{1000 + i},x,90,0,0,0,0,0\n" for i in range(60)),
        encoding="utf-8",
    )

    def write_cell(dirname: str, name: str, start: float, end: float) -> None:
        cell = job / dirname
        cell.mkdir()
        rows = [
            {"ts": start, "mono": 0.0, "event": "cell_start", "name": name},
            {
                "ts": start + 1,
                "mono": 1.0,
                "event": "eval_generate",
                "start": start + 1,
                "end": start + 20,
                "duration_s": 19.0,
                "status": "ok",
            },
            {"ts": end, "mono": 2.0, "event": "cell_end", "status": "ok"},
        ]
        (cell / "profile.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    # A runs 1000-1040, B starts at 1010: genuine overlap
    write_cell("00-a", "cell_a", 1000.0, 1040.0)
    write_cell("01-b", "cell_b", 1010.0, 1035.0)
    report = analyzer.analyze(job, threshold=20.0, min_idle=0.0, top=5)
    entry = report["jobs"][0]
    assert entry["mode"] == "parallel"
    assert entry["max_concurrency"] == 2
    assert [c["name"] for c in entry["cells"]] == ["cell_a", "cell_b"]
    assert entry["cells"][0]["seconds"] == pytest.approx(40.0)
    assert entry["phases"] == []
    # job-level numbers stay valid at width>1
    assert entry["mean_util"] == pytest.approx(90.0)
    assert entry["idle_windows"] == []


def test_analyzer_sequential_cells_keep_phase_table(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    job = tmp_path / "job"
    job.mkdir()
    (job / "gpu_util.csv").write_text(
        "epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c\n"
        + "".join(f"{1000 + i},x,90,0,0,0,0,0\n" for i in range(60)),
        encoding="utf-8",
    )

    def write_cell(dirname: str, name: str, start: float, end: float) -> None:
        cell = job / dirname
        cell.mkdir()
        rows = [
            {"ts": start, "mono": 0.0, "event": "cell_start", "name": name},
            {
                "ts": start + 1,
                "mono": 1.0,
                "event": "eval_generate",
                "start": start + 1,
                "end": start + 20,
                "duration_s": 19.0,
                "status": "ok",
            },
            {"ts": end, "mono": 2.0, "event": "cell_end", "status": "ok"},
        ]
        (cell / "profile.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    write_cell("00-a", "cell_a", 1000.0, 1020.0)
    write_cell("01-b", "cell_b", 1020.0, 1040.0)  # touches, does not overlap
    report = analyzer.analyze(job, threshold=20.0, min_idle=0.0, top=5)
    entry = report["jobs"][0]
    assert entry["mode"] == "sequential"
    assert entry["max_concurrency"] == 1
    assert len(entry["cells"]) == 2
    assert entry["phases"][0]["name"].startswith("eval_generate")


def test_parallel_idle_attribution_names_active_cells(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    job = tmp_path / "job"
    job.mkdir()
    # GPU idle through the whole overlap: both cells are on CPU
    (job / "gpu_util.csv").write_text(
        "epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c\n"
        + "".join(f"{1000 + i},x,5,0,0,0,0,0\n" for i in range(60)),
        encoding="utf-8",
    )
    for dirname, name, start, end in (
        ("00-a", "cell_a", 1000, 1040),
        ("01-b", "cell_b", 1010, 1035),
    ):
        cell = job / dirname
        cell.mkdir()
        rows = [
            {"ts": float(start), "mono": 0.0, "event": "cell_start", "name": name},
            {"ts": float(end), "mono": 1.0, "event": "cell_end", "status": "ok"},
        ]
        (cell / "profile.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
    report = analyzer.analyze(job, threshold=20.0, min_idle=5.0, top=5)
    entry = report["jobs"][0]
    assert entry["mode"] == "parallel"
    top = entry["idle_windows"][0]
    assert "ambiguous" in top["attribution"]
    assert "cell_a" in top["attribution"] and "cell_b" in top["attribution"]


def test_analyzer_parse_plan_reads_run_dirs(tmp_path: Path) -> None:
    analyzer = _load_analyzer()
    plan = tmp_path / "batch.plan"
    plan.write_text(
        "# batch x\n"
        f"{tmp_path}/cfg_a.yaml\t{tmp_path}/cell_a\n"
        f"{tmp_path}/cfg_b.yaml\t{tmp_path}/cell_b\n",
        encoding="utf-8",
    )
    assert analyzer.parse_plan(plan) == [tmp_path / "cell_a", tmp_path / "cell_b"]
