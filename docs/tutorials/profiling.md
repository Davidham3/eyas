# Profiling a run

**What you'll learn:** how to record where a run's wall time and GPU time go, how to join the engine's phase timeline with whole-device samples, and what the numbers still mean when several cells run against one serve at once.

## Turn it on

Two independent recordings, both off by default:

- `EYAS_PROFILE=1` makes every run append phase spans to its own `profile.jsonl`. On its own it costs a few file writes per phase.
- A 1 Hz whole-device sampler writes `gpu_util.csv` next to the job (the DLC entries in the repository run one; any sampler that emits the CSV shape below works).

```bash
EYAS_PROFILE=1 uv run eyas sweep --plan outputs/plans/my_batch.plan
# in another shell, while the job runs:
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu \
  --format=csv,noheader,nounits | awk -v e=$(date +%s) -v i=$(date -u +%FT%TZ) \
  -F', ' '{print e","i","$1","$2","$3","$4","$5","$6}' >> gpu_util.csv
```

The sampler is optional but it is the only source of device utilization; the engine never samples the GPU itself.

## What gets recorded

**Phase timeline, per run.** `profile.jsonl` lives inside each run directory and holds one JSON line per span: `cell_start` / `cell_end`, `serve_launch` (in the supervisor's own file, one level above the first cell), `optimizer_step`, `eval_round`, `eval_collect`, `eval_generate`, `eval_judge`, `eval_finalize`, `final_eval`. Every row carries epoch `ts`, `mono`, `start` / `end` and `duration_s`, plus phase counters (requests, cache hit/miss, evaluations). Cells that share a serve still write separate files, so a cell's own timeline never mixes with another's.

**Device utilization, per job.** `gpu_util.csv` is whole-GPU, not per process. Modern rows are prefixed with epoch seconds:

```text
epoch,iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,sm_clock_mhz,temp_c
1796180432,2026-12-02T02:20:32Z,63,73202,81920,300,1500,60
```

The analyzer also accepts the legacy headerless `timestamp,util,mem` form. Keep one CSV per job: samples are attributed by time window, so two jobs writing into one CSV mix their traffic.

Everything joins on epoch seconds, which is also why splitting a job into sequential sweeps only needs the epoch boundaries, not clock alignment.

## Run the analyzer

```bash
uv run python scripts/analyze_gpu_profile.py --run-dir outputs/abf_q2b_job \
  --plan outputs/plans/pw1_b_q2b_s42.plan
```

`--run-dir` is the directory holding `gpu_util.csv`; `--plan` adds every run dir in the plan (second TSV column) plus their parent (where the shared supervisor's profile and `serve_launch` span live). The report has three parts:

1. **Job summary**: window, sample count, util mean / median, idle fraction, the busy map source (`profile`, `trace`, or `none`).
2. **Idle windows**: every low-util stretch at least `--min-idle` seconds long (default 5), with the phases that overlapped it.
3. **Phase table**: per span name, how many spans, total seconds, mean util inside those spans, and the share of idle samples. This is the table that answers "is generation slow, or is generation waiting?".

A run without `EYAS_PROFILE` falls back to `trace.jsonl` `llm_batch` windows as the busy map; the fallback reports no phase table.

## Reading the numbers

- **Idle fraction over the whole job** is the honest headline. Serve startup, scoring, checkpoint writes and request-stream gaps all land here.
- **Idle windows with attribution** name where the time went. A window attributed to `serve_launch` is a cold start; a window attributed to `eval_finalize` is CPU-side work between request bursts.
- **Phase util** separates "the serve is not saturated" from "the client is not feeding it": high `eval_generate` util with high idle elsewhere means the GPU is fine and the gaps are barriers; low `eval_generate` util means the serve itself has headroom.
- **Per-cell wall** comes from `cell_start` / `cell_end` and is valid at any concurrency. Sums over cells are not wall time once cells overlap.

## When cells run in parallel

`eyas sweep --plan ... --parallel N` with `N > 1` puts several cells against one shared serve. Sampling does not change: each run keeps its own `profile.jsonl`, the job keeps one `gpu_util.csv`. What changes is what can be attributed.

| Number | width 1 | width > 1 | Why |
| --- | --- | --- | --- |
| Per-cell wall, per-cell span durations | valid | valid | a cell's own events stay serial in its own file |
| Job-wide util mean, idle fraction | valid | valid | whole-device samples, independent of how many cells feed it |
| Idle windows | valid | valid | the remaining headroom is exactly what width is meant to fill |
| Idle window phase attribution | valid | **job-level only** | "GPU idle here" may belong to either cell's phase; the report names the cells active instead |
| Per-phase util table | valid | **withheld** | a sample inside cell A's generation span can be cell B's traffic |
| Sum of per-cell spans as elapsed time | valid | **invalid** | overlapping cells make the sum exceed wall time |

The analyzer detects overlap from the `cell_start` / `cell_end` markers rather than trusting a declared width, and prints the mode and peak concurrency in the report:

```text
  mode: parallel (max cell concurrency 2)
  width>1: per-phase util table withheld (overlapping cells mix); idle attribution is job-level
```

So a parallel sweep is measured with job wall, job util mean, idle fraction, remaining idle windows and per-cell wall. That set is enough to judge whether the extra width pays for itself; the phase split belongs to width-1 runs.

## Next steps

- [Understanding results](understanding-results.md): the rest of the run directory.
- [Inference backends](backends.md): the env-var reference (`EYAS_PROFILE`, watchdog and stall thresholds) and the managed-serve lifecycle.