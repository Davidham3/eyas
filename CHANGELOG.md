# Changelog

All notable changes to Eyas are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the version follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0a1] - 2026-12-09

First pre-release of the `0.2.0` line, published for external trial ahead of the final
`0.2.0`; it ships the full 0.2.0a1 release board (six model columns × six datasets ×
three seeds × eight methods) with its channel-disclosure footnotes on the docs results
page. The loop contract and the existing strategies' budget accounting are unchanged;
what changed is the transport underneath them (one serving path), the routing surface above
them (one client per role), and the demos a task declares (one declared source per task).

### Added

- **GEPA strategy** (`strategy.name: gepa`): reflective prompt evolution with Pareto
  candidate selection, ported natively as an engine step machine from the paper
  (arXiv:2507.19457) and its reference implementation (gepa-ai/gepa): frequency-weighted
  parent sampling over the per-sample Pareto front, epoch-shuffled reflection minibatches
  with least-frequent padding, the reference instruction-proposal template and fenced-reply
  parsing, `strict_improvement` acceptance (with `improvement_or_equal` as a config
  escape hatch), and a closing full-split pass over every accepted candidate. Per-sample
  scores and feedback come from the durable record store, so subset rounds stay
  budget-accounted and checkpoint/resume works unchanged. Shipped as a `methods.yaml`
  method (tutorial cells, the benchmark spec's `method` axis, golden-pinned) and registered
  as a built-in strategy; its board results land with the next re-baseline.
- **Managed local serving**: `backend.name: vllm` now launches a supervised `vllm serve`
  process on your own GPU and talks HTTP to it, through the same client path as any
  OpenAI-compatible endpoint. The supervisor enforces a zero-GPU contract in tests, checks
  the budget for every distinct managed spec (routing targets included) before any launch,
  and one runtime owns the serve for the whole sweep/plan; the serve identity is echoed in
  `result.json` / `status.json`.
- **Backend routing**: a config can declare named extra backends (`backends:`) and map
  optimizer tiers to them (`routing:`), so e.g. prompt rewriting and scoring can run on
  different deployments from one config. Evaluation traffic always rides the model under
  test; routing moves optimizer/judge calls only. Assembly validates the whole surface up
  front (unknown tiers, unknown backend names, the reserved `exec` role name, and
  aux-role sampling are all refused before the first request). Routing provenance is
  recorded per generation (`role:tier` ledger keys, trace role tags, a routing echo in
  `result.json` / `status.json`).
- **Declared task demos**: every task declares `task.params.demos` (`DemoSpec`); assembly
  validates the declaration, draws demos at assembly time with an id-level leak invariant
  against the evaluation split, folds the demos into prompt/cache identity via the store
  namespace, and defines a render contract (with an explicit refusal boundary) for
  multiple-choice tasks.
- **Benchmark board on the 0.2.0 engine**: `docs/08-bench-benchmark.md` §4 carries the
  re-measured 2B/9B board (6 datasets × 8 methods × 3 seeds) plus seeds 45–47 for the
  ranking check; `docs/baselines-fidelity.md` §6 carries the engine-migration audit
  (strategy code byte-identical, prompt identity, known serving-side differences, noise
  floor). The in-process-engine Qwen-family tables are no longer in the docs; they
  remain in the repository at tag `v0.1.0`.
- `scripts/aggregate_bench_results.py`: `--tags` restricts `bench-effect` / `headline` to a
  column subset (e.g. `--sweep <family> --tags q2b,q9b`); omitting it keeps the previous
  default columns.
- **Device-adaptive serving (`auto_size`, default on)**: the managed backend probes the
  device (NVML, torch fallback) and reads the checkpoint footprint to derive
  `max_model_len`, `max_num_seqs`, `max_num_batched_tokens`, the KV dtype (fp8 auto on
  compute capability ≥ 8.9 when the fp16 pool is tight) and a cell-parallel width.
  Declarations still win; an unsatisfiable one fails fast with the number that fits.
  Every run records the derivation (probed device, footprint, resolved profile, per-value
  `declared` / `derived` / `calibrated` sources) as `backend.resolved` in
  `run_config.json`. `auto_size: false` restores the manual contract.
- **`eyas doctor`**: preflight sizing without a serve — `--json` for scripts, `--tune` to
  hand a profile to `vllm bench sweep serve`.
- **Startup ladder and calibration**: a CUDA-graph capture failure relaunches once with
  `--enforce-eager` (recorded as degraded); startup OOM/KV shortages become the
  actionable number instead of a raw vLLM traceback; `VLLM_ENABLE_STARTUP_PLAN=1` is
  injected for reuse across restarts. A 50-request burst after warm-up measures real
  throughput and fills `max_inflight` when the config left it unset
  (`backend.params.calibrate: false` disables it).
- **Cell-level parallelism**: `run_plan(..., parallel=N)` runs N cells concurrently
  against one shared serve (failures stay contained per cell), exposed as
  `eyas sweep --plan ... --parallel N`. The default is 1; the width A/B showed no
  wall gain past the serve launch and scores that move with batching, so nothing
  derives a larger width.
- **Profile interpretation boundary and docs**: `scripts/analyze_gpu_profile.py` now
  detects overlapping cell windows from `cell_start` / `cell_end` and reports the mode
  and peak concurrency; at width > 1 the per-phase util table is withheld (overlapping
  cells mix each other's traffic) and idle attribution turns job-level, while job util,
  idle fraction and per-cell wall stay valid. Documented in
  `docs/tutorials/profiling.md`.
- **Batched record-store writes**: evaluation durable rows are written once at
  `eval_finalize` through a single `put_many` transaction instead of per-row commits.

### Changed

- **Breaking — `backend.name: vllm` semantics**: the in-process vLLM engine is gone.
  `vllm` is now managed-serve sugar over the HTTP client; install `eyas[vllm]` and run on
  a host that can launch `vllm serve`. Any config that relied on in-process tensor
  plumbing must switch to `openai` (pointed at an already-running server) or accept the
  managed serve lifecycle.
- **Breaking — record-store schema 4**: run directories now store per-record role
  provenance. Stores written by 0.1.x (schema 3) are refused with a clear error instead of
  being read with silently missing columns; resume requires a 0.2.0 store.
- **Breaking — `task.params.demos` is required**: a task without a demos declaration fails
  at assembly rather than defaulting. Built-in tasks and packaged cell configs ship their
  declarations; a custom task must state its shot count (including explicit zero-shot).
- Base cell spec pins `thinking: false`, so cell runs and published baselines share one
  sampling setting.
- Docs: transport/backends tutorials describe the managed-serve path; the strategy
  contract docs note that tier routing enters through the single `Strategy.generate`
  seam.

### Fixed

- Managed-serve log file names are hashed, so distinct concurrent serves can no longer
  collide on one log path.
- The managed serve translates the sizer's `kv_cache_dtype` names to vLLM's
  (`fp16` → `float16`, `bf16` → `bfloat16`); vLLM's argparse rejected the short
  spellings and the serve died at startup with exit 2.
- The sizer no longer pins `kv_cache_dtype=fp16` when fp8 KV is unavailable; it
  resolves to `auto` so vLLM keeps the checkpoint's dtype. vLLM's flash-attn
  path requires query and KV to share a dtype, so the pinned fp16 killed every
  bf16 checkpoint at engine startup.

### Upgrade notes

- Reproducing a table measured on the in-process engine requires the 0.1.0 release
  (`uv pip install "eyas==0.1.0"`); those tables now live only in the repository at tag
  `v0.1.0`. The 0.2.0 engine reproduces the ranking top groups but not every within-group
  order — see `docs/08-bench-benchmark.md` §4.3 and the migration audit in
  `docs/baselines-fidelity.md` §6.
- The 4B / 27B / InternVL columns of the published scoreboard were not re-measured on
  0.2.0; they are listed as pending in `docs/08-bench-benchmark.md` §5, and their
  earlier numbers remain at tag `v0.1.0`.

## [0.1.0] - 2026-11-23

First stable release. Package code is unchanged from `0.1.0rc2`; this release adds the
versioned documentation site (`stable` and `latest` aliases, a version selector, and one
snapshot per final release tag), the documented WSL2 and small-GPU guidance for the vLLM
backend, and the pinned local docs toolchain. See the release-candidate sections below
for the full feature record.

## [0.1.0rc2] - 2026-11-20

### Added

- **Packaged config spec**: the five spec YAMLs now ship inside the `eyas`
  package (`eyas/spec`), so `pip install "eyas[api]"` alone makes
  `eyas run --cell <dataset>/<method>` work from any directory — no repo
  checkout, no `--spec-dir`.
- **Spec provenance**: generated cell YAMLs carry `spec=<sha12>` (a digest of
  the shipped spec files) in the GENERATED header — a generated file can now
  prove which shipped spec produced it; `run --cell` records the same value in
  `run_config.json`.
- **`eyas run --cell --dry-run`**: assemble a cell from the packaged spec and
  exit — offline preview, and the release smoke check that proves the wheel
  reads its own shipped spec.

### Changed

- `--spec-dir` (run/sweep/gen-configs) now defaults to the spec shipped inside
  the installed package instead of a checkout-relative `configs/spec`; explicit
  directories behave exactly as before. The spec files themselves moved from
  `configs/spec/` to `src/eyas/spec/` (package data) — a checkout that pinned the
  old default explicitly (`--spec-dir configs/spec`) must repoint to the new path.

## [0.1.0rc1] - 2026-11-19

Initial public release.

### Added

- **Contract-driven runtime** (`eyas.engine`): every optimization method is one
  `Strategy` (one-step decision: evaluate / propose / finish) executed by a managed
  `OptimizerLoop` (budget, batched evaluation, cost accounting, checkpoint, resume);
  capability validation rejects illegal assemblies at startup. Authoritative
  contract: `docs/10-architecture.md`.
- **Eight strategies out of the box**: `raw`, `cot`, `hill_climb`, `evoprompt`
  (genetic algorithm + differential evolution), `opro`, `ape`, `protegi`, `spo` — each contract-tested end-to-end on a
  scripted mock backend with zero GPU.
- **Backend-agnostic inference**: in-process vLLM engine or any
  OpenAI-compatible endpoint, identical behavior across both shapes; response
  normalization, multiprocess media prefetch (images and clips), radix-friendly request ordering,
  sliding concurrency windows, and a request planner chokepoint.
- **Shared evaluation infrastructure**: run-directory SQLite evaluation record store
  (cache-first; the run directory *is* the checkpoint), pluggable judges (exact /
  chained / LLM / pairwise), absolute and compare eval models, flat / even-split /
  bandit budget allocators, tiered sampling profiles.
- **Tasks**: multiple-choice (MCQ) / visual question answering (VQA) / key-information
  extraction (KIE) / numeric math QA / video MCQ task families, a mixed-modality MCQ
  task (one split, seven per-sample combinations of passage / image / clip, all rendered
  through the same typed request form) plus zero-external-data demo tasks for the
  30-second pipeline run.
- **Observability & safety**: per-run JSONL trace, live `status.json`, framework
  logging with background writer (a stalled sink never freezes the run loop), and an
  activity watchdog that self-terminates on hangs.
- **Operational CLI**: `eyas list / run / sweep / report / status`, checkpoint
  resume (`--resume`), matrix batch experiments (`sweep --matrix`: one spec —
  shared base template + override-dict axes + combos — expands to the full
  factorial cell set, `--filter` selects cells), plugin registration for
  out-of-tree components.
- **Published benchmark**: 6 open datasets × 7 open models × 8 strategies × 3 seeds
  (1008 runs) with per-cell cost profiles (`docs/08-bench-benchmark.md`,
  machine-regenerated from the run directories); quickstart protocol tier in
  `docs/07-quickstart-benchmark.md`.
- Tutorials (`docs/tutorials/`), runnable starter packages (`examples/`), and CI
  running the full gate (ruff / mypy / pytest) on master pushes and every PR.

### Changed

- **Python support widened to 3.12–3.14** (`requires-python = ">=3.12,<3.15"`),
  with 3.13 and 3.14 classifiers added. Core is covered on 3.12–3.14; the vLLM
  extra remains verified on 3.12.
- **pip-first install story**: `uv pip install "eyas[api]"` (or `[vllm]` /
  `[prepare]`) is the documented path, and the reader tutorials use inline YAML
  so an installed wheel needs no repository files; the benchmark tutorial
  remains a repository-checkout path. `git clone` + `uv sync` remains the
  developer path, documented in `CONTRIBUTING.md`.
- **Tag-driven release pipeline**: pushing a `v*` tag builds the distribution
  once, rehearses it on TestPyPI, runs a 3-OS × Python 3.12/3.13/3.14
  install-and-CLI smoke matrix, then waits for a required reviewer before
  publishing to PyPI and drafting the GitHub Release. No PyPI API tokens:
  publishing uses OIDC trusted publishing.
