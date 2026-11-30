<p align="center">
  <img src="https://davidham3.github.io/eyas/_static/eyas.svg" alt="Eyas logo" width="120">
</p>

# Eyas — Automatic Prompt Optimization for Multimodal Models

**Train sharp-eyed prompts for multimodal models.**

Eyas is a performance-first framework for **automatic prompt optimization (APO) on multimodal
models**: bring a task, a seed prompt and a round budget (`run.max_steps`), and Eyas runs a real
optimization loop (hill climbing, evolutionary search, gradient-style rewriting) and hands you
back a better prompt, with the cost accounting to prove what it spent.

## The story, in one table

TextVQA (scene-text QA, rule-scored, no LLM judge), Qwen3.5-9B, held-out test split (n = 100),
mean ± σ over the fixed seeds 42/43/44:

| raw (seed prompt) | opro (optimized prompt) | Δ (pp) |
| --- | --- | --- |
| 0.736 ± 0.004 | **0.788 ± 0.029** | +5.2 |

No weights touched: the search replaced one sentence of the prompt, and the held-out gain above
is what it bought, measured with the story config you are about to run, against a self-hosted
OpenAI-compatible endpoint. At n = 100 a single reading carries a ±4 to 5 pp noise band, so the
table quotes three-seed means; every seed lifted, and the σ shows the loop's real run-to-run
spread. The published in-process-vLLM wave of the same configs tells the same story with an
unusually tight three-seed cluster (+8.7 pp,
[docs/07 §E2, the three-seed effect table](docs/07-quickstart-benchmark.md)); the commands and every artifact are walked end
to end in [Getting started](docs/tutorials/getting-started.md).

The full published scoreboard, 7 models × 6 datasets × 8 methods × 3 seeds (1008 completed runs,
judge-channel and token accounting on every cell), is the
[bench benchmark](docs/08-bench-benchmark.md).

**0.2.0 re-baseline (current engine)**: the 2B and 9B headline columns were re-measured end to
end on the 0.2.0 serving path — 2 tags × 6 datasets × 8 methods × 3 seeds, 288 completed runs,
plus seeds 45–47 for the ranking-robustness check — and published as
[docs/08 §5](docs/08-bench-benchmark.md). Headline (raw → best optimized, test splits):

| dataset | Qwen3.5-2B | Qwen3.5-9B |
| --- | --- | --- |
| pets | 81.2 → **83.2** (evoprompt) | 86.4 → **87.0** (evoprompt) |
| cub | 36.3 → **39.9** (evoprompt) | 50.4 → **52.6** (ape) |
| sroie | 81.2 → **83.3** (opro) | 81.4 → **89.1** (opro) |
| textvqa | 78.4 → **78.6** (protegi) | 77.2 → **85.9** (evoprompt) |
| nextqa | 66.0 → **71.1** (opro) | 85.1 → **85.1** (saturated) |
| gsm8k | 80.9 → **81.2** (ape) | 95.2 → **95.9** (cot) |

The 9B ranking shape reproduces the 0.1.0 order; the 2B top group saturates
(`ape`/`hill_climb`/`raw` within 0.2 pp) — docs/08 §5.3 states the caveat. The
remaining columns (4B, 27B, InternVL) are the 0.1.0 history shelf and are labeled
as such there.

## Supported methods: five published SOTA baselines, three framework baselines

Eyas reproduces five state-of-the-art prompt optimization methods from the literature — **APE**,
**OPRO**, **EvoPrompt**, **ProTeGi**, **SPO** — plus three framework baselines, all eight running
on one strategy contract at equal budgets. Δ is the published TextVQA test gain over the seed
prompt (mean ± σ over seeds 42/43/44, quickstart tier, machine-regenerated from the run dirs);
each row links its method card, and every paper method carries a conformance record against the
official repo pinned at commit level ([baseline fidelity](docs/baselines-fidelity.md)).

| Method | Published as | Algorithmic identity | Δ vs `raw` |
| --- | --- | --- | --- |
| [`opro`](docs/methods.md#opro) | **OPRO** — Yang et al., *Optimization by PROmpting*, ICLR 2024 ([arXiv:2309.03409](https://arxiv.org/abs/2309.03409)) | keeps an (instruction, score) trajectory in context; the model proposes its successor from the ranking | **+8.7 pp** |
| [`spo`](docs/methods.md#spo) | **SPO** — Xiang et al., *Self-Supervised Prompt Optimization*, Findings of EMNLP 2025 ([arXiv:2502.06855](https://arxiv.org/abs/2502.06855)) | reference-free answer voting: ABBA pairwise ballots, the selection channel never sees a gold label | +6.4 pp |
| [`evoprompt`](docs/methods.md#evoprompt) | **EvoPrompt** — Guo et al., ICLR 2024 ([arXiv:2309.08532](https://arxiv.org/abs/2309.08532)) | evolves a prompt population with LLM-run genetic / differential-evolution operators | +5.8 pp |
| [`ape`](docs/methods.md#ape) | **APE** — Zhou et al., *Large Language Models Are Human-Level Prompt Engineers*, ICLR 2023 ([arXiv:2211.01910](https://arxiv.org/abs/2211.01910)) | one-shot forward induction: induce instructions from demo pools, score the whole pool, keep the best | +5.6 pp |
| [`protegi`](docs/methods.md#protegi) | **ProTeGi** — Pryzant et al., EMNLP 2023 ([arXiv:2305.03495](https://arxiv.org/abs/2305.03495)) | textual gradients on sampled errors + beam search + UCB bandit candidate selection | +1.3 pp |
| [`hill_climb`](docs/methods.md#hill_climb) | framework baseline (classic iterative refinement) | greedy local search over a fixed edit menu | +0.2 pp |
| [`cot`](docs/methods.md#cot) | framework baseline (chain-of-thought rendering) | identity lives in the rendered prompt, not the loop | −42.8 pp on this judgeless QA task — the published anti-pattern row |
| [`raw`](docs/methods.md#raw) | framework baseline (evaluation floor) | evaluates the seed prompt once; every Δ above is measured against it | 0 |

Picking between them is a documented decision, not folklore: [which method should I
pick?](docs/methods.md#which-one-should-i-pick) maps task shape and budget to a starting method.

## Run the story

Requires Python: core 3.12–3.14; vLLM extra verified on 3.12. Install with
[uv](https://docs.astral.sh/uv/):

```bash
uv venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install "eyas[api,prepare]"     # the story path: HTTP client + dataset prep
```

Extras compose; pick one inference shape and add `prepare` once to build datasets — the
primary block above is exactly that (`eyas[api,prepare]`):

| Install | What you get | Notes |
| --- | --- | --- |
| `uv pip install "eyas[vllm]"` | Managed local `vllm serve` + HTTP client | Recommended default for own-GPU runs; brings its own torch/transformers into the serve environment |
| `uv pip install "eyas[api]"` | OpenAI-compatible HTTP client | Lightest option; rendering happens server-side |
| `uv pip install "eyas[prepare]"` | `eyas prepare` dataset download/convert | Needed once per dataset; heavy reader stack (datasets, pyarrow) |

> **Upgrading from 0.1.x?** 0.2.0 carries breaking changes — `backend.name: vllm` now means
> a managed `vllm serve` (the in-process engine is gone), run directories use a new record
> schema and 0.1.x stores are refused, and `task.params.demos` is required. See
> [CHANGELOG](CHANGELOG.md).

Smoke-test the install before touching data: this built-in `demo_shapes` task generates its own
PNGs (no dataset, no GPU), so the whole loop runs wherever you have an endpoint. The config
points at a local server; `export EYAS_API_KEY` with your key and point `base_url` at any
OpenAI-compatible endpoint to run it for real:

```bash
export EYAS_API_KEY="${EYAS_API_KEY:-local-placeholder}"   # any non-empty value for a local server
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
cat > "$tmp" <<'YAML'
run:
  name: demo_shapes
  seed: 42

task:
  name: demo_shapes   # built-in zero-data task: generates solid-color square PNGs
  params:
    demos:
      n_shots: 0

protocol:
  name: identity

backend:
  name: openai
  params:
    base_url: http://localhost:8000/v1   # point this at any OpenAI-compatible endpoint
    model: qwen3.5-9b
    api_key_env: EYAS_API_KEY
    max_inflight: 16
  sampling:
    thinking: false

eval_model:
  name: absolute

budget:
  name: flat
  params: {}  # FlatBudget is parameterless: every candidate, full split

strategy:
  name: raw   # evaluate the seed prompt once: the fastest end-to-end check
YAML
uv run eyas run --config "$tmp" --output-dir outputs/eyas_smoke
```

Build the exact splits the story config points at:

```bash
uv run eyas prepare --dataset textvqa
```

Write `quickstart_textvqa_opro.yaml` — the experiment is the YAML, and the whole connection to
your model is two lines:

```yaml
run:
  name: quickstart_textvqa_opro
  seed: 42
  final_eval:
    split: test

task:
  name: vqa
  params:
    data_dir: datasets/quickstart/textvqa/data
    images_dir: datasets/quickstart/textvqa/images
    demos:
      n_shots: 0

backend:
  name: openai
  params:
    base_url: http://localhost:8000/v1   # any OpenAI-compatible endpoint
    model: qwen3.5-9b                    # the story model: your served model name
    api_key_env: EYAS_API_KEY            # the environment variable holding your key
    max_inflight: 16
  sampling:
    thinking: false

protocol:
  name: identity

eval_model:
  name: absolute

budget:
  name: flat
  params: {}  # FlatBudget is parameterless: every candidate, full split

strategy:
  name: opro
  params:
    rounds: 4
```

Then run it:

```bash
uv run eyas run --config quickstart_textvqa_opro.yaml
```

Each run writes a self-contained run directory under `outputs/<run.name>/<timestamp>` by default,
holding
`result.json` (best prompt, history, cost), `checkpoint.json`, and `status.json` (live phase /
round / cost). One config, two serving shapes: keep `backend.name: openai` and point
`base_url` / `api_key_env` at any OpenAI-compatible endpoint (`uv pip install "eyas[api]"`), or
switch it to `vllm` for a supervised local `vllm serve` on your own GPU
(`uv pip install "eyas[vllm]"`, the recommended default for own-GPU runs) — in that shape the
config names the local checkpoint (`model_path`) and an explicit memory fraction
(`gpu_memory_utilization`, required, no default; declared fractions sharing one device must sum
to ≤ 0.95, checked at assembly before any serve launches). No endpoint yet?
The [guided tour](docs/tutorials/guided-tour.md) executes the complete loop on a built-in
synthetic task: zero downloads, zero keys, zero GPU.

### The published cells — zero-file runs

The benchmark's dataset × method board ships inside the installed package as the config
spec: `eyas run --cell <dataset>/<method>` assembles one published cell live and runs
it — no YAML to write, no repo checkout. Preview any address offline first (assembles
from the packaged spec, prints its digest, runs nothing):

```bash
uv run eyas run --cell pets/raw --dry-run
```

A real run resolves the cell's data paths relative to the current directory, so run it
from where the datasets were built — after `uv run eyas prepare --dataset both`
(pets + sroie), `uv run eyas run --cell pets/raw` just works. (Drop the `uv run` prefix
throughout if `eyas` is already on your PATH — an activated venv, or a plain install.)
The address inventory is
the published board ([quickstart benchmark](docs/07-quickstart-benchmark.md),
[bench benchmark](docs/08-bench-benchmark.md)); `eyas gen-configs` exports a cell's
exact effective YAML when you want to edit it.

Working on Eyas itself — a repo checkout with `uv sync` and the `configs/`,
`examples/` and `scripts/` trees — starts with
`git clone https://github.com/Davidham3/eyas.git` and is covered in
[CONTRIBUTING](CONTRIBUTING.md).

## What every method shares

- Eight methods on one strategy contract. `raw`, `cot`, `hill_climb`, `evoprompt`, `opro`,
  `ape`, `protegi`, `spo`: a method's algorithm identity lives only in its strategy's `step`
  decisions; the managed loop owns every invariant (budgets, evaluation, accounting, resume).
  That is what makes eight methods comparable on equal budgets, and writing your ninth a
  ~100-line exercise.
- Every run bills the judge channel separately (`judge_requests`) and totals tokens; the
  published scoreboard reads accuracy against price.
- A run directory is a self-contained checkpoint: per-sample evaluation records (SQLite in
  WAL (write-ahead logging) mode), content-addressed prompt identity, resumable and movable.

Modality is a sample-level choice, not a framework fork: the same loop covers text, image, video
or any mix of the three, with shipped benchmark recipes for `gsm8k`, `cub`, `pets`, `textvqa`,
`sroie`, `nextqa` and a mixed `mixed_mcq`.

## Documentation

The docs site lives in [`docs/`](docs/index.md) (build:
`uv sync --group docs && uv pip install "sphinx-multiversion-scylla==0.3.9" && uv run sphinx-build -b html docs docs/_build/html`). Tutorials:
[getting started](docs/tutorials/getting-started.md), [guided tour](docs/tutorials/guided-tour.md),
[your first optimization](docs/tutorials/first-optimization.md),
[understanding results](docs/tutorials/understanding-results.md),
[custom tasks](docs/tutorials/custom-task.md),
[custom optimization methods](docs/tutorials/custom-method.md),
[inference backends](docs/tutorials/backends.md),
[reproducing the benchmark](docs/tutorials/benchmark.md). Runnable starter packages live in
[`examples/`](examples/). The [contract-driven design](docs/10-architecture.md) is the
authoritative architecture reference; the benchmark protocols are
[docs/07](docs/07-quickstart-benchmark.md) and [docs/08](docs/08-bench-benchmark.md), and the
per-method conformance contract is [baseline fidelity](docs/baselines-fidelity.md).

## Data, models and provenance

Eyas ships code, not data or weights: benchmark datasets are downloaded at prepare time from
their upstream hosts, `datasets/` is gitignored and nothing is redistributed. The Apache-2.0
license covers the code only, while each dataset and model checkpoint keeps its own license and
terms, and several benchmark sets are research-use (sources and the model-checkpoint rule:
[Data and models](docs/datasets.md)).

> **Provenance note**: every published number is script-generated from the runs' `result.json`
> files by `scripts/aggregate_bench_results.py`, so the published tables are measurements of runs
> you can reproduce. The GPU run directories themselves are not distributed; regenerate them with
> the [benchmark tutorial](docs/tutorials/benchmark.md) and docs/08 §2-3.

## Contributing

Two decorator-based registries cover the extension surface: **Task / Backend / Judge / Protocol**
(what gets asked, where requests go, how responses become scores) and **Strategy / EvalModel /
Budget / PairwiseJudge** (the method itself, its scoring semantics, its budget policy, pluggable
pairwise judging); duplicate names fail fast. Start with
[Custom optimization methods](docs/tutorials/custom-method.md); `hill_climb` in
`src/eyas/engine/strategies/` is the reference implementation, and every shipped strategy runs
end-to-end on the framework's scripted in-repo test backend in CI (the fast suite is `uv run pytest`, zero GPU).

## License

Apache-2.0, see [LICENSE](LICENSE); it covers the code only (see
[Data, models and provenance](#data-models-and-provenance)).
