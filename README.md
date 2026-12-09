<p align="center">
  <img src="https://davidham3.github.io/eyas/_static/eyas.svg" alt="Eyas logo" width="120">
</p>

# Eyas — Automatic Prompt Optimization for Multimodal Models

**Train sharp-eyed prompts for multimodal models.**

Eyas is a performance-first framework for **automatic prompt optimization (APO) on multimodal
models**: bring a task, a seed prompt and a round budget (`run.max_steps`), and Eyas runs a real
optimization loop (hill climbing, evolutionary search, gradient-style rewriting) and hands you
back a better prompt, with the cost accounting to prove what it spent.

## The result, in one table

TextVQA (scene-text QA, rule-scored, no LLM judge), Qwen3.5-9B, full bench test split (n = 250),
mean ± σ over the fixed seeds 42/43/44, measured on the 0.2.0a1 serving path:

| raw (seed prompt) | opro (optimized prompt) | Δ (pp) |
| --- | --- | --- |
| 0.775 ± 0.001 | **0.817 ± 0.016** | +4.2 |

No weights touched: the search rewrote the prompt, and the held-out gain above is what it bought.
The best cell on this column is evoprompt at 0.866 ± 0.001 (+9.1 pp). The full board (6 model
tags × 6 datasets × 8 methods × 3 seeds = 864 completed cells, judge-channel and token accounting
on every cell) is the [release-board results](docs/results.md); the protocol that produced it is
the [bench board](docs/08-bench-benchmark.md).

**Published columns**: all six model columns were measured end to end on the 0.2.0a1 serving path —
6 tags × 6 datasets × 8 methods × 3 seeds = 864 completed cells — and published on the
[release-board results page](docs/results.md). Headline (raw → best optimized, test splits):

| dataset | q2b | q4b | q9b | ivl2b | ivl4b | ivl8b |
| --- | --- | --- | --- | --- | --- | --- |
| pets | 81.4 → **85.8** (evoprompt) | 83.3 → **83.5** (evoprompt) | 86.3 → **87.6** (evoprompt) | 47.1 → **49.1** (opro) | 51.4 → **55.9** (evoprompt) | 53.8 → **58.2** (evoprompt) |
| cub | 37.2 → **40.7** (evoprompt) | 38.3 → **38.5** (opro) | 50.7 → **51.9** (evoprompt) | 22.3 → **31.1** (cot) | 27.1 → **33.8** (evoprompt) | 34.4 → **37.1** (cot) |
| sroie | 81.5 → **82.4** (evoprompt) | 88.5 → **88.4** (saturated) | 81.4 → **88.6** (opro) | 78.9 → **80.6** (opro) | 83.6 → **86.4** (evoprompt) | 80.3 → **82.6** (cot) |
| textvqa | 78.7 → **78.9** (ape) | 79.3 → **83.9** (evoprompt) | 77.5 → **86.6** (evoprompt) | 75.7 → **76.2** (evoprompt) | 69.3 → **76.0** (evoprompt) | 76.8 → **80.2** (evoprompt) |
| nextqa | 66.8 → **69.1** (protegi) | 64.4 → **82.4** (ape) | 84.7 → **85.1** (evoprompt) | 70.4 → **70.5** (hill_climb) | 74.7 → **78.0** (evoprompt) | 82.0 → **82.7** (opro) |
| gsm8k | 80.4 → **81.6** (hill_climb) | 93.1 → **93.6** (evoprompt) | 95.1 → **94.9** (saturated) | 83.7 → **84.9** (evoprompt) | 92.7 → **94.1** (protegi) | 94.8 → **96.3** (evoprompt) |

The re-baselined board respects the frozen 0.1.0 ordering on four of the six columns; two
same-channel ordering changes surfaced in the re-measurement — `ivl2b`: `raw > spo`, and `ivl4b`:
`protegi > hill_climb` — and are published as measured, with the acceptance methodology and the
scoring-channel caveats behind them in [docs/08 §4.3](docs/08-bench-benchmark.md) and the
[results footnotes](docs/results.md). Qwen3.8-27B (tag `q38b`) is the only column not yet measured
on the current engine; it is listed as pending in docs/08 §5.

## Supported methods: published SOTA baselines and framework baselines

Eyas reproduces state-of-the-art prompt optimization methods from the literature — **APE**,
**OPRO**, **EvoPrompt**, **ProTeGi**, **SPO**, **GEPA** — plus the framework baselines, all running
on one strategy contract at equal budgets. Δ is the TextVQA test gain over the seed prompt on
the 0.2.0a1 bench board (q9b, mean over seeds 42/43/44, machine-regenerated from the run dirs);
each row links its method card, and every paper method carries a conformance record against the
official repo pinned at commit level ([baseline fidelity](docs/baselines-fidelity.md)).

| Method | Published as | Algorithmic identity | Δ vs `raw` |
| --- | --- | --- | --- |
| [`opro`](docs/methods.md#opro) | **OPRO** — Yang et al., *Optimization by PROmpting*, ICLR 2024 ([arXiv:2309.03409](https://arxiv.org/abs/2309.03409)) | keeps an (instruction, score) trajectory in context; the model proposes its successor from the ranking | +4.2 pp |
| [`spo`](docs/methods.md#spo) | **SPO** — Xiang et al., *Self-Supervised Prompt Optimization*, Findings of EMNLP 2025 ([arXiv:2502.06855](https://arxiv.org/abs/2502.06855)) | reference-free answer voting: ABBA pairwise ballots, the selection channel never sees a gold label | +5.4 pp |
| [`evoprompt`](docs/methods.md#evoprompt) | **EvoPrompt** — Guo et al., ICLR 2024 ([arXiv:2309.08532](https://arxiv.org/abs/2309.08532)) | evolves a prompt population with LLM-run genetic / differential-evolution operators | **+9.1 pp** |
| [`ape`](docs/methods.md#ape) | **APE** — Zhou et al., *Large Language Models Are Human-Level Prompt Engineers*, ICLR 2023 ([arXiv:2211.01910](https://arxiv.org/abs/2211.01910)) | one-shot forward induction: induce instructions from demo pools, score the whole pool, keep the best | −0.1 pp |
| [`protegi`](docs/methods.md#protegi) | **ProTeGi** — Pryzant et al., EMNLP 2023 ([arXiv:2305.03495](https://arxiv.org/abs/2305.03495)) | textual gradients on sampled errors + beam search + UCB bandit candidate selection | +1.2 pp |
| [`hill_climb`](docs/methods.md#hill_climb) | framework baseline (fixed-suffix local search, no paper claim) | greedy local search appending fixed suffixes (2 per parent reachable in the shipped configs; see [methods](docs/methods.md#hill_climb)) | −0.1 pp |
| [`cot`](docs/methods.md#cot) | framework baseline (chain-of-thought rendering) | identity lives in the rendered prompt, not the loop | −40.6 pp on this judgeless QA task — the published anti-pattern row |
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

> **Upgrading from 0.1.x?** 0.2.0a1 carries breaking changes — `backend.name: vllm` now means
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

Write `tutorial_textvqa_opro.yaml` — the experiment is the YAML, and the whole connection to
your model is two lines:

```yaml
run:
  name: tutorial_textvqa_opro
  seed: 42
  final_eval:
    split: test

task:
  name: vqa
  params:
    data_dir: datasets/tutorial/textvqa/data
    images_dir: datasets/tutorial/textvqa/images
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
uv run eyas run --config tutorial_textvqa_opro.yaml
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
synthetic task: zero downloads, zero keys, zero GPU — against the OpenAI-protocol
stub that ships in the wheel (`python -m eyas.tools.stub_openai --port 8000`:
stdlib-only, deterministic, bound to 127.0.0.1).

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
the [bench board](docs/08-bench-benchmark.md) (plus the
[tutorial data layer](docs/07-tutorial-data.md) for the mini-split cells);
`eyas gen-configs` exports a cell's exact effective YAML when you want to edit it.

Working on Eyas itself — a repo checkout with `uv sync` and the `configs/`,
`examples/` and `scripts/` trees — starts with
`git clone https://github.com/Davidham3/eyas.git` and is covered in
[CONTRIBUTING](CONTRIBUTING.md).

## What every method shares

- Many methods on one strategy contract. `raw`, `cot`, `hill_climb`, `evoprompt`, `opro`,
  `ape`, `protegi`, `spo`, `gepa`: a method's algorithm identity lives only in its strategy's
  `step` decisions; the managed loop owns every invariant (budgets, evaluation, accounting,
  resume). That is what makes methods comparable on equal budgets, and writing a new one
  a ~100-line exercise.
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
authoritative architecture reference; the benchmark protocol is
[the bench board](docs/08-bench-benchmark.md), the mini-split data recipe is
[the tutorial data layer](docs/07-tutorial-data.md), and the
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
