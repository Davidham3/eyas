# Quickstart protocol tier (Pets / SROIE / CUB / TextVQA)

> The **out-of-the-box protocol tier**: four open datasets, the same method
> contracts, budgets and judging protocol the bench board runs at full scale, on
> the mini splits (σ≈3 percentage points (pp)) with one model (Qwen3.5-9B). This
> page documents the tier — its datasets, seed prompts, method profiles and
> reproduction commands — not its results.
>
> **Where the numbers live.** The effect scoreboard is
> [the bench board](08-bench-benchmark.md), where every published accuracy figure
> is a current-engine measurement. This page publishes no result tables.
>
> The transport audit that authorized the engine migration (40/40 byte-identical
> greedy outputs across the two serving paths, Qwen3.5-2B, vllm 0.29.0, temperature
> 0, seed 42, thinking off) is recorded in
> [Baseline fidelity §6](baselines-fidelity.md#6-engine-migration-audit-010--020-re-baseline).

## 1. Datasets and tasks

Data is built by `eyas prepare` (shipped in the package as `eyas.prepare`) into
`datasets/quickstart/<ds>/`
(download channels: HF direct → hf-mirror → ModelScope, with automatic fallback via
`--source auto`; `--dataset` is required: pick the datasets explicitly, `all`
builds all six). pets / cub use a **within-group multiple-choice** protocol: choices
is the class list within the group the sample belongs to (not the full class pool),
with splits built per group (`McqTask` grouped-sampling semantics); sroie follows the
KIE protocol (zero judge, rule-based scoring).

The quickstart tier covers the **four benchmark columns** below at mini-split
scale. The prepare script and the config family additionally ship cells that are
not quickstart columns; they join the bench board at bench scale only (docs/08).

**Quickstart-tier columns:**

| Dataset | Source | Task | Groups and choices | train / test | Primary metric |
| --- | --- | --- | --- | --- | --- |
| pets | Oxford-IIIT Pet (timm/oxford-iiit-pet) | mcq breed selection | two groups: cat (12 breeds) / dog (25 breeds) | 74 / 111 | accuracy |
| cub | CUB-200-2011 snapshot | mcq bird-species selection | 8 bird groups (7+7+7+7+7+7+7+6, 55 species in total) | 110 / 220 | accuracy |
| sroie | SROIE receipts | kie entity extraction | single group; four fields company / address / date / total | 100 / 100 | field_acc (aux strict_acc / char_sim) |
| textvqa | TextVQA scene-text QA (`lmms-lab/TextVQA`, labeled-val slice) | vqa open-ended answering | none — no variants exist for open-ended QA (identity protocol); VQAv2 soft accuracy `min(1, eq/3)` over 10 human answers, zero judge | 100 / 100 | accuracy |

**Additional shipped cells** (no quickstart column; bench-scale splits and
results in docs/08; the train/test figures here are the script's quickstart-tier
defaults, not the bench splits):

| Dataset | Source | Task | Groups and choices | train / test | Primary metric |
| --- | --- | --- | --- | --- | --- |
| gsm8k | GSM8K (`openai/gsm8k` config `main`; val carved out of the train split) | math_qa numeric open-ended solving | none — the gold answer is the `#### <number>` value, rule-scored exact match, zero judge | 100 / 100 | accuracy |
| nextqa | NExT-QA (official `doc-doc/NExT-QA` annotations + the 6.5GB clip pack; the public mirrors hold the 1,570 val+test clips, so sampling runs within the supplied pack) | video_mcq temporal/causal selection | 5 options per question, one QA per video, each clip in exactly one split | 100 / 100 | accuracy |

A third extra, `mixed` (the `mixed/<method>` cells), is a zero-download
synthetic smoke dataset: seven per-sample modality combinations built locally by
`scripts/prepare_mixed_data.py` (its clip encoder needs PyAV:
`uv run --with av python scripts/prepare_mixed_data.py`), verified end to end per
combination on the scripted mock backend; it is not a benchmark column.

Seed prompts (task-layer defaults, the common starting point of the optimization
methods):

- mcq (pets / cub): `Classify the content of the target image.`
- kie (sroie): `{image}Extract the following fields from this image: {choices}` +
  `Respond with a JSON array of entity records. Output [] if none are present.`
- vqa (textvqa): `Answer the question about the target image with a short factual
  phrase (one to five words).` The short-answer clause is the task's output
  contract (KIE's JSON clause, same precedent): the first-line scorer grades a
  correct-but-verbose answer as 0
- math_qa (gsm8k): "Solve the math problem. Show your reasoning, then write the final
  answer on the last line exactly as Answer: <number>." The last-line contract is
  the scorer's parse target; the board is judgeless
- video_mcq (nextqa): `Classify the content of the target video.` One Question line
  plus the five options; demos carry no clip (engine media limits)
- mcq cot arms: add `assistant_prefix: "Let's think step by step."` on top of the seed
  template; mcq pairs with `judge: mcq_llm(variant=cot, classify_original_task=true)`
  (judge requests ≈×2); kie has no judge.
- vqa (textvqa): no judge (soft accuracy is rule-scored on the annotated answer
  list), and because `VqaTask` parses the **first non-empty line** as the answer, the
  CoT cell adopts an answer-first contract (short phrase on line 1, optional
  justification after), a deliberate deviation from the MCQ CoT cells, which may
  reason before the letter. textvqa is a full column (8 methods × seeds
  42/43/44 on the bench board); the demo-path strategies (ape / opro) render each
  demo's `question` natively, and label-bucket signals take the single-bucket
  degenerate path.

## 2. Method profiles and budget sizing

Unified weights Qwen3.5-9B (bfloat16), `prefetch_workers: 8` on the vllm arm
(the workers read/decode images, and on video datasets decode clips client-side
too; the backend mirrors `engine_kwargs.media_io_kwargs["video"]` into that
decoder); the
vllm engine profile is `enforce_eager + prefix_caching off +
max_num_batched_tokens 16384 + max_num_seqs 512` (`model_path` parameterized,
placeholder inside the config).

- **Method profiles**: 8 methods (sroie as 6) × seeds {42, 43, 44}.
  hill_climb 3 rounds × per_parent 2,
  opro 4 rounds, evoprompt 3 rounds (GA: the official N_P=10 initial pool ships
  in the config as 10 curated `strategy.seeds` prompts, bench cells inheriting
  them verbatim; an evoprompt GA cell whose pool holds < 2 distinct prompts is
  rejected at init), ape default 4 candidates in a single round, spo
  20 rounds, protegi 3 rounds; hyperparameters
  in the packaged spec (`src/eyas/spec`; the assembled `<ds>/<method>` cells). Every shipped cell pins its
  budget allocator explicitly: `budget.name` + the allocator's cap parameters
  (flat = parameterless, pinned with empty params; bandit = all four
  constructor parameters: `eval_rounds`/`samples_per_eval`/`c`/`keep_top`). No
  run's effective budget rides on an implicit constructor default
  (scan: `tests/configs/test_configs.py`). Note for the bandit cells (**config is
  law**): the runtime executes the configured window plan exactly and
  never rewrites a configured value; a pull starting at or beyond the split end
  fails fast with a `ValueError` carrying the arithmetic **and both remediation
  values** (`samples_per_eval ≤ n // eval_rounds`, `eval_rounds ≤
  n // samples_per_eval`). The shipped bench cells are correct by construction:
  the 14 cells on the 248-sample sroie/textvqa splits pin `8×31 = 248` exactly
  (the matrix spec's bandit combos), the cub 261 /
  pets 296 cells keep the official `8×32` (256 fits whole). The four quickstart cells are sized to
  their toy splits by the configurator:
  `eval_rounds=8` stays (paper structure) and
  `samples_per_eval = floor(n/8)`: pets `9` (74), cub `13` (110), sroie `12`
  and textvqa `12` (100), so all eight configured pulls serve full windows and
  the split tail (2/6/4/4) is never consumed (docs/baselines-fidelity.md §4.5
  D7/D8). The quickstart bases' budget block is inherited into every bench-scale
  cell through the matrix spec's base template, and the spec's bandit combos pin
  the bench caps explicitly (`32`/`32`/`31`/`31`), so toy-sized caps can never leak
  into the bench cells (bound in `tests/configs/test_matrix_configs.py`).
- **Cost accounting**: wall / request count incl. the judge channel / input tokens.
  Request counts cover
  evaluation + judge + optimizer generation requests passing the planner chokepoint;
  verdict usage rides `Verdict.usage` into `Cost.judge_requests/judge_input_tokens/
  judge_output_tokens` and response usage aggregates into token totals. A cell whose
  final loop pass was fully served by the run-dir record store bills zero (its bulk
  cost was billed on an earlier attempt of the same run dir); such cells are marked
  *(resume)* and their accuracies are exact (record-store replay). Every bench
  table carries these cost lines per cell (docs/08 §4).

Sweep order (the shipped 8-method set; sroie as its 6-method subset): raw →
cot → evoprompt → hill_climb → opro → protegi → spo → ape. The full-scale
benchmark (larger splits, model columns, cost frontier) lives in docs/08.

## 3. spo notes

spo's selection is the paper's **reference-free one-vs-one (OvO) voting** (SPO, Findings of EMNLP 2025):
answer-vs-answer majority voting over the model's own answers: 4-vote ballots with
the ABBA side swap, unparsable/tie votes tallied 0.5 per side, votes riding the
generate channel's compare tier; the bench board runs the same implementation.

## 4. Reproduction guide

```bash
uv sync --extra vllm                # or --extra api
# The quickstart cells need the four columns; --dataset is required (no default build).
uv run --extra prepare eyas prepare --dataset both --source auto   # pets + sroie
uv run --extra prepare eyas prepare --dataset cub --source auto
uv run --extra prepare eyas prepare --dataset textvqa --source auto
# --dataset all additionally builds the bench-only gsm8k / nextqa cells (docs/08);
# nextqa requires the user-supplied clip pack via --nextqa-videos (see below).
# data lands in datasets/quickstart/<ds>/{data,images}/; point each config's model_path
# (or, for the OpenAI arm, base_url / model) at a local Qwen3.5-9B

# A single run is the quickest smoke test — the cell assembles from the packaged spec
# (its directory is not read by the aggregator):
uv run eyas run --cell pets/raw --set run.seed=42
uv run eyas report --run outputs/quickstart_pets_raw/<stamp> --format md

# One sweep per dataset × seed, written into the stems the script reads:
# <outputs-root>/qs_<ds>_s<seed>/NN-<run.name>.
# Sweep takes files, so export the cell grid first (gitignored GENERATED YAMLs,
# rendered from the same spec the assembled runs ride); then the block below —
# pets / seed 42 — repeats for <ds> in pets, cub, sroie, textvqa and <seed> in
# 42 43 44 (sroie has six methods — drop opro and ape).
uv run eyas gen-configs
uv run eyas sweep --output-root outputs/qs_pets_s42 --set run.seed=42 \
  --config configs/generated/pets_raw.yaml \
  --config configs/generated/pets_cot.yaml \
  --config configs/generated/pets_evoprompt.yaml \
  --config configs/generated/pets_hill_climb.yaml \
  --config configs/generated/pets_opro.yaml \
  --config configs/generated/pets_protegi.yaml \
  --config configs/generated/pets_spo.yaml \
  --config configs/generated/pets_ape.yaml
uv run python scripts/aggregate_bench_results.py quickstart-effect --dataset pets
uv run python scripts/aggregate_bench_results.py quickstart-cost
```

- OpenAI-arm variants: the `<ds>/<method>` cells' `openai` variant
  (`<ds>` ∈ {pets, cub, sroie}, methods raw/cot; the openai arm's `base_url` / `api_key_env` point at
  any OpenAI-compatible endpoint; rendering is left to the server), written to their own
  output stem when you want a parity check against the vllm arm.
- The run directory is the checkpoint: `--resume <run_dir>` re-enters it
  (evaluation records persist per sample into `<run_dir>/cache/eyas.sqlite` keyed
  by (namespace, prompt_id, sample_id, split); a hit skips inference and judging);
  a sweep into the same `--output-root` reuses its deterministic per-cell
  directories. Changing judging / seeds / algorithm semantics requires a fresh run
  directory.
- Results land in `outputs/<run_name>/<stamp>/result.json` (keys: best / ranked /
  history / total_cost / cost_by_tier / final_eval; the primary metric is accuracy
  for pets/cub/textvqa and field_acc for sroie). Note: `--dataset all` additionally
  builds textvqa (3 parquet shards of ~310 MB, ~7 min via hf-mirror), gsm8k (HF
  `openai/gsm8k` via hf-mirror; pass `--source hf-mirror` where huggingface.co is
  unreachable) and nextqa (needs the local clip pack via `--nextqa-videos <zip|dir>`;
  its annotations come from raw.githubusercontent.com, or from
  `--nextqa-annotations <dir with train.csv/val.csv/test.csv>` where that host is
  blocked).

## 5. Known boundaries

- The quickstart tier is single model (Qwen3.5-9B) × single budget tier × 3 seeds
  on mini splits (σ≈3 pp). The model-size, second-family and full-split coverage
  lives in [the bench board](08-bench-benchmark.md); the columns it does not yet
  cover are listed there in §5.
- Cost accounting is current: every bench table carries per-cell cost lines on the
  build carrying judge-channel billing (`Cost.judge_*` from `Verdict.usage`,
  token totals from response usage; `report` surfaces `judge_reqs` / `in_tok` /
  `out_tok`). Cells whose final loop pass was fully served by the run-dir record
  store bill zero and are marked *(resume)*; their accuracies are exact.
- Some cells of a resumed sweep replay their loop from the record store and bill
  zero wall time after a transport retry. The bench board's *(resume)* marks
  apply the same convention.
- Every number on the bench board carries the current judging and method-port
  semantics; `docs/baselines-fidelity.md` records the method-fidelity contract
  behind them.

## Read next

- The [bench board](08-bench-benchmark.md): the current-engine scoreboard (full
  splits, model columns, cost frontier) this protocol tier is the entry point to.
- [Reproducing the benchmark](tutorials/benchmark.md): the hands-on path through this
  protocol.
- [Baseline fidelity](baselines-fidelity.md): paper conformance of every published
  baseline, plus the engine-migration audit.
