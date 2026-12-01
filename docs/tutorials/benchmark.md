# Reproducing the benchmark

**What you'll learn:** how to rebuild a published benchmark cell on the bench splits (6 public datasets, unified budgets, 3 seeds) and how to read the result tables.

The study design and the result tables live in the [bench board](../08-bench-benchmark.md). The [tutorial data layer](../07-tutorial-data.md) documents the mini-split recipe the onboarding tutorials use; this tutorial is the hands-on path through the full-scale board.

**Developer / repository-checkout path.** The commands below run from a repository
checkout and use the `scripts/` dataset-build helpers. The spec itself now ships inside
the installed package (`src/eyas/spec` in the checkout, `eyas/spec` in a wheel), so a
pip user holds the identical spec — but reproducing the published benchmark end to end
additionally needs the bench-data build recipes that live in `scripts/`, so the full
study stays documented as the checkout path (single `--cell` runs work from a plain
install). For everyday optimization, pip users follow the inline-YAML tutorials
([Getting started](getting-started.md), [Your first optimization](first-optimization.md)).

## What is being reproduced

| Dataset | Task | train / val / test | Metric |
| --- | --- | --- | --- |
| pets (Oxford-IIIT Pet) | fine-grained breed MCQ | 296 / 148 / 1110 | accuracy |
| cub (CUB-200-2011 snapshot) | bird-species MCQ, 15 family groups | 261 / 87 / 522 | accuracy |
| sroie (SROIE receipts) | key-information extraction | 248 / 128 / 250 | field accuracy |
| textvqa (TextVQA labeled-val slice) | open-ended scene-text QA | 248 / 128 / 250 | accuracy (VQAv2 soft) |
| nextqa (NExT-QA) | video temporal/causal MCQ | 248 / 128 / 250 | accuracy |
| gsm8k (GSM8K) | numeric math QA | 248 / 128 / 250 | accuracy |

All runs share one open-weight VLM per column, one budget tier per method, and one scoring protocol; every method runs on seeds 42/43/44. The benchmark answers three questions: do serving paths agree, which strategies beat which baselines, and what does each strategy cost. The evidence for each is in [baseline fidelity §6](../baselines-fidelity.md#6-engine-migration-audit-010--020-re-baseline), the [bench board §4](../08-bench-benchmark.md), and the per-cell cost lines on the same board tables.

A note on data: every dataset below is downloaded at prepare time from its upstream host and none is redistributed by this repository; sources and their separate terms are listed in [Data and models](../datasets.md).

## Step 1 — install and prepare data

```bash
uv pip install "eyas[vllm,prepare]"    # or "eyas[api,prepare]" for remote endpoints
# from a repository checkout, the equivalent dev install is: uv sync --extra vllm --extra prepare
# --dataset is required (no default build); the split flags below are the bench splits:
uv run eyas prepare --dataset pets --output-root datasets/bench \
    --pets-train-per-label 8 --pets-val-per-label 4 --pets-test-per-label 30
uv run eyas prepare --dataset cub --output-root datasets/bench --source hf-mirror \
    --cub-families 25 --cub-species-per-family 8 --cub-imgs-per-species 10 \
    --cub-train-per-species 3 --cub-val-per-species 1 --cub-test-per-species 6
uv run eyas prepare --dataset sroie --output-root datasets/bench \
    --sroie-train-n 248 --sroie-val-n 128 --sroie-test-n 250
uv run eyas prepare --dataset textvqa --output-root datasets/bench \
    --textvqa-train-n 248 --textvqa-val-n 128 --textvqa-test-n 250
uv run eyas prepare --dataset gsm8k --output-root datasets/bench \
    --gsm8k-train-n 248 --gsm8k-val-n 128 --gsm8k-test-n 250
# nextqa needs the user-supplied clip pack via --nextqa-videos <zip|dir>:
uv run eyas prepare --dataset nextqa --output-root datasets/bench --nextqa-videos <NExT-QA.zip> \
    --nextqa-train-n 248 --nextqa-val-n 128 --nextqa-test-n 250
```

The script builds `datasets/bench/<ds>/{data,images}/`, downloading through a fallback chain (HF direct -> hf-mirror, plus ModelScope for `pets`). Point the `model_path` placeholder in the configs at a local checkpoint directory.

## Step 2 — single cell

Cells are assembled from the packaged config spec ([`src/eyas/spec`](../../src/eyas/spec) in the checkout) — there are no per-cell files to read before running; `--cell <dataset>/<method>` is the whole address. The address inventory is the published board tables ([bench board](../08-bench-benchmark.md)); preview any address offline first — it assembles the full config from the spec and prints its digest without executing anything:

```bash
uv run eyas run --cell pets/raw --dry-run
uv run eyas run --cell pets/raw \
  --set task.params.data_dir=datasets/bench/pets/data \
  --set task.params.images_dir=datasets/bench/pets/images
```

Each cell pins the whole protocol: data splits, backend, eval model, budget tier, and (where a method needs one) an evaluation judge — the spec layers (defaults / datasets / methods / cells) carry it, and the run directory's `run_config.json` records the effective config plus the spec content hash (`run.spec_sha`). The `--set` lines above repoint the assembled cell at the bench tree; independent replicates are a one-key override:

```bash
uv run eyas run --cell pets/raw --set run.seed=43 \
  --set task.params.data_dir=datasets/bench/pets/data \
  --set task.params.images_dir=datasets/bench/pets/images
```

Data paths resolve relative to the current directory: run from where Step 1 built
`datasets/bench/` (a fresh install in a different directory finds no data there —
the assembled config is identical, the dataset roots are not).

## Step 3 — sweep

```bash
uv run eyas gen-configs --cell pets/raw --cell pets/cot
uv run eyas sweep --config configs/generated/pets_raw.yaml \
                  --config configs/generated/pets_cot.yaml \
                  --set task.params.data_dir=datasets/bench/pets/data \
                  --set task.params.images_dir=datasets/bench/pets/images
```

`sweep` runs configs sequentially (one `--config` per file) and aborts the sweep if any run fails. Each cell gets its own run directory; re-running a cell reuses records only when it re-enters that directory (`--resume`, or a fixed output/cache dir).

For a large factorial study there is no need to enumerate one file per cell: `--spec` expands the published benchmark spec (facet axes over assembled cells) directly; the published bench study runs exactly this way (`src/eyas/spec/benchmark.yaml`, docs/08 §2-3). The spec's dataset bundles carry the `datasets/bench/...` paths, so only the weights path needs a real value:

```bash
uv run eyas sweep --spec src/eyas/spec/benchmark.yaml \
  --filter tag=q2b --filter dataset=pets \
  --set run.seed=42 \
  --set backend.params.model_path=/path/to/Qwen3.5-2B
```

## Step 4 — collect results

```bash
uv run eyas report --run outputs/tutorial_pets_raw/<stamp> --format md
```

Each run directory's `result.json` carries the final test-split score (configs set `run.final_eval.split: test`, reported under `final_eval`), the per-round history, and the cost aggregates. The cost tables are just the `total_cost` and `cost_by_tier` fields across runs: the runtime counts requests and wall time, bills the judge channel separately (`judge_requests`), and aggregates response tokens; `python scripts/aggregate_bench_results.py bench-effect` re-emits the published tables from the run dirs.

## Reading the tables

Three headline findings from the bench board; all numbers and caveats are in the [bench board](../08-bench-benchmark.md):

- **Serving paths agree.** A 40/40 byte-identical greedy-output audit gated the 0.1.0 → 0.2.0 engine migration ([baseline fidelity §6](../baselines-fidelity.md#6-engine-migration-audit-010--020-re-baseline)), so every cell on the current board prices the same model work as the in-process engine did.
- **Strategies diverge by task shape.** No method dominates everywhere, which is why the framework makes them swappable. Structured extraction rewards opro (+7.7 pp on sroie at 9B); on nearly-saturated pets the optimizers sit within ≈1 pp of the seed prompt at 9B; on cub ape leads at 9B (+2.1 pp); and on judgeless textvqa prompts buy answer-format gains (evoprompt +8.7 pp at 9B) while the CoT invitation collapses the first-line answer contract (−40.9 pp).
- **Costs vary orders of magnitude**, from single-pass baselines to heavy multi-round optimizers. The scoreboard pairs every score with its price; a method that wins 1 point for 5x requests is a trade.

## Adding a dataset

Your dataset slots into the same protocol if it fits one of the shipped task shapes: grouped multiple choice (`mcq`), open-ended VQA (`vqa`), or entity extraction (`kie`). Build split manifests in the documented formats, export a cell as an editable base (`uv run eyas gen-configs --cell <ds>/<method>`), swap the `task` block, and you inherit the entire comparison machinery: strategies, seeds, record caching, cost accounting. See [Custom tasks](custom-task.md) for genuinely new scoring semantics.

## Next steps

- [Understanding results](understanding-results.md): what `result.json`, `checkpoint.json` and `report` give you.
- The [bench board](../08-bench-benchmark.md): full protocol, the current-engine scoreboard, and the pending columns.
- The [tutorial data layer](../07-tutorial-data.md): the mini-split recipe for a first end-to-end run.