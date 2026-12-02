# Bench benchmark: full-scale splits and the current-engine scoreboard

> Protocol + reproduction doc, and the **current-engine effect scoreboard**: every
> accuracy figure this repo publishes for 0.2.0 is emitted from the run set in §4 by
> `scripts/aggregate_bench_results.py`. The tutorial data layer (docs/07) documents
> the mini-split recipe the tutorials use; this doc covers the **headline benchmark**
> built on top of it, addressing the mini splits' documented limits (small samples,
> a single model, and a single budget tier).
>
> **One engine per board.** The 0.2.0 engine runs `backend.name: vllm` as a
> supervised `vllm serve` behind the OpenAI-compatible client. This doc publishes
> numbers from that engine only; no result measured on an earlier serving path is
> mixed in. The migration audit — what changed in transport, what the 40/40
> byte-identical parity check showed, and where the noise floor sits — is
> [Baseline fidelity §6](baselines-fidelity.md#6-engine-migration-audit-010--020-re-baseline).
> §5 lists the columns this board does not yet cover.
>
> - **B, model sweep**: the same cells at Qwen3.5-2B / 4B / 9B and
>   InternVL3.5-2B / 4B / 8B. Headline hypothesis: optimized small ≈ unoptimized
>   big (the cost-performance frontier that makes APO pay for itself). The 0.2.0
>   board covers the two Qwen headline columns (q2b / q9b); the rest are pending (§5).
> - **C, cost frontier**: judge-channel billing + token totals (landed in
>   `Cost.judge_*` / report `judge_reqs`/`in_tok`/`out_tok`); every bench run emits the
>   full cost profile, so accuracy tables can be read against requests/tokens.
>
> **The published run set**: open-dataset cells, 2 tags (q2b / q9b) × 6 datasets ×
> **all 8 methods** × seeds 42/43/44 = 48 sweeps / **288 runs**, every cell completed.
> Seeds 45–47 were then run for the methods whose adjacent gaps sit inside the noise
> band (144 additional cells, 4 methods per tag) — the acceptance check behind §4.3,
> not an extension of the published accuracy columns. Some cells replayed their loop
> bill from the run-directory record store after a transport retry; the tables mark
> them, and accuracy is the stored outcome of the same computation. Every table is
> regenerated from the run dirs by `scripts/aggregate_bench_results.py`:
>
> ```bash
> # <board family> is the run-output stem of this run set
> uv run python scripts/aggregate_bench_results.py bench-effect \
>     --sweep <board family> --tags q2b,q9b
> uv run python scripts/aggregate_bench_results.py headline \
>     --sweep <board family> --tags q2b,q9b
> ```
>
> The `--tags` restriction is required because this run family measured only the two
> columns it publishes.
>
> **Serving parameters are per run, not per board.** Every vllm cell here ran with
> `auto_size` on: the A100-80G device is probed and each run's `run_config.json`
> carries a `backend.resolved` block — the resolved serving profile and the source
> (`declared` / `derived` / `calibrated`) of every value. This page publishes
> accuracy and cost; the serving values and throughput of a cell are read from its
> run directory. To reproduce a cell's serve, run `eyas doctor --config <that
> run's config>` on the same device.
> The cells run full-scale splits, the shipped
> method contracts (hyperparameters, budgets, judging protocol) at bench scale,
> every cell rendering its own Hugging Face chat template (`hf_template` profile),
> and all 8 methods on every
> dataset, including the generative-demo pair (ape / opro) on sroie: the
> single-bucket degenerate label path on KIE (the identity-protocol precedent of
> the open-ended textvqa cells),
> publishing like any other cell.

## 1. Full-scale datasets (`datasets/bench/`; gitignored)

Built with the same `eyas prepare` recipe as the tutorial splits (shipped in the package as
`eyas.prepare`), only the
split knobs change:

```bash
uv run --extra prepare eyas prepare \
    --dataset pets  --output-root datasets/bench \
    --pets-train-per-label 8 --pets-val-per-label 4 --pets-test-per-label 30
uv run --extra prepare eyas prepare \
    --dataset cub   --output-root datasets/bench --source hf-mirror \
    --cub-families 25 --cub-species-per-family 8 --cub-imgs-per-species 10 \
    --cub-train-per-species 3 --cub-val-per-species 1 --cub-test-per-species 6
uv run --extra prepare eyas prepare \
    --dataset sroie --output-root datasets/bench \
    --sroie-train-n 248 --sroie-val-n 128 --sroie-test-n 250
uv run --extra prepare eyas prepare \
    --dataset textvqa --output-root datasets/bench \
    --textvqa-train-n 248 --textvqa-val-n 128 --textvqa-test-n 250
uv run --extra prepare eyas prepare \
    --dataset nextqa --output-root datasets/bench --nextqa-videos <NExT-QA.zip> \
    --nextqa-train-n 248 --nextqa-val-n 128 --nextqa-test-n 250
uv run --extra prepare eyas prepare \
    --dataset gsm8k --output-root datasets/bench \
    --gsm8k-train-n 248 --gsm8k-val-n 128 --gsm8k-test-n 250
```

The split-size flags are explicit on every command: the script's mini-split
defaults (100/30/100) are NOT the bench splits, and the published bandit cells
pin `8×31 = 248` on the 248-sample train splits; a tree built at the defaults
fails fast at run time.

The upstream source of each dataset, and its separate terms, are listed in
[Data and models](datasets.md); nothing is redistributed by this repository.

| dataset | split (train/val/test) | mini-split (train/test) | notes |
| --- | --- | --- | --- |
| pets | 296 / 148 / 1110 | 74/111 | 37 breeds, ≤30 images/label on test; σ(test)≈1.5pp |
| cub | 261 / 87 / 522 | 110/220 | 15 family groups / 87 species (families with ≥4 species with ≥10 imgs); same grouped-MCQ protocol as the mini splits |
| sroie | 248 / 128 / 250 | 100/100 | full available pool (626 receipts); test = 250, the complete upstream test split |
| textvqa | 248 / 128 / 250 | 100/100 | same labeled-val slice source, enlarged to the bench-scale budget tier |
| nextqa | 248 / 128 / 250 | — | video MCQ: one clip per sample (32 frames), one QA picked per video from the pooled official CSVs; clips come from the 6.5 GB NExT-QA pack (2.6 GB extracted, gitignored, never committed); σ(test)≈2.6pp |
| gsm8k | 248 / 128 / 250 | — | text-only numeric math QA (official `main` config; val carved out of the train split); one final answer, rule-scored; σ(test)≈2.6pp |

nextqa / gsm8k have no mini-split tutorial column: both joined the matrix at bench
scale only (the `--dataset all` path builds all six).

sroie note: the loader now pools the upstream test split as well (full-scale requirement);
the tutorial slices are unchanged on disk (not rebuilt).

## 2. Config matrix (one spec in the repo)

The published cells are ONE spec, `src/eyas/spec/benchmark.yaml`, expanded by
`eyas sweep --spec` (facet axes whose values are override dicts; cell bases are
assembled from the config spec, no base files read). No per-cell YAMLs exist:
each run directory persists its effective config and the spec content hash
(`run_config.json`), so the spec + the run dirs are the reproducibility record.
A cell's base is exactly the assembled tutorial cell of the same
dataset+method, so every cell inherits its
method's exact assembly contract (hyperparameters, protocols, budgets, judges)
verbatim: **this board differs from the tutorial splits only by data scale and
model size.** The expansion is bound by
contract tests (`tests/configs/test_matrix_configs.py`: 336 cells across the six boards, registry binding,
run identity, placeholder paths, InternVL load traits, bandit caps, curated
pools) and golden-parity to the published wave (`tests/configs/test_configspec.py`). What the axes carry:

- `tag` (`q2b,q4b,q9b,ivl2b,ivl4b,ivl8b,q38b`) → placeholder model path; InternVL
  tags additionally replace the rendering profile (custom code, `trust_remote_code`)
  and carry the engine trait. The q38b extension tag is scoped to all six open
  datasets.
- `dataset` (`pets,cub,sroie,textvqa,nextqa,gsm8k`) → the data directories the
  published runs used (`datasets/bench/...`, carried by each dataset's `bench:`
  bundle in `src/eyas/spec/datasets.yaml`).
- `method` (the 8 published strategies) → assembles the method identity onto the
  dataset contract — including the KIE `ape`/`opro` columns, which need no
  synthesis (the kie dataset contract + those method identities assemble to the
  exact cells the retired base-swap combos produced; golden parity proved it);
  two combos pin the bandit eval caps to the published bench plan (32/32/31/31).

`run.seed` 43/44 via `--set run.seed=NN` (the published seed convention); `run.trace:
true` is the spec's global `set`.

Run dirs: `outputs/matrix_<tag>_<ds>_s<seed>/NN-<run.name>/` (sweep layout, cache =
run dir, resubmit resumes).

## 3. Execution

Each (model tag, dataset, seed) runs as a 1×A100-80G job (vllm extra):
one matrix expansion of the 8 method cells through a single engine.
The published run set covers q2b / q9b × seeds 42/43/44, six datasets, all 8
methods each: **48 sweeps / 288 runs, zero failures**. The executable command:

```
uv run eyas sweep --spec src/eyas/spec/benchmark.yaml \
  --filter tag=q2b --filter dataset=pets \
  --set run.seed=42 \
  --set backend.params.model_path=<MODELS_ROOT>/Qwen/Qwen3.5-2B \
  --output-root outputs/matrix_q2b_pets_s42
```

(`--filter` selects the cells; `--set` layers per-cell overrides on top
of the expansion: model paths are placeholders in the spec, and `<MODELS_ROOT>`
stands for the local directory holding your model checkpoints, seeds 43/44 ride
the same flag. The data-path overrides are spec'd:
`task.params.data_dir`/`images_dir` carry the
published directories, so only the weights path needs a real value at run time.)

## 4. Results (q2b / q9b) — 0.2.0 engine

The two headline columns were measured end to end on the 0.2.0 serving path:
**2 tags × 6 datasets × 8 methods × seeds 42/43/44 = 48 sweeps / 288 runs**, every
cell completed with no failures. Seeds 45–47 were then added for the methods whose
adjacent gaps sit inside the noise band, to test whether the ranking shape this
board's predecessor published survives the engine migration (§4.3).

Transport provenance of this board:

- engine **eyas 0.2.0.dev0**, source commit `b9ecbd4`, spec_sha `8cb3b23c9e1d`;
- serving: managed `vllm serve`, vllm 0.29.0, transformers 5.22.0,
  `gpu_memory_utilization: 0.9`, admission at the vLLM default;
- runtime: one A100-80G container per tag × seed, one engine weight load per
  container (a sweep plan batches the six dataset waves), zero installs at run
  time — a pinned offline venv built from the 0.2.0 wheel;
- dates: 2026-11-24 → 2026-11-26 (seeds 42–44), 2026-11-27 (seeds 45–47).

Columns this board does not cover are listed in §5; do not read a number from a
different engine generation under the same column header.

The tables below are emitted from the run dirs by `scripts/aggregate_bench_results.py`
(command in the header block):

### 4.1 Headline (raw → best optimized, seeds 42/43/44)

| dataset | q2b | q9b |
| --- | --- | --- |
| pets | 81.2 → **83.2** (evoprompt) | 86.4 → **87.0** (evoprompt) |
| cub | 36.3 → **39.9** (evoprompt) | 50.4 → **52.6** (ape) |
| sroie | 81.2 → **83.3** (opro) | 81.4 → **89.1** (opro) |
| textvqa | 78.4 → **78.6** (protegi) | 77.2 → **85.9** (evoprompt) |
| nextqa | 66.0 → **71.1** (opro) | 85.1 → **85.1** (saturated) |
| gsm8k | 80.9 → **81.2** (ape) | 95.2 → **95.9** (cot) |

The shape the predecessor engine published carries over at the group level: the 9B
column keeps its large sroie / textvqa prompt headroom, the 2B column stays
saturated on pets/textvqa, and nextqa 9B is at its raw ceiling. Cells whose loop
bill shows
`(resume: billed on first attempt)` replayed from the run-directory record store
after a transport failure was retried; accuracy is the stored outcome of the same
computation and is unaffected.

### bench pets (accuracy)

| method | q2b accuracy | q9b accuracy | Δ q2b (pp) | Δ q9b (pp) |
|---|---|---|---|---|
| raw | 81.2% ±0.7% (n=3)<br>req 296 (judge 0) tok 90412/43959 [cost n=1] | 86.4% ±0.2% (n=3)<br>req (resume: billed on first attempt) |  |  |
| cot | 79.9% ±0.3% (n=3)<br>req 592 (judge 296) tok 264538/83622 [cost n=1] | 85.2% ±0.2% (n=3)<br>req (resume: billed on first attempt) | -1.2 | -1.3 |
| evoprompt | 83.2% ±1.9% (n=3)<br>req 12629 (judge 6315) tok 5526419/1606992 | 87.0% ±1.0% (n=3)<br>req (resume: billed on first attempt) | +2.0 | +0.6 |
| hill_climb | 81.7% ±0.4% (n=3)<br>req 6512 (judge 3256) tok 2230691/580669 [cost n=1] | 85.6% ±0.4% (n=3)<br>req (resume: billed on first attempt) | +0.5 | -0.8 |
| opro | 81.2% ±0.6% (n=3)<br>req 8880 (judge 4440) tok 3482383/469096 | 86.3% ±0.1% (n=3)<br>req 7499 (judge 3749) tok 3623520/3111522 | +0.0 | -0.2 |
| protegi | 79.0% ±1.3% (n=3)<br>req 1728 (judge 864) tok 741073/260149 | 83.1% ±4.5% (n=3)<br>req 2304 (judge 1152) tok 1332967/1409427 | -2.2 | -3.3 |
| spo | 65.3% ±7.0% (n=3)<br>req 885 (judge 0) tok 757945/206773 | 84.5% ±0.5% (n=3)<br>req 696 (judge 0) tok 506798/161980 | -15.9 | -1.9 |
| ape | 79.5% ±0.6% (n=3)<br>req 1579 (judge 789) tok 689632/199490 | 86.8% ±0.4% (n=3)<br>req 1579 (judge 789) tok 698875/567002 | -1.7 | +0.4 |

### bench cub (accuracy)

| method | q2b accuracy | q9b accuracy | Δ q2b (pp) | Δ q9b (pp) |
|---|---|---|---|---|
| raw | 36.3% ±0.5% (n=3)<br>req 261 (judge 0) tok 64061/47041 [cost n=1] | 50.4% ±0.1% (n=3)<br>req (resume: billed on first attempt) |  |  |
| cot | 35.7% ±0.4% (n=3)<br>req 522 (judge 261) tok 203331/94555 [cost n=1] | 48.3% ±0.7% (n=3)<br>req (resume: billed on first attempt) | -0.6 | -2.2 |
| evoprompt | 39.9% ±0.8% (n=3)<br>req 11658 (judge 5829) tok 4353323/1881571 | 50.4% ±0.5% (n=3)<br>req 783 (judge 392) tok 337830/351144 [cost n=2] | +3.6 | +0.0 |
| hill_climb | 35.7% ±0.8% (n=3)<br>req 4698 (judge 2349) tok 1346035/460691 [cost n=1] | 48.1% ±0.5% (n=3)<br>req (resume: billed on first attempt) | -0.6 | -2.4 |
| opro | 36.8% ±0.2% (n=3)<br>req 7656 (judge 3828) tok 2866601/1052552 | 49.3% ±1.2% (n=3)<br>req 8178 (judge 4089) tok 3527062/3752067 | +0.6 | -1.1 |
| protegi | 36.4% ±0.8% (n=3)<br>req 2283 (judge 1141) tok 797479/283067 | 50.0% ±3.5% (n=3)<br>req 2304 (judge 1152) tok 1155637/1313618 | +0.1 | -0.4 |
| spo | 30.4% ±5.8% (n=3)<br>req 794 (judge 0) tok 514638/237555 | 50.3% ±2.0% (n=3)<br>req 681 (judge 0) tok 427685/150616 | -5.9 | -0.2 |
| ape | 37.0% ±0.7% (n=3)<br>req 1566 (judge 783) tok 492580/182169 [cost n=2] | 52.6% ±0.5% (n=3)<br>req 1914 (judge 957) tok 708700/754575 | +0.8 | +2.1 |

### bench sroie (field_acc)

| method | q2b field_acc | q9b field_acc | Δ q2b (pp) | Δ q9b (pp) |
|---|---|---|---|---|
| raw | 81.2% ±0.1% (n=3)<br>req 248 (judge 0) tok 354210/24777 [cost n=1] | 81.4% ±0.3% (n=3)<br>req (resume: billed on first attempt) |  |  |
| cot | 74.3% ±1.1% (n=3)<br>pf 5.5% → parsed 78.6%<br>req 248 (judge 0) tok 363634/87111 [cost n=1] | 87.4% ±0.2% (n=3)<br>req (resume: billed on first attempt) | -6.9 | +6.0 |
| evoprompt | 82.5% ±0.2% (n=3)<br>req 6531 (judge 0) tok 9414991/690199 | 87.6% ±0.0% (n=3)<br>req 248 (judge 0) tok 359666/25891 [cost n=1] | +1.3 | +6.2 |
| hill_climb | 82.2% ±0.2% (n=3)<br>req 2728 (judge 0) tok 3930038/273858 [cost n=1] | 88.6% ±0.0% (n=3)<br>req (resume: billed on first attempt) | +1.0 | +7.2 |
| opro | 83.3% ±0.3% (n=3)<br>req 3720 (judge 0) tok 5410035/462973 | 89.1% ±0.5% (n=3)<br>req 3968 (judge 0) tok 5751184/411474 | +2.1 | +7.7 |
| protegi | 81.4% ±0.9% (n=3)<br>req 971 (judge 0) tok 1395129/99710 | 85.9% ±0.5% (n=3)<br>req 992 (judge 0) tok 1437862/101229 | +0.2 | +4.5 |
| spo | 80.7% ±0.3% (n=3)<br>req 682 (judge 0) tok 1157372/203981 | 85.4% ±2.4% (n=3)<br>req 531 (judge 0) tok 1252924/73183 | -0.5 | +4.0 |
| ape | 81.3% ±0.1% (n=3)<br>req 661 (judge 0) tok 944477/64330 | 88.6% ±0.2% (n=3)<br>req 827 (judge 0) tok 1189711/84173 | +0.1 | +7.2 |

### bench textvqa (accuracy)

| method | q2b accuracy | q9b accuracy | Δ q2b (pp) | Δ q9b (pp) |
|---|---|---|---|---|
| raw | 78.4% ±0.4% (n=3)<br>req 248 (judge 0) tok 196942/877 [cost n=1] | 77.2% ±0.2% (n=3)<br>req (resume: billed on first attempt) |  |  |
| cot | 71.7% ±0.3% (n=3)<br>req 248 (judge 0) tok 201902/1499 [cost n=1] | 36.3% ±0.5% (n=3)<br>req (resume: billed on first attempt) | -6.6 | -40.9 |
| evoprompt | 77.0% ±0.8% (n=3)<br>req 6365 (judge 0) tok 5176117/51114 | 85.9% ±0.3% (n=3)<br>req (resume: billed on first attempt) | -1.3 | +8.7 |
| hill_climb | 78.4% ±0.4% (n=3)<br>req 2232 (judge 0) tok 1795294/7793 [cost n=1] | 76.9% ±0.2% (n=3)<br>req (resume: billed on first attempt) | +0.1 | -0.3 |
| opro | 77.8% ±0.4% (n=3)<br>req 3224 (judge 0) tok 2592817/34625 | 81.5% ±1.4% (n=3)<br>req 3968 (judge 0) tok 3158760/33213 | -0.5 | +4.3 |
| protegi | 78.6% ±0.4% (n=3)<br>req 599 (judge 0) tok 485961/6798 | 78.3% ±1.7% (n=3)<br>req 1116 (judge 0) tok 908987/4255 | +0.2 | +1.1 |
| spo | 74.5% ±2.7% (n=3)<br>req 813 (judge 0) tok 923252/46764 | 79.6% ±4.7% (n=3)<br>req 773 (judge 0) tok 903160/20986 | -3.8 | +2.4 |
| ape | 78.4% ±0.4% (n=3)<br>req 744 (judge 0) tok 587850/73559 | 77.8% ±1.1% (n=3)<br>req 579 (judge 0) tok 456307/33612 | +0.0 | +0.6 |

### bench nextqa (accuracy)

| method | q2b accuracy | q9b accuracy | Δ q2b (pp) | Δ q9b (pp) |
|---|---|---|---|---|
| raw | 66.0% ±0.0% (n=3)<br>req 248 (judge 0) tok 2107162/1063 [cost n=1] | 85.1% ±0.4% (n=3)<br>req (resume: billed on first attempt) |  |  |
| cot | 64.5% ±0.8% (n=3)<br>req 496 (judge 248) tok 2162319/17361 [cost n=1] | 81.6% ±0.6% (n=3)<br>req (resume: billed on first attempt) | -1.5 | -3.5 |
| evoprompt | 66.4% ±2.3% (n=3)<br>req 15707 (judge 7853) tok 68257560/145370 | 84.8% ±0.0% (n=3)<br>req 5952 (judge 2976) tok 25742390/1040886 | +0.4 | -0.3 |
| hill_climb | 67.5% ±0.2% (n=3)<br>req 4464 (judge 2232) tok 19255597/35247 [cost n=1] | 85.1% ±0.2% (n=3)<br>req 2976 (judge 1488) tok 12861989/1944091 | +1.5 | +0.0 |
| opro | 71.1% ±2.0% (n=3)<br>req 6283 (judge 3141) tok 27319241/34549 | 83.5% ±1.0% (n=3)<br>req 6448 (judge 3224) tok 27973849/1194037 | +5.1 | -1.6 |
| protegi | 66.1% ±1.6% (n=3)<br>req 1695 (judge 847) tok 7353145/11471 | 82.8% ±1.1% (n=3)<br>req 2149 (judge 1075) tok 9449097/577578 | +0.1 | -2.3 |
| spo | 57.3% ±0.8% (n=3)<br>pf 13.5% → parsed 66.8%<br>req 384 (judge 0) tok 7612646/23874 | 84.8% ±0.0% (n=3)<br>req 180 (judge 0) tok 3679336/2925 [cost n=2] | -8.7 | -0.3 |
| ape | 66.7% ±0.2% (n=3)<br>req 1323 (judge 661) tok 5746157/8809 | 84.7% ±0.2% (n=3)<br>req 2480 (judge 1240) tok 10750291/447072 | +0.7 | -0.4 |

### bench gsm8k (accuracy)

| method | q2b accuracy | q9b accuracy | Δ q2b (pp) | Δ q9b (pp) |
|---|---|---|---|---|
| raw | 80.9% ±0.7% (n=3)<br>req 248 (judge 0) tok 25697/99439 [cost n=1] | 95.2% ±0.6% (n=3)<br>req (resume: billed on first attempt) |  |  |
| cot | 79.7% ±0.2% (n=3)<br>req 248 (judge 0) tok 29665/77192 [cost n=1] | 95.9% ±0.4% (n=3)<br>req (resume: billed on first attempt) | -1.2 | +0.7 |
| evoprompt | 79.3% ±1.6% (n=3)<br>req 5291 (judge 0) tok 587056/1745698 | 94.4% ±1.7% (n=3)<br>req 248 (judge 0) tok 27185/108750 [cost n=1] | -1.6 | -0.8 |
| hill_climb | 80.1% ±0.5% (n=3)<br>req 2232 (judge 0) tok 254089/890498 [cost n=1] | 94.3% ±0.5% (n=3)<br>req (resume: billed on first attempt) | -0.8 | -0.9 |
| opro | 77.9% ±2.2% (n=3)<br>req 2728 (judge 0) tok 311766/921421 | 94.7% ±1.1% (n=3)<br>req 3968 (judge 0) tok 421072/1276032 | -3.1 | -0.5 |
| protegi | 76.0% ±0.9% (n=3)<br>req 827 (judge 0) tok 97068/218370 | 94.8% ±0.7% (n=3)<br>req 806 (judge 0) tok 113405/345273 | -4.9 | -0.4 |
| spo | 76.1% ±0.2% (n=3)<br>req 140 (judge 0) tok 16974/42216 [cost n=2] | 95.6% ±0.3% (n=3)<br>req (resume: billed on first attempt) | -4.8 | +0.4 |
| ape | 81.2% ±0.0% (n=3)<br>req 744 (judge 0) tok 83456/202526 | 95.3% ±0.2% (n=3)<br>req 496 (judge 0) tok 59082/166793 | +0.3 | +0.1 |

### 4.2 A note on spread

Independent seeds on this board spread up to ±2 pp on the 2B optimizer cells
(pets spo ±7.0 is the outlier). Treat adjacent top-group methods as ties unless a
gap clears ≈1 pp on this board.

### 4.3 Ranking shape vs the pre-registered order (acceptance)

The comparison was pre-registered before the runs: per tag, the mean Δpp vs the
raw cell of the same tag and seed; tie groups are the transitive closure of
adjacent gaps < 0.5 pp in the ordering fixed before this board ran;
the current order must respect the between-group partial order (within-group
permutations are legal); any inversion is a failure and the line is not loosened
after seeing data.

- **q9b: reproduced.** Six-seed mean Δ: opro +1.58 > ape +1.37 > hill_climb
  +0.49 > spo +0.02 ≈ raw 0. Every frozen group holds. The two three-seed
  crossings (ape over opro by 0.25 pp, spo over hill_climb by 0.26 pp) disappear
  with six seeds: seed noise, not a shape change.
- **q2b: not reproduced.** Six-seed mean Δ: ape +0.18 > hill_climb +0.02 ≈ raw 0
  > protegi −0.50 > spo −4.95. hill_climb formally outranks raw (by 0.02 pp) and
  protegi (by 0.50 pp). The per-seed hill_climb − protegi gaps are
  +1.17 / +1.23 / +1.68 / +0.07 / +0.55 / −1.58 (SE ≈ 0.46): the two methods swap
  places across seeds, and the pre-registered tie-group boundary between them is
  not reproducible at this measurement's resolution. Strategies, sampling tiers
  and seed prompts are byte-identical across engine generations (the migration
  audit in [Baseline fidelity](baselines-fidelity.md) §6), so this reads as
  trajectory noise on a 2B model, not a transport defect. **The q2b board is
  published with that caveat**: its ordering claims stop at "top group ≈ raw"; do
  not quote sub-group orderings within the q2b top group.

## 5. Columns not on this board (pending)

The 0.2.0 board covers q2b / q9b only. Three column groups are deliberately
absent rather than carried over from another engine:

- **q4b (Qwen3.5-4B)** and **q38b** — the legacy tag label for **Qwen3.8-27B**
  (the tag reads like "3.8B"; the model is 27B, a public open-weight checkpoint).
  Qwen3.8 shares the `qwen3_5` architecture family, so its profile/thinking
  contract is inherited verbatim from the Qwen cells.
- **InternVL3.5-2B / 4B / 8B** — a second model family; those cells additionally
  replace the rendering profile (custom code, `trust_remote_code`).

The q4b / q38b / InternVL columns were not measured on the current engine and
are deliberately absent rather than imported from an earlier serving path: a
column header on this page always means a current-engine measurement. Re-running
these columns is tracked as the next board extension; until then, the
cross-family and size-sweep claims of B rest on the two published columns alone.
