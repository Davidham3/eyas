# Bench benchmark: full-scale splits and the current-engine scoreboard

> Protocol + reproduction doc, and the **current-engine effect scoreboard**: every
> accuracy figure this repo publishes for 0.2.0a1 is emitted from the run set in §4 by
> `scripts/aggregate_bench_results.py`. The tutorial data layer (docs/07) documents
> the mini-split recipe the tutorials use; this doc covers the **headline benchmark**
> built on top of it, addressing the mini splits' documented limits (small samples,
> a single model, and a single budget tier).
>
> **One engine per board.** The 0.2.0a1 engine runs `backend.name: vllm` as a
> supervised `vllm serve` behind the OpenAI-compatible client. This doc publishes
> numbers from that engine only; no result measured on an earlier serving path is
> mixed in. The migration audit — what changed in transport, what the 40/40
> byte-identical parity check showed, and where the noise floor sits — is
> [Baseline fidelity §6](baselines-fidelity.md#6-engine-migration-audit-010--020-re-baseline).
> §5 lists the columns this board does not yet cover.
>
> - **B, model sweep**: the same cells at Qwen3.5-2B / 4B / 9B and
>   InternVL3.5-2B / 4B / 8B. Headline hypothesis: optimized small ≈ unoptimized
>   big (the cost-performance frontier that makes APO pay for itself). The 0.2.0a1
>   board carries all six columns (q2b / q4b / q9b / ivl2b / ivl4b / ivl8b);
>   §5 lists what still sits outside it.
> - **C, cost frontier**: judge-channel billing + token totals (landed in
>   `Cost.judge_*` / report `judge_reqs`/`in_tok`/`out_tok`); every bench run emits the
>   full cost profile, so accuracy tables can be read against requests/tokens.
>
> **The published run set**: open-dataset cells, **6 tags (q2b / q4b / q9b / ivl2b
> / ivl4b / ivl8b) × 6 datasets × all 8 methods × seeds 42/43/44 = 864 cells**,
> every cell completed, all of it from one run family (`m4rb2`, board tag `r12`;
> one cell, `q2b/cub/s44/spo`, was replayed once under tag `r12b` after the
> pre-publication sentinel flagged its champion candidate — the replay passed the
> same per-cell checks). Every table is regenerated from the run dirs by
> `scripts/aggregate_bench_results.py`:
>
> ```bash
> # m4rb2 is the run-output stem of the published run set
> uv run python scripts/aggregate_bench_results.py bench-effect --sweep m4rb2
> uv run python scripts/aggregate_bench_results.py headline --sweep m4rb2
> ```
>
> The full per-dataset effect tables — every method × model cell with its cost
> line — plus the 0.1.0 comparison tables, the card-hour tables and the
> scoring-channel footnotes are published on one page, the
> [release-board results](results.md); this doc keeps the protocol, the headline
> and the ranking acceptance.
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

Run dirs: `outputs/<family>_<tag>_<ds>_s<seed>/NN-<run.name>/` (sweep layout, cache =
run dir, resubmit resumes; the published wave's family stem is `m4rb2`).

## 3. Execution

Each (model tag, dataset, seed) is one matrix expansion of the 8 method cells
through a single engine, and the published board batches the six dataset waves
of a tag into one 1×A100-80G container per tag × seed (vllm extra, one engine
weight load per container). The published run set covers all six tags, six
datasets and seeds 42/43/44, all 8 methods each: **108 expansions / 864 runs,
zero failures**. The executable command:

```
uv run eyas sweep --spec src/eyas/spec/benchmark.yaml \
  --filter tag=q2b --filter dataset=pets \
  --set run.seed=42 \
  --set backend.params.model_path=<MODELS_ROOT>/Qwen/Qwen3.5-2B \
  --output-root outputs/m4rb2_q2b_pets_s42
```

(`--filter` selects the cells; `--set` layers per-cell overrides on top
of the expansion: model paths are placeholders in the spec, and `<MODELS_ROOT>`
stands for the local directory holding your model checkpoints, seeds 43/44 ride
the same flag. The data-path overrides are spec'd:
`task.params.data_dir`/`images_dir` carry the
published directories, so only the weights path needs a real value at run time.)

## 4. Results (all six model columns) — 0.2.0a1 engine

All six model columns were measured end to end on the 0.2.0a1 serving path:
**6 tags × 6 datasets × 8 methods × seeds 42/43/44 = 108 expansions / 864 cells**,
every cell completed with no failures. Every published cell on this page comes
from the single `m4rb2` run family, so no column mixes runs across waves. This
page replaces the first 0.2.0 tables (the q2b / q9b columns measured
2026-11-24 → 2026-11-26): same engine generation and protocols, but the current
board extends to all six columns and re-measured the two Qwen columns in its own
batch. The full effect tables (every method × model cell with its cost line),
the 0.1.0 comparison tables and the card-hour tables are on the
[release-board results page](results.md).

Transport provenance of this board:

- engine: the pinned **0.2.0a1 wheel** installed from the release index inside each
  run container — the board never ran against an editable source tree; the wheel
  checksum, the config digests and the batch timestamps ship with the release as
  its provenance artifacts;
- run set: family `m4rb2`, board tag `r12`; the one cell `q2b/cub/s44/spo` was
  replayed once under tag `r12b` after the pre-publication sentinel flagged its
  champion candidate (the recorded score was numerically plausible — the
  sentinel, not the score, caught it);
- runtime: one A100-80G container per tag × seed, one engine weight load per
  container (a sweep plan batches the six dataset waves), zero installs at run
  time; serving stays `auto_size` as described above;
- per-cell provenance gate: every one of the 864 cells is unique, fresh within
  its batch window and free of sentinel signatures — 864/864 green at board
  close (2026-12-09);
- card-hours: the board's serve accounting is **167.23 GPU card-hours**, and the
  four-dataset re-baseline comparison scope of §4.3 reports **93.79** of them;
  both figures are deduplicated serve-lifecycle wall time (a serve is counted
  once at the maximum wall across its serve log, never summed per cell), and the
  per-batch / per-tag tables are on the [results page](results.md).

Columns this board does not cover are listed in §5; do not read a number from a
different engine generation under the same column header.

### 4.1 Headline (raw → best optimized, seeds 42/43/44)

| dataset | q2b | q4b | q9b | ivl2b | ivl4b | ivl8b |
| --- | --- | --- | --- | --- | --- | --- |
| pets | 81.4 → **85.8** (evoprompt) | 83.3 → **83.5** (evoprompt) | 86.3 → **87.6** (evoprompt) | 47.1 → **49.1** (opro) | 51.4 → **55.9** (evoprompt) | 53.8 → **58.2** (evoprompt) |
| cub | 37.2 → **40.7** (evoprompt) | 38.3 → **38.5** (opro) | 50.7 → **51.9** (evoprompt) | 22.3 → **31.1** (cot) | 27.1 → **33.8** (evoprompt) | 34.4 → **37.1** (cot) |
| sroie | 81.5 → **82.4** (evoprompt) | 88.5 → **88.4** (saturated) | 81.4 → **88.6** (opro) | 78.9 → **80.6** (opro) | 83.6 → **86.4** (evoprompt) | 80.3 → **82.6** (cot) |
| textvqa | 78.7 → **78.9** (ape) | 79.3 → **83.9** (evoprompt) | 77.5 → **86.6** (evoprompt) | 75.7 → **76.2** (evoprompt) | 69.3 → **76.0** (evoprompt) | 76.8 → **80.2** (evoprompt) |
| nextqa | 66.8 → **69.1** (protegi) | 64.4 → **82.4** (ape) | 84.7 → **85.1** (evoprompt) | 70.4 → **70.5** (hill_climb) | 74.7 → **78.0** (evoprompt) | 82.0 → **82.7** (opro) |
| gsm8k | 80.4 → **81.6** (hill_climb) | 93.1 → **93.6** (evoprompt) | 95.1 → **94.9** (saturated) | 83.7 → **84.9** (evoprompt) | 92.7 → **94.1** (protegi) | 94.8 → **96.3** (evoprompt) |

Every dataset × model cell but two gained against its raw anchor; the two
exceptions are marked saturated: q4b/sroie (best optimized 88.4 against raw
88.5) and q9b/gsm8k (94.9 against raw 95.1).
A saturated cell's high number belongs to the checkpoint, not to the optimizer —
do not read it as a method result. The small-vs-big comparison this sweep exists
to test (optimized small ≈ unoptimized big) holds where the two sizes' raw
scores are close (sroie: the best ivl2b cell 80.6 against the ivl8b raw 80.3;
textvqa even flips outright: the best q2b cell 78.9 against the q9b raw 77.5)
and fails wherever the raw gap exceeds 10 pp (cub, nextqa and gsm8k in both
families).

### 4.2 A note on spread

Independent seeds on this board spread up to ±3.7 pp on optimizer cells; the
outlier family is `spo` on pets — σ 9.1 pp at q2b and 8.0 pp at ivl2b. One
single seed cell drives most of the ivl2b damage: `ivl2b/pets/s44/spo` sits
−15.23 pp against its raw anchor (the column records parse-fail 13.1%, and its
parsed-only accuracy is 49.6%); it is published as measured and kept as a real
method weakness, not sanitized. The acceptance check below ties adjacent gaps
inside a 0.5 pp band; when reading the published tables, treat adjacent gaps
under ≈1 pp as ties and never rank methods from a single cell.

### 4.3 Ranking acceptance vs the frozen 0.1.0 order

The comparison was pre-registered before the runs: per tag, the mean Δpp vs the
raw cell of the same tag and seed; tie groups are the transitive closure of
adjacent gaps < 0.5 pp in the ordering fixed before this board ran;
the current order must respect the between-group partial order (within-group
permutations are legal); any inversion is a failure and the line is not loosened
after seeing data. Two scope rules were fixed before the check:

- **Dataset scope.** The frozen 0.1.0 baseline covers the four datasets both
  generations froze (pets / cub / sroie / textvqa), so the verdict compares
  those four columns; the 0.2.0a1 baseline released with this board is re-frozen
  over all six datasets.
- **Channel scope.** A comparison is only meaningful between cells scored by
  the same channel. The rule matcher and the LLM judge measure different
  quantities (the channel tables and the full methodology are footnote F1 on
  the [results page](results.md#f1-two-scoring-channels-rule-vs-judge)):
  `raw` and `spo` are rule-scored on every dataset, the other six methods are
  judge-scored on pets / cub / nextqa and rule-scored elsewhere. Cross-channel
  comparisons are withdrawn from the assertion set — withdrawn as invalid
  comparisons and disclosed, not exempted.

Outcome per tag (full shift tables on the
[results page](results.md#comparison-vs-the-0-1-0-board)):

- **q2b / q4b / q9b / ivl8b: the between-group partial order is respected.**
  Two reading notes. The q2b frozen order places `spo` last; re-baselining
  lifted `spo` from −5.58 to −3.32 (a narrower gap to the raw anchor), and the
  frozen group {opro, ape, protegi, raw, hill_climb} is exactly the region where
  the band says no ordering claim exists — do not quote sub-group orderings
  inside a tie group. The q4b frozen order places `spo` in the third group
  {spo, protegi}; on re-measurement `spo` rose +1.08 pp to −0.02, which merged
  that boundary into the band's tie chain (`raw` +0.00, `opro` −0.16,
  `hill_climb` −0.44 — all adjacent gaps under 0.5 pp). The verdict counts this
  as band agreement, not as `spo` overtaking: read neither order inside the
  group.
- **ivl2b: one real ordering change, acknowledged.** `raw` (+0.00) outranks
  `spo` (−0.69) across the frozen groups. Same channel (both rule-scored), so
  the comparison is direct; per cell, raw wins 10 of 18 (spo 6, two ties).
  spo's deficit concentrates on nextqa / gsm8k and on the §4.2 outlier cell.
  The 0.2.0a1 frozen order records raw > spo for ivl2b: this is the board
  re-baselined and re-measured, not a "fix" of the old board.
- **ivl4b: one real ordering change, acknowledged.** `protegi` (+2.63) outranks
  `hill_climb` (+2.00), 0.63 pp outside the tie band. Same channel (both
  judge-scored), per cell protegi wins 13 of 18, and the shift rides protegi
  moving up (+1.50 pp against its 0.1.0 position), not hill_climb collapsing.
  The 0.2.0a1 frozen order records protegi > hill_climb.
- **Two cross-channel comparisons were withdrawn and disclosed:** ivl4b
  `protegi > spo` and q2b `spo > cot`. Both compare a judge-channel cell
  against a rule-channel cell, so the comparison is invalid in both directions
  and the assertions left the set. Note the second one's direction: spo beat
  cot under the *stricter* rule channel — withdrawing it is a correctness
  decision, not a cover-up.

Both same-channel inversions were adjudicated to the same resolution: re-freeze
the assertion to the true measured order and say so in the docs. The 0.2.0a1
frozen baseline shipped with this release carries per-tag orders and tie groups
over all six datasets, pins the scoring channel of every method × dataset
(cell-level channel signatures), and re-checks 6/6 PASS against itself. A cell
of the old published order that does not survive re-baselining is a measurement
result, not a regression to explain away — this section states the new order as
measured.

## 5. Columns not on this board (pending)

The 0.2.0a1 board covers all six open-weight model columns. One column group
stays deliberately absent rather than carried over from another engine:

- **q38b** — the legacy tag label for **Qwen3.8-27B** (the tag reads like
  "3.8B"; the model is 27B, a public open-weight checkpoint). Qwen3.8 shares
  the `qwen3_5` architecture family, so its profile/thinking contract is
  inherited verbatim from the Qwen cells.

A column header on this page always means a current-engine measurement: q4b and
the InternVL columns were measured on the current engine for this board rather
than imported from an earlier serving path, and before this board closed their
cells were absent — never carried — from the published tables. Re-running q38b
is tracked as the next board extension; until then, the size-sweep claims of B
rest on the six published columns alone (two model families, 2B → 9B / 8B).
