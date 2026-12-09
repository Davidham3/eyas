# Results: the 0.2.0a1 release board

The complete published result set of the 0.2.0a1 board: **6 model tags × 6 datasets
× 8 methods × 3 seeds = 864 cells**, one run family (`m4rb2`, board tag `r12`;
the single cell `q2b/cub/s44/spo` replayed once under tag `r12b` after the
pre-publication sentinel flagged its champion candidate — the replay passed the
same per-cell checks). Every cell is unique, fresh within its batch window and
free of sentinel signatures — 864/864 green at board close (2026-12-09). Every
number on this page is machine-generated from the run directories by
`scripts/aggregate_bench_results.py`; the engine is the pinned 0.2.0a1 wheel
installed inside the run containers, and the wheel checksum, config digests and
batch timestamps ship as the release's provenance artifacts.

The protocol (dataset construction, spec, execution, reproduction commands) is
[the bench benchmark doc](08-bench-benchmark.md); the per-method paper-conformance
record with every registered deviation is
[baseline fidelity](baselines-fidelity.md). This page publishes results only.

## How to read these tables

- Primary metric per dataset: `accuracy` for pets / cub / textvqa / nextqa /
  gsm8k, `field_acc` for sroie. Every cell is the mean ± population σ over the
  fixed seeds 42/43/44 (n = 3); **Δ (pp) is against the `raw` cell of the same
  model column and seed set**, never across columns.
- `pf X% → parsed Y%`: the cell's mean parse-fail rate under the strict matcher,
  and the accuracy restricted to parseable answers (`parsed = accuracy / (1 −
  parse_fail)` per seed, then averaged). Protocol accuracy charges unparseable
  predictions as wrong, so cells that differ in format compliance are not
  comparable on accuracy alone.
- The cost line (`req … (judge …) tok in/out`) bills the optimization loop only;
  the shared final test pass is accounted separately. A `[cost n=k]` mark means
  the cost line averages the `k` of 3 seeds whose loop actually billed (a seed
  fully served by the run-dir record store on its final pass contributes its
  accuracy but not a zero bill). Accuracy cells are always full n = 3,
  including on `[cost n=k]` rows.

## Headline (raw → best optimized)

| dataset | q2b | q4b | q9b | ivl2b | ivl4b | ivl8b |
| --- | --- | --- | --- | --- | --- | --- |
| pets | 81.4 → **85.8** (evoprompt) | 83.3 → **83.5** (evoprompt) | 86.3 → **87.6** (evoprompt) | 47.1 → **49.1** (opro) | 51.4 → **55.9** (evoprompt) | 53.8 → **58.2** (evoprompt) |
| cub | 37.2 → **40.7** (evoprompt) | 38.3 → **38.5** (opro) | 50.7 → **51.9** (evoprompt) | 22.3 → **31.1** (cot) | 27.1 → **33.8** (evoprompt) | 34.4 → **37.1** (cot) |
| sroie | 81.5 → **82.4** (evoprompt) | 88.5 → **88.4** (saturated) | 81.4 → **88.6** (opro) | 78.9 → **80.6** (opro) | 83.6 → **86.4** (evoprompt) | 80.3 → **82.6** (cot) |
| textvqa | 78.7 → **78.9** (ape) | 79.3 → **83.9** (evoprompt) | 77.5 → **86.6** (evoprompt) | 75.7 → **76.2** (evoprompt) | 69.3 → **76.0** (evoprompt) | 76.8 → **80.2** (evoprompt) |
| nextqa | 66.8 → **69.1** (protegi) | 64.4 → **82.4** (ape) | 84.7 → **85.1** (evoprompt) | 70.4 → **70.5** (hill_climb) | 74.7 → **78.0** (evoprompt) | 82.0 → **82.7** (opro) |
| gsm8k | 80.4 → **81.6** (hill_climb) | 93.1 → **93.6** (evoprompt) | 95.1 → **94.9** (saturated) | 83.7 → **84.9** (evoprompt) | 92.7 → **94.1** (protegi) | 94.8 → **96.3** (evoprompt) |

A cell marked *saturated* is one where no optimized prompt beats the raw anchor
at all: the checkpoint, not the optimizer, owns that score, and it should not be
quoted as a method result. Reading discipline for the whole page: adjacent gaps
under ≈1 pp are ties (§[F2](#f2-ranking-acceptance-methodology)), and per
footnote [F1](#f1-two-scoring-channels-rule-vs-judge) the pets / cub / nextqa
accuracies of six of the eight methods come from the judge channel.

## Full effect tables (six datasets)

Each table: one dataset, six model columns, all eight methods; Δ columns against
the `raw` row of the same model.

### bench pets (accuracy)

| method | q2b accuracy | q4b accuracy | q9b accuracy | ivl2b accuracy | ivl4b accuracy | ivl8b accuracy | Δ q2b (pp) | Δ q4b (pp) | Δ q9b (pp) | Δ ivl2b (pp) | Δ ivl4b (pp) | Δ ivl8b (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 81.4% ±0.4% (n=3)<br>req 296 (judge 0) tok 90412/44217 | 83.3% ±0.1% (n=3)<br>req 296 (judge 0) tok 90412/61485 | 86.3% ±0.5% (n=3)<br>req 296 (judge 0) tok 90412/75640 | 47.1% ±0.3% (n=3)<br>req 296 (judge 0) tok 772448/15456 | 51.4% ±0.2% (n=3)<br>req 296 (judge 0) tok 772448/5240 | 53.8% ±0.1% (n=3)<br>req 296 (judge 0) tok 772448/23564 |  |  |  |  |  |  |
| cot | 79.2% ±0.2% (n=3)<br>req 592 (judge 296) tok 264516/83603 | 81.4% ±0.3% (n=3)<br>req 592 (judge 296) tok 301935/269746 | 84.3% ±0.6% (n=3)<br>req 592 (judge 296) tok 285303/245056 | 43.6% ±0.2% (n=3)<br>req 592 (judge 296) tok 963285/104043 | 49.3% ±0.6% (n=3)<br>req 592 (judge 296) tok 907323/47573 | 48.8% ±0.3% (n=3)<br>req 592 (judge 296) tok 924262/64356 | -2.3 | -2.0 | -2.1 | -3.5 | -2.0 | -5.0 |
| evoprompt | 85.8% ±0.1% (n=3)<br>req 18549 (judge 9275) tok 8042957/2302251 | 83.5% ±0.1% (n=3)<br>req 6315 (judge 3157) tok 2700925/2268365 | 87.6% ±1.0% (n=3)<br>req 5920 (judge 2960) tok 2501785/2074135 | 48.5% ±0.7% (n=3)<br>req 23285 (judge 11643) tok 34903455/932486 | 55.9% ±0.7% (n=3)<br>req 14011 (judge 7005) tok 20616783/216188 | 58.2% ±0.1% (n=3)<br>req 8288 (judge 4144) tok 12319382/251705 | +4.4 | +0.2 | +1.3 | +1.4 | +4.5 | +4.4 |
| hill_climb | 81.7% ±0.1% (n=3)<br>req 5328 (judge 2664) tok 1873247/530809 | 82.3% ±1.9% (n=3)<br>req 5328 (judge 2664) tok 2106965/4660750 | 86.4% ±0.4% (n=3)<br>req 6512 (judge 3256) tok 2592332/3885532 | 47.6% ±0.0% (n=3)<br>req 6117 (judge 3059) tok 9110273/552096 | 54.1% ±0.3% (n=3)<br>req 5328 (judge 2664) tok 7648985/186818 | 54.4% ±0.2% (n=3)<br>req 5328 (judge 2664) tok 7723764/273417 | +0.3 | -1.1 | +0.1 | +0.5 | +2.7 | +0.5 |
| opro | 82.3% ±2.2% (n=3)<br>req 8683 (judge 4341) tok 3711544/874059 | 81.8% ±0.1% (n=3)<br>req 9472 (judge 4736) tok 4194400/4245509 | 86.2% ±0.3% (n=3)<br>req 9669 (judge 4835) tok 4668981/4005410 | 49.1% ±0.7% (n=3)<br>req 9867 (judge 4933) tok 14993805/528142 | 52.6% ±0.4% (n=3)<br>req 5328 (judge 2664) tok 7846677/59783 | 54.3% ±0.1% (n=3)<br>req 592 (judge 296) tok 874787/11548 | +0.9 | -1.5 | -0.1 | +2.0 | +1.2 | +0.5 |
| protegi | 80.9% ±0.2% (n=3)<br>req 811 (judge 405) tok 286447/88749 | 83.1% ±0.3% (n=3)<br>req 1173 (judge 587) tok 550254/625670 | 83.5% ±2.5% (n=3)<br>req 1344 (judge 672) tok 707142/795728 | 46.6% ±1.6% (n=3)<br>req 2368 (judge 1184) tok 3350184/122946 | 53.8% ±1.8% (n=3)<br>req 2368 (judge 1184) tok 3292322/47085 | 53.1% ±3.1% (n=3)<br>req 2368 (judge 1184) tok 3395451/156526 | -0.5 | -0.3 | -2.8 | -0.5 | +2.4 | -0.8 |
| spo | 74.4% ±9.1% (n=3)<br>req 840 (judge 0) tok 465708/87480 [cost n=2] | 81.6% ±1.1% (n=3)<br>req 704 (judge 0) tok 345870/67165 | 84.8% ±0.4% (n=3)<br>req 843 (judge 0) tok 509792/111230 | 43.5% ±8.0% (n=3)<br>pf 13.1% → parsed 49.6%<br>req 891 (judge 0) tok 2434875/38690 | 52.3% ±0.2% (n=3)<br>req 704 (judge 0) tok 1854272/21460 | 54.9% ±0.5% (n=3)<br>req 779 (judge 0) tok 2055456/81949 | -7.0 | -1.7 | -1.5 | -3.6 | +0.9 | +1.1 |
| ape | 80.5% ±0.8% (n=3)<br>req 1184 (judge 592) tok 473339/110984 | 81.6% ±1.8% (n=3)<br>req 2368 (judge 1184) tok 992363/974985 | 87.1% ±0.3% (n=3)<br>req 1776 (judge 888) tok 773032/664668 | 48.0% ±0.9% (n=3)<br>req 1579 (judge 789) tok 2340921/53952 | 52.7% ±0.6% (n=3)<br>req 2368 (judge 1184) tok 3460175/26789 | 53.6% ±0.7% (n=3)<br>req 1973 (judge 987) tok 2912248/42564 | -0.9 | -1.7 | +0.7 | +0.9 | +1.3 | -0.2 |

### bench cub (accuracy)

| method | q2b accuracy | q4b accuracy | q9b accuracy | ivl2b accuracy | ivl4b accuracy | ivl8b accuracy | Δ q2b (pp) | Δ q4b (pp) | Δ q9b (pp) | Δ ivl2b (pp) | Δ ivl4b (pp) | Δ ivl8b (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 37.2% ±0.4% (n=3)<br>req 261 (judge 0) tok 64061/47552 | 38.3% ±0.2% (n=3)<br>req 261 (judge 0) tok 64061/60025 | 50.7% ±0.2% (n=3)<br>req 261 (judge 0) tok 64061/76446 | 22.3% ±0.2% (n=3)<br>pf 15.1% → parsed 26.3%<br>req 261 (judge 0) tok 602994/28896 | 27.1% ±0.2% (n=3)<br>pf 8.0% → parsed 29.4%<br>req 261 (judge 0) tok 602994/7275 | 34.4% ±0.2% (n=3)<br>req 261 (judge 0) tok 602994/25998 |  |  |  |  |  |  |
| cot | 35.8% ±0.7% (n=3)<br>req 522 (judge 261) tok 202055/93416 | 36.6% ±0.3% (n=3)<br>req 522 (judge 261) tok 211522/245401 | 48.9% ±0.9% (n=3)<br>req 522 (judge 261) tok 216109/247655 | 31.1% ±0.2% (n=3)<br>req 522 (judge 261) tok 718156/73719 | 29.1% ±0.2% (n=3)<br>req 522 (judge 261) tok 706816/62403 | 37.1% ±0.5% (n=3)<br>req 522 (judge 261) tok 715665/71247 | -1.3 | -1.7 | -1.9 | +8.8 | +2.0 | +2.7 |
| evoprompt | 40.7% ±0.1% (n=3)<br>req 16704 (judge 8352) tok 6189679/2660110 | 38.4% ±1.3% (n=3)<br>req 5916 (judge 2958) tok 2164659/2332226 | 51.9% ±1.0% (n=3)<br>req 5220 (judge 2610) tok 1939791/2064172 | 28.4% ±0.5% (n=3)<br>req 20184 (judge 10092) tok 27058223/1924639 | 33.8% ±0.9% (n=3)<br>req 9222 (judge 4611) tok 11697064/281874 | 36.4% ±0.4% (n=3)<br>req 5568 (judge 2784) tok 7149880/279793 | +3.5 | +0.1 | +1.1 | +6.1 | +6.8 | +2.0 |
| hill_climb | 34.3% ±1.5% (n=3)<br>req 5394 (judge 2697) tok 1585105/564743 | 38.0% ±0.1% (n=3)<br>req 5394 (judge 2697) tok 1766683/4624784 | 46.2% ±1.5% (n=3)<br>req 5742 (judge 2871) tok 2090439/3288864 | 29.6% ±0.5% (n=3)<br>req 5394 (judge 2697) tok 7208245/658899 | 31.0% ±0.3% (n=3)<br>req 4698 (judge 2349) tok 5923021/208824 | 35.1% ±0.4% (n=3)<br>req 6438 (judge 3219) tok 8301938/480723 | -2.9 | -0.3 | -4.5 | +7.3 | +4.0 | +0.7 |
| opro | 37.0% ±0.7% (n=3)<br>req 6090 (judge 3045) tok 2132686/723155 | 38.5% ±1.4% (n=3)<br>req 8352 (judge 4176) tok 3171221/3416935 | 48.5% ±0.7% (n=3)<br>req 8874 (judge 4437) tok 3757856/3986842 | 29.2% ±0.4% (n=3)<br>req 8700 (judge 4350) tok 11513478/667027 | 32.2% ±0.7% (n=3)<br>req 6264 (judge 3132) tok 7847884/68271 | 35.8% ±0.4% (n=3)<br>req 522 (judge 261) tok 676033/42031 | -0.2 | +0.2 | -2.2 | +6.9 | +5.2 | +1.5 |
| protegi | 36.7% ±1.0% (n=3)<br>req 427 (judge 213) tok 179458/83047 | 36.4% ±0.8% (n=3)<br>req 981 (judge 491) tok 370269/427906 | 47.6% ±1.4% (n=3)<br>req 2368 (judge 1184) tok 1160182/1312473 | 30.1% ±1.1% (n=3)<br>req 2368 (judge 1184) tok 3125800/222160 | 31.9% ±0.6% (n=3)<br>req 2368 (judge 1184) tok 3088263/146701 | 36.1% ±0.2% (n=3)<br>req 2368 (judge 1184) tok 3055895/135033 | -0.4 | -1.9 | -3.1 | +7.9 | +4.8 | +1.8 |
| spo | 34.9% ±0.8% (n=3)<br>req 526 (judge 0) tok 226094/79969 | 38.0% ±0.4% (n=3)<br>req 423 (judge 0) tok 157630/62341 | 49.6% ±1.8% (n=3)<br>req 858 (judge 0) tok 471395/160130 | 24.3% ±0.7% (n=3)<br>pf 12.3% → parsed 27.7%<br>req 847 (judge 0) tok 2065407/67755 | 29.8% ±0.2% (n=3)<br>pf 5.1% → parsed 31.4%<br>req 602 (judge 0) tok 1406758/17017 | 35.8% ±2.0% (n=3)<br>req 835 (judge 0) tok 1970998/91880 | -2.2 | -0.3 | -1.1 | +2.0 | +2.7 | +1.5 |
| ape | 39.0% ±1.5% (n=3)<br>req 1392 (judge 696) tok 444803/155728 | 37.4% ±1.8% (n=3)<br>req 2610 (judge 1305) tok 941735/974707 | 51.3% ±0.1% (n=3)<br>req 1218 (judge 609) tok 452166/476143 | 26.9% ±0.7% (n=3)<br>req 1566 (judge 783) tok 2010998/86273 | 32.9% ±0.7% (n=3)<br>req 2262 (judge 1131) tok 2822604/36237 | 37.0% ±1.4% (n=3)<br>req 1740 (judge 870) tok 2214586/53892 | +1.9 | -1.0 | +0.6 | +4.7 | +5.8 | +2.6 |

### bench sroie (field_acc)

| method | q2b field_acc | q4b field_acc | q9b field_acc | ivl2b field_acc | ivl4b field_acc | ivl8b field_acc | Δ q2b (pp) | Δ q4b (pp) | Δ q9b (pp) | Δ ivl2b (pp) | Δ ivl4b (pp) | Δ ivl8b (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 81.5% ±0.0% (n=3)<br>req 248 (judge 0) tok 354210/24831 | 88.5% ±0.1% (n=3)<br>req 248 (judge 0) tok 354210/24954 | 81.4% ±0.1% (n=3)<br>req 248 (judge 0) tok 354210/25576 | 78.9% ±0.2% (n=3)<br>req 248 (judge 0) tok 540736/24698 | 83.6% ±0.1% (n=3)<br>req 248 (judge 0) tok 540736/24078 | 80.3% ±0.1% (n=3)<br>req 248 (judge 0) tok 540736/24474 |  |  |  |  |  |  |
| cot | 73.8% ±0.3% (n=3)<br>pf 6.7% → parsed 79.1%<br>req 248 (judge 0) tok 363634/87290 | 68.1% ±0.7% (n=3)<br>pf 21.1% → parsed 86.3%<br>req 248 (judge 0) tok 363634/104809 | 88.0% ±0.2% (n=3)<br>req 248 (judge 0) tok 363634/63844 | 64.6% ±0.4% (n=3)<br>pf 7.5% → parsed 69.9%<br>req 248 (judge 0) tok 550408/68375 | 84.4% ±0.2% (n=3)<br>req 248 (judge 0) tok 550408/100208 | 82.6% ±0.1% (n=3)<br>req 248 (judge 0) tok 550408/125221 | -7.7 | -20.3 | +6.6 | -14.2 | +0.8 | +2.3 |
| evoprompt | 82.4% ±0.4% (n=3)<br>req 7771 (judge 0) tok 11198441/819296 | 88.4% ±0.0% (n=3)<br>req 3968 (judge 0) tok 5704891/409663 | 87.7% ±0.0% (n=3)<br>req 2480 (judge 0) tok 3547308/260732 | 79.9% ±0.2% (n=3)<br>req 9341 (judge 0) tok 20501973/954025 | 86.4% ±0.2% (n=3)<br>req 3472 (judge 0) tok 7592211/347957 | 81.3% ±0.1% (n=3)<br>req 2645 (judge 0) tok 5777275/268293 | +0.9 | -0.1 | +6.3 | +1.0 | +2.9 | +1.0 |
| hill_climb | 82.2% ±0.2% (n=3)<br>req 2728 (judge 0) tok 3930038/273808 | 88.4% ±0.1% (n=3)<br>req 2563 (judge 0) tok 3689930/235534 | 88.5% ±0.1% (n=3)<br>req 2728 (judge 0) tok 3930038/247824 | 79.4% ±0.3% (n=3)<br>req 2728 (judge 0) tok 5981824/460823 | 85.3% ±0.3% (n=3)<br>req 2728 (judge 0) tok 5979840/224946 | 81.4% ±0.1% (n=3)<br>req 2893 (judge 0) tok 6343307/437033 | +0.7 | -0.1 | +7.1 | +0.5 | +1.8 | +1.2 |
| opro | 82.2% ±0.8% (n=3)<br>req 2976 (judge 0) tok 4325416/422868 | 87.9% ±0.1% (n=3)<br>req 3803 (judge 0) tok 5513060/384382 | 88.6% ±0.2% (n=3)<br>req 4133 (judge 0) tok 5974593/428430 | 80.6% ±1.5% (n=3)<br>req 3803 (judge 0) tok 8312779/381552 | 84.7% ±0.5% (n=3)<br>req 2976 (judge 0) tok 6485112/292280 | 80.3% ±0.1% (n=3)<br>req 248 (judge 0) tok 540736/24463 | +0.7 | -0.6 | +7.2 | +1.7 | +1.2 | +0.1 |
| protegi | 77.1% ±2.9% (n=3)<br>req 393 (judge 0) tok 563092/37919 | 88.2% ±0.0% (n=3)<br>req 589 (judge 0) tok 842695/61818 | 86.8% ±0.3% (n=3)<br>req 961 (judge 0) tok 1387906/97329 | 79.5% ±1.5% (n=3)<br>req 1147 (judge 0) tok 2499123/134680 | 84.7% ±2.3% (n=3)<br>req 1147 (judge 0) tok 2513146/153421 | 80.5% ±1.8% (n=3)<br>req 1147 (judge 0) tok 2518312/118167 | -4.4 | -0.2 | +5.4 | +0.6 | +1.2 | +0.3 |
| spo | 80.6% ±0.0% (n=3)<br>req 472 (judge 0) tok 706298/61059 | 87.9% ±0.2% (n=3)<br>req 741 (judge 0) tok 1231395/68183 | 86.2% ±0.5% (n=3)<br>req 725 (judge 0) tok 1223598/66352 | 77.9% ±1.2% (n=3)<br>req 667 (judge 0) tok 1473488/78030 | 85.7% ±0.5% (n=3)<br>req 699 (judge 0) tok 1539581/67783 | 79.7% ±0.7% (n=3)<br>req 792 (judge 0) tok 1741870/85545 | -0.9 | -0.5 | +4.8 | -1.0 | +2.2 | -0.6 |
| ape | 81.6% ±0.2% (n=3)<br>req 579 (judge 0) tok 827813/56970 | 88.3% ±0.2% (n=3)<br>req 1075 (judge 0) tok 1538299/113179 | 86.9% ±0.8% (n=3)<br>req 1075 (judge 0) tok 1539043/112706 | 78.7% ±0.2% (n=3)<br>req 909 (judge 0) tok 2015352/103500 | 85.6% ±1.0% (n=3)<br>req 1075 (judge 0) tok 2355755/103107 | 80.4% ±0.2% (n=3)<br>req 992 (judge 0) tok 2168979/97751 | +0.1 | -0.2 | +5.5 | -0.1 | +2.0 | +0.1 |

### bench textvqa (accuracy)

| method | q2b accuracy | q4b accuracy | q9b accuracy | ivl2b accuracy | ivl4b accuracy | ivl8b accuracy | Δ q2b (pp) | Δ q4b (pp) | Δ q9b (pp) | Δ ivl2b (pp) | Δ ivl4b (pp) | Δ ivl8b (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 78.7% ±0.1% (n=3)<br>req 248 (judge 0) tok 196942/878 | 79.3% ±0.2% (n=3)<br>req 248 (judge 0) tok 196942/956 | 77.5% ±0.1% (n=3)<br>req 248 (judge 0) tok 196942/964 | 75.7% ±0.0% (n=3)<br>req 248 (judge 0) tok 653302/1000 | 69.3% ±0.2% (n=3)<br>req 248 (judge 0) tok 653302/1057 | 76.8% ±0.2% (n=3)<br>req 248 (judge 0) tok 653302/933 |  |  |  |  |  |  |
| cot | 72.0% ±0.2% (n=3)<br>req 248 (judge 0) tok 201902/1525 | 68.8% ±0.2% (n=3)<br>req 248 (judge 0) tok 201902/2811 | 36.9% ±0.2% (n=3)<br>req 248 (judge 0) tok 201902/5782 | 66.0% ±0.3% (n=3)<br>req 248 (judge 0) tok 658262/3295 | 56.8% ±0.2% (n=3)<br>req 248 (judge 0) tok 658262/8791 | 68.5% ±0.2% (n=3)<br>req 248 (judge 0) tok 658262/6674 | -6.7 | -10.6 | -40.6 | -9.7 | -12.5 | -8.3 |
| evoprompt | 77.0% ±0.6% (n=3)<br>req 8680 (judge 0) tok 6928682/68364 | 83.9% ±0.1% (n=3)<br>req 2811 (judge 0) tok 2230191/11585 | 86.6% ±0.1% (n=3)<br>req 2480 (judge 0) tok 1966692/10020 | 76.2% ±0.5% (n=3)<br>req 9920 (judge 0) tok 26145224/65176 | 76.0% ±1.4% (n=3)<br>req 4216 (judge 0) tok 11099769/31071 | 80.2% ±0.1% (n=3)<br>req 2728 (judge 0) tok 7183181/11754 | -1.6 | +4.6 | +9.1 | +0.4 | +6.6 | +3.4 |
| hill_climb | 78.7% ±0.0% (n=3)<br>req 2232 (judge 0) tok 1795294/7776 | 79.0% ±0.2% (n=3)<br>req 2232 (judge 0) tok 1796286/8393 | 77.4% ±0.2% (n=3)<br>req 2232 (judge 0) tok 1795294/9310 | 73.2% ±0.1% (n=3)<br>req 2728 (judge 0) tok 7220050/13065 | 68.9% ±0.0% (n=3)<br>req 1736 (judge 0) tok 4587994/13039 | 78.7% ±0.2% (n=3)<br>req 2232 (judge 0) tok 5904518/13374 | +0.0 | -0.3 | -0.1 | -2.5 | -0.4 | +1.9 |
| opro | 78.4% ±0.3% (n=3)<br>req 2976 (judge 0) tok 2395957/33778 | 80.6% ±2.0% (n=3)<br>req 3968 (judge 0) tok 3167605/17478 | 81.7% ±1.6% (n=3)<br>req 4216 (judge 0) tok 3350329/20164 | 74.1% ±1.5% (n=3)<br>req 3885 (judge 0) tok 10221425/216313 | 75.1% ±0.9% (n=3)<br>req 3637 (judge 0) tok 9554483/30499 | 76.7% ±0.2% (n=3)<br>req 331 (judge 0) tok 870739/1865 | -0.3 | +1.3 | +4.2 | -1.6 | +5.7 | -0.1 |
| protegi | 78.8% ±0.1% (n=3)<br>req 382 (judge 0) tok 306604/3674 | 79.9% ±0.8% (n=3)<br>req 754 (judge 0) tok 628369/3837 | 78.7% ±3.6% (n=3)<br>req 1147 (judge 0) tok 939529/26363 | 72.3% ±1.4% (n=3)<br>req 1137 (judge 0) tok 2981897/26733 | 71.5% ±3.4% (n=3)<br>req 1147 (judge 0) tok 3004737/23839 | 76.7% ±1.8% (n=3)<br>req 1147 (judge 0) tok 3008105/9806 | +0.2 | +0.6 | +1.2 | -3.4 | +2.2 | -0.1 |
| spo | 75.6% ±1.4% (n=3)<br>req 637 (judge 0) tok 598824/15934 | 81.8% ±3.0% (n=3)<br>req 621 (judge 0) tok 552899/9799 | 82.9% ±0.9% (n=3)<br>req 843 (judge 0) tok 823358/3968 | 75.6% ±0.3% (n=3)<br>req 746 (judge 0) tok 2026698/4185 | 71.3% ±0.5% (n=3)<br>req 656 (judge 0) tok 1731579/5320 | 75.2% ±2.4% (n=3)<br>req 699 (judge 0) tok 1845050/3485 | -3.1 | +2.5 | +5.4 | -0.2 | +2.0 | -1.6 |
| ape | 78.9% ±0.3% (n=3)<br>req 496 (judge 0) tok 399175/22597 | 80.3% ±1.2% (n=3)<br>req 992 (judge 0) tok 789587/40178 | 77.4% ±0.4% (n=3)<br>req 661 (judge 0) tok 527411/39935 | 75.6% ±0.2% (n=3)<br>req 992 (judge 0) tok 2622632/38922 | 69.2% ±0.0% (n=3)<br>req 1157 (judge 0) tok 3048412/21905 | 76.9% ±0.0% (n=3)<br>req 1240 (judge 0) tok 3274281/40489 | +0.2 | +1.0 | -0.1 | -0.1 | -0.1 | +0.1 |

### bench nextqa (accuracy)

| method | q2b accuracy | q4b accuracy | q9b accuracy | ivl2b accuracy | ivl4b accuracy | ivl8b accuracy | Δ q2b (pp) | Δ q4b (pp) | Δ q9b (pp) | Δ ivl2b (pp) | Δ ivl4b (pp) | Δ ivl8b (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 66.8% ±0.3% (n=3)<br>req 248 (judge 0) tok 2107162/1049 | 64.4% ±1.1% (n=3)<br>pf 16.9% → parsed 77.5%<br>req 248 (judge 0) tok 2107162/7884 | 84.7% ±0.2% (n=3)<br>req 248 (judge 0) tok 2107162/1022 | 70.4% ±0.0% (n=3)<br>req 248 (judge 0) tok 2099306/3161 | 74.7% ±0.2% (n=3)<br>req 248 (judge 0) tok 2099306/2309 | 82.0% ±0.0% (n=3)<br>req 248 (judge 0) tok 2099306/1984 |  |  |  |  |  |  |
| cot | 65.1% ±0.2% (n=3)<br>req 496 (judge 248) tok 2159520/14571 | 78.7% ±0.7% (n=3)<br>req 496 (judge 248) tok 2182149/148004 | 82.3% ±0.8% (n=3)<br>req 496 (judge 248) tok 2163837/129797 | 64.0% ±0.3% (n=3)<br>req 496 (judge 248) tok 2157017/26079 | 70.1% ±1.3% (n=3)<br>req 496 (judge 248) tok 2172831/38887 | 74.1% ±0.7% (n=3)<br>req 496 (judge 248) tok 2179252/45294 | -1.7 | +14.3 | -2.4 | -6.4 | -4.5 | -7.9 |
| evoprompt | 65.9% ±1.9% (n=3)<br>req 14549 (judge 7275) tok 63121938/101810 | 82.1% ±0.5% (n=3)<br>req 5621 (judge 2811) tok 24364062/1469076 | 85.1% ±0.4% (n=3)<br>req 4960 (judge 2480) tok 21454831/856598 | 68.5% ±1.6% (n=3)<br>req 19675 (judge 9837) tok 85214558/410418 | 78.0% ±0.0% (n=3)<br>req 9259 (judge 4629) tok 39926019/63334 | 81.6% ±0.6% (n=3)<br>req 5952 (judge 2976) tok 25648414/36721 | -0.9 | +17.7 | +0.4 | -1.9 | +3.3 | -0.4 |
| hill_climb | 65.7% ±3.5% (n=3)<br>req 4299 (judge 2149) tok 18545238/35062 | 78.9% ±1.5% (n=3)<br>req 4464 (judge 2232) tok 19301217/2318909 | 84.7% ±0.2% (n=3)<br>req 4464 (judge 2232) tok 19271044/2644800 | 70.5% ±0.5% (n=3)<br>req 4464 (judge 2232) tok 19239784/149692 | 72.8% ±0.3% (n=3)<br>req 4464 (judge 2232) tok 19301739/169593 | 82.0% ±0.0% (n=3)<br>req 5125 (judge 2563) tok 22216027/273433 | -1.1 | +14.5 | +0.0 | +0.1 | -1.9 | +0.0 |
| opro | 68.1% ±2.3% (n=3)<br>req 6117 (judge 3059) tok 26584420/27969 | 80.1% ±1.8% (n=3)<br>req 8432 (judge 4216) tok 36654424/3228137 | 84.3% ±1.5% (n=3)<br>req 7275 (judge 3637) tok 31534146/1339579 | 64.9% ±2.2% (n=3)<br>req 8432 (judge 4216) tok 36450938/159419 | 74.8% ±0.0% (n=3)<br>req 3472 (judge 1736) tok 14961574/31022 | 82.7% ±1.0% (n=3)<br>req 661 (judge 331) tok 2848100/3640 | +1.3 | +15.7 | -0.4 | -5.5 | +0.1 | +0.7 |
| protegi | 69.1% ±1.6% (n=3)<br>req 930 (judge 465) tok 4046955/4208 | 78.5% ±1.0% (n=3)<br>req 744 (judge 372) tok 3242928/218687 | 84.1% ±0.5% (n=3)<br>req 1137 (judge 568) tok 4960582/233759 | 69.3% ±1.5% (n=3)<br>req 2087 (judge 1044) tok 9053260/96456 | 73.5% ±1.9% (n=3)<br>req 2294 (judge 1147) tok 9866355/18363 | 81.5% ±0.2% (n=3)<br>req 2294 (judge 1147) tok 9852339/16562 | +2.3 | +14.1 | -0.5 | -1.1 | -1.2 | -0.5 |
| spo | 57.1% ±0.2% (n=3)<br>pf 18.9% → parsed 70.4%<br>req 248 (judge 0) tok 2106666/1980 [cost n=2] | 82.0% ±0.0% (n=3)<br>req 445 (judge 0) tok 3842487/12728 | 83.3% ±2.4% (n=3)<br>req 683 (judge 0) tok 5939972/9223 | 62.5% ±1.9% (n=3)<br>pf 9.1% → parsed 68.8%<br>req 589 (judge 0) tok 5020919/22427 | 72.4% ±3.7% (n=3)<br>req 435 (judge 0) tok 3688534/3129 | 79.7% ±1.5% (n=3)<br>req 806 (judge 0) tok 6837705/6177 | -9.7 | +17.6 | -1.3 | -7.9 | -2.3 | -2.3 |
| ape | 66.9% ±0.5% (n=3)<br>req 1157 (judge 579) tok 5022971/9501 | 82.4% ±1.2% (n=3)<br>req 2315 (judge 1157) tok 10078019/679395 | 84.4% ±0.0% (n=3)<br>req 1819 (judge 909) tok 7879700/336057 | 65.5% ±1.2% (n=3)<br>req 1157 (judge 579) tok 4998709/19639 | 77.2% ±0.6% (n=3)<br>req 2149 (judge 1075) tok 9285957/24937 | 82.0% ±0.9% (n=3)<br>req 2149 (judge 1075) tok 9283990/17249 | +0.1 | +18.0 | -0.3 | -4.9 | +2.5 | +0.0 |

### bench gsm8k (accuracy)

| method | q2b accuracy | q4b accuracy | q9b accuracy | ivl2b accuracy | ivl4b accuracy | ivl8b accuracy | Δ q2b (pp) | Δ q4b (pp) | Δ q9b (pp) | Δ ivl2b (pp) | Δ ivl4b (pp) | Δ ivl8b (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 80.4% ±1.0% (n=3)<br>req 248 (judge 0) tok 25697/98305 | 93.1% ±0.4% (n=3)<br>req 248 (judge 0) tok 25697/81063 | 95.1% ±0.7% (n=3)<br>req 248 (judge 0) tok 25697/91567 | 83.7% ±0.8% (n=3)<br>req 248 (judge 0) tok 24228/54472 | 92.7% ±0.4% (n=3)<br>req 248 (judge 0) tok 24228/70123 | 94.8% ±0.3% (n=3)<br>req 248 (judge 0) tok 24228/73517 |  |  |  |  |  |  |
| cot | 79.6% ±1.2% (n=3)<br>req 248 (judge 0) tok 29665/77556 | 92.3% ±0.7% (n=3)<br>req 248 (judge 0) tok 29665/79707 | 94.8% ±0.3% (n=3)<br>req 248 (judge 0) tok 29665/86474 | 79.6% ±0.7% (n=3)<br>req 248 (judge 0) tok 27204/48765 | 92.1% ±0.2% (n=3)<br>req 248 (judge 0) tok 27204/60901 | 93.1% ±0.2% (n=3)<br>req 248 (judge 0) tok 27204/53590 | -0.8 | -0.8 | -0.3 | -4.1 | -0.5 | -1.7 |
| evoprompt | 78.5% ±2.1% (n=3)<br>req 6779 (judge 0) tok 711478/2208190 | 93.6% ±0.9% (n=3)<br>req 3059 (judge 0) tok 315938/837264 | 94.7% ±1.0% (n=3)<br>req 2480 (judge 0) tok 250274/682814 | 84.9% ±0.8% (n=3)<br>req 9424 (judge 0) tok 973240/2377378 | 91.9% ±0.4% (n=3)<br>req 4051 (judge 0) tok 391673/1126630 | 96.3% ±0.4% (n=3)<br>req 2563 (judge 0) tok 244156/730580 | -1.9 | +0.5 | -0.4 | +1.2 | -0.8 | +1.5 |
| hill_climb | 81.6% ±1.1% (n=3)<br>req 2232 (judge 0) tok 254089/901111 | 92.7% ±0.8% (n=3)<br>req 2397 (judge 0) tok 275519/774722 | 94.9% ±0.4% (n=3)<br>req 2563 (judge 0) tok 295296/917004 | 83.5% ±0.5% (n=3)<br>req 2232 (judge 0) tok 240868/525333 | 93.1% ±0.7% (n=3)<br>req 2232 (judge 0) tok 240868/602572 | 94.3% ±0.8% (n=3)<br>req 2232 (judge 0) tok 240868/618143 | +1.2 | -0.4 | -0.1 | -0.3 | +0.4 | -0.5 |
| opro | 78.1% ±1.3% (n=3)<br>req 3885 (judge 0) tok 473432/1479945 | 92.7% ±1.4% (n=3)<br>req 4133 (judge 0) tok 453331/1576304 | 94.9% ±1.5% (n=3)<br>req 4216 (judge 0) tok 449414/1353490 | 84.0% ±0.6% (n=3)<br>req 2480 (judge 0) tok 227731/587365 | 93.1% ±1.0% (n=3)<br>req 3224 (judge 0) tok 282393/850217 | 94.3% ±0.2% (n=3)<br>req 248 (judge 0) tok 24228/73494 | -2.3 | -0.4 | -0.1 | +0.3 | +0.4 | -0.5 |
| protegi | 80.7% ±1.1% (n=3)<br>req 279 (judge 0) tok 28060/86020 | 91.5% ±3.3% (n=3)<br>req 382 (judge 0) tok 42992/107613 | 93.5% ±1.0% (n=3)<br>req 300 (judge 0) tok 36420/122693 | 84.7% ±0.9% (n=3)<br>req 744 (judge 0) tok 89270/203474 | 94.1% ±0.8% (n=3)<br>req 486 (judge 0) tok 55560/144043 | 95.9% ±0.2% (n=3)<br>req 754 (judge 0) tok 87674/236130 | +0.3 | -1.6 | -1.6 | +0.9 | +1.5 | +1.1 |
| spo | 77.2% ±0.9% (n=3)<br>req 181 (judge 0) tok 16907/49260 | 92.5% ±1.0% (n=3)<br>req 363 (judge 0) tok 57094/115902 | 94.9% ±0.2% (n=3)<br>req 432 (judge 0) tok 82358/120809 | 74.8% ±0.6% (n=3)<br>req 253 (judge 0) tok 19271/60412 | 82.9% ±0.2% (n=3)<br>req 264 (judge 0) tok 19820/67694 | 84.5% ±0.2% (n=3)<br>req 264 (judge 0) tok 18399/69676 | -3.2 | -0.5 | -0.1 | -8.9 | -9.7 | -10.3 |
| ape | 79.7% ±0.7% (n=3)<br>req 827 (judge 0) tok 87558/284908 | 92.9% ±0.5% (n=3)<br>req 744 (judge 0) tok 77587/249032 | 94.0% ±0.7% (n=3)<br>req 744 (judge 0) tok 78910/258222 | 83.2% ±0.6% (n=3)<br>req 661 (judge 0) tok 64443/160082 | 92.8% ±0.6% (n=3)<br>req 579 (judge 0) tok 53804/165170 | 95.1% ±0.4% (n=3)<br>req 744 (judge 0) tok 72519/224369 | -0.7 | -0.1 | -1.1 | -0.5 | +0.1 | +0.3 |

## Comparison vs the 0.1.0 board

The frozen 0.1.0 baseline covers four datasets (pets / cub / sroie / textvqa),
so this comparison runs on those four columns; the 0.2.0a1 baseline released with
this board is re-frozen over all six datasets (see §
[F2](#f2-ranking-acceptance-methodology)). The tables below are **shift records,
not assertions**: `0.1.0 mean Δ` and `0.2.0a1 mean Δ` are each generation's mean pp
against its own raw anchor, `shift` is their difference, and `Frozen tie groups`
is the order fixed from the 0.1.0 board before this board ran. The verdict lines
quote the acceptance tool's raw output at run time, including its `FAIL` lines;
the disposition of every `FAIL` / `withdrawn` line is stated once, in §
[F2](#f2-ranking-acceptance-methodology) — nothing is hidden or re-explained
away. The frozen 0.1.0 baseline predates the channel-withdrawal policy (it
carries no channel signatures), so its withdrawals are classified against the
current channel table.

### ivl2b

| method | 0.1.0 mean Δ (pp) | 0.2.0a1 mean Δ (pp) | shift (pp) |
| --- | --- | --- | --- |
| evoprompt | +3.29 | +2.23 | -1.06 |
| opro | +3.06 | +2.24 | -0.82 |
| ape | +2.10 | +1.33 | -0.77 |
| hill_climb | +1.85 | +1.45 | -0.40 |
| protegi | +1.57 | +1.14 | -0.43 |
| spo | +0.51 | -0.69 | -1.20 |
| raw | +0.00 | +0.00 | +0.00 |
| cot | -5.02 | -4.67 | +0.35 |

Frozen tie groups: {evoprompt, opro} > {ape, hill_climb, protegi} > spo > raw > cot

**FAIL — between-group inversions:**
- raw(+0.00) outranks spo(-0.69) across frozen groups

Per-dataset mean accuracy shift (v2 − 0.1.0, recorded not asserted):

| ds | raw | cot | hill_climb | evoprompt | opro | ape | protegi | spo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pets | +0.12 | +0.60 | -0.30 | -0.75 | +0.63 | +0.03 | -0.60 | -3.54 |
| cub | -0.45 | +0.51 | -0.83 | -2.43 | +0.06 | -1.15 | +1.85 | -0.51 |
| sroie | +0.10 | +0.07 | -0.20 | -0.30 | -2.07 | -2.07 | -1.23 | -1.07 |
| textvqa | +0.40 | +0.40 | -0.09 | -0.58 | -1.73 | +0.27 | -1.56 | +0.49 |

### ivl4b

| method | 0.1.0 mean Δ (pp) | 0.2.0a1 mean Δ (pp) | shift (pp) |
| --- | --- | --- | --- |
| evoprompt | +4.01 | +5.18 | +1.18 |
| opro | +3.05 | +3.33 | +0.28 |
| ape | +2.09 | +2.25 | +0.16 |
| hill_climb | +2.05 | +2.00 | -0.05 |
| spo | +1.90 | +1.93 | +0.04 |
| protegi | +1.13 | +2.63 | +1.50 |
| raw | +0.00 | +0.00 | +0.00 |
| cot | -3.57 | -2.92 | +0.64 |

Frozen tie groups: evoprompt > opro > {ape, hill_climb, spo} > protegi > raw > cot

Cross-channel comparisons **withdrawn** — rule and judge channels measure different quantities (footnote [F1](#f1-two-scoring-channels-rule-vs-judge)); disclosure, not exemption:
- protegi(+2.63) outranks spo(+1.93) across frozen groups [withdrawn: cross-channel comparison]

**FAIL — between-group inversions:**
- protegi(+2.63) outranks hill_climb(+2.00) across frozen groups

Per-dataset mean accuracy shift (v2 − 0.1.0, recorded not asserted):

| ds | raw | cot | hill_climb | evoprompt | opro | ape | protegi | spo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pets | -0.06 | +1.02 | +0.99 | -0.90 | +1.08 | -0.24 | +0.42 | -0.21 |
| cub | -0.51 | +0.51 | -1.15 | +3.58 | +0.00 | -0.06 | -0.13 | -1.60 |
| sroie | -0.23 | -0.03 | +0.37 | +0.69 | -0.90 | +0.28 | +1.45 | +0.57 |
| textvqa | +0.00 | +0.27 | -1.20 | +0.53 | +0.13 | -0.13 | +3.47 | +0.58 |

### ivl8b

| method | 0.1.0 mean Δ (pp) | 0.2.0a1 mean Δ (pp) | shift (pp) |
| --- | --- | --- | --- |
| evoprompt | +3.07 | +2.70 | -0.36 |
| protegi | +2.01 | +0.30 | -1.71 |
| ape | +1.53 | +0.66 | -0.87 |
| hill_climb | +1.36 | +1.06 | -0.30 |
| opro | +0.95 | +0.47 | -0.48 |
| raw | +0.00 | +0.00 | +0.00 |
| spo | -0.63 | +0.08 | +0.71 |
| cot | -1.86 | -2.06 | -0.20 |

Frozen tie groups: evoprompt > {protegi, ape, hill_climb, opro} > raw > spo > cot

PASS — between-group partial order respected.

Per-dataset mean accuracy shift (v2 − 0.1.0, recorded not asserted):

| ds | raw | cot | hill_climb | evoprompt | opro | ape | protegi | spo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pets | +0.33 | +0.15 | +0.51 | +0.12 | +0.33 | -1.38 | -2.70 | +2.37 |
| cub | +0.19 | +1.40 | -2.04 | +0.89 | +2.49 | +0.06 | +0.19 | +1.53 |
| sroie | +0.43 | +0.60 | +0.10 | +0.00 | -1.43 | -1.33 | -1.07 | +0.60 |
| textvqa | +0.93 | -1.07 | +2.13 | -0.58 | -1.42 | +1.07 | -1.38 | +0.22 |

### q2b

| method | 0.1.0 mean Δ (pp) | 0.2.0a1 mean Δ (pp) | shift (pp) |
| --- | --- | --- | --- |
| evoprompt | +2.09 | +1.79 | -0.30 |
| opro | +0.82 | +0.29 | -0.53 |
| ape | +0.33 | +0.33 | +0.00 |
| protegi | +0.16 | -1.31 | -1.46 |
| raw | +0.00 | +0.00 | +0.00 |
| hill_climb | -0.27 | -0.47 | -0.20 |
| cot | -3.61 | -4.49 | -0.89 |
| spo | -5.58 | -3.32 | +2.26 |

Frozen tie groups: evoprompt > {opro, ape, protegi, raw, hill_climb} > cot > spo

Cross-channel comparisons **withdrawn** — rule and judge channels measure different quantities (footnote [F1](#f1-two-scoring-channels-rule-vs-judge)); disclosure, not exemption:
- spo(-3.32) outranks cot(-4.49) across frozen groups [withdrawn: cross-channel comparison]

PASS — between-group partial order respected.

Per-dataset mean accuracy shift (v2 − 0.1.0, recorded not asserted):

| ds | raw | cot | hill_climb | evoprompt | opro | ape | protegi | spo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pets | -0.03 | -0.12 | +0.27 | +1.74 | -1.26 | +1.08 | -1.41 | +9.85 |
| cub | +1.15 | -1.47 | +0.32 | -0.06 | -0.06 | -0.13 | +0.51 | -1.47 |
| sroie | +0.27 | -0.30 | -0.13 | -0.03 | +0.67 | +0.03 | -3.92 | +2.63 |
| textvqa | +0.49 | +0.22 | +0.62 | -0.98 | +0.40 | +0.89 | +0.84 | -0.09 |

### q4b

| method | 0.1.0 mean Δ (pp) | 0.2.0a1 mean Δ (pp) | shift (pp) |
| --- | --- | --- | --- |
| evoprompt | +1.16 | +1.18 | +0.02 |
| ape | +0.24 | -0.46 | -0.71 |
| opro | +0.05 | -0.16 | -0.21 |
| raw | +0.00 | +0.00 | +0.00 |
| hill_climb | -0.08 | -0.44 | -0.37 |
| spo | -1.10 | -0.02 | +1.08 |
| protegi | -1.11 | -0.46 | +0.65 |
| cot | -8.97 | -8.65 | +0.31 |

Frozen tie groups: evoprompt > {ape, opro, raw, hill_climb} > {spo, protegi} > cot

PASS — between-group partial order respected.

Per-dataset mean accuracy shift (v2 − 0.1.0, recorded not asserted):

| ds | raw | cot | hill_climb | evoprompt | opro | ape | protegi | spo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pets | -0.81 | +0.66 | -1.65 | -0.06 | +0.93 | -1.86 | +1.59 | +0.90 |
| cub | -0.32 | -0.00 | -0.57 | -0.26 | -0.57 | -1.92 | -0.13 | +1.47 |
| sroie | -0.03 | -0.67 | -0.10 | +0.30 | -0.23 | +0.00 | +0.03 | +0.00 |
| textvqa | +0.27 | +0.36 | -0.04 | -0.80 | -1.87 | +0.04 | +0.22 | +1.07 |

### q9b

| method | 0.1.0 mean Δ (pp) | 0.2.0a1 mean Δ (pp) | shift (pp) |
| --- | --- | --- | --- |
| evoprompt | +4.07 | +4.45 | +0.37 |
| opro | +2.17 | +2.28 | +0.11 |
| ape | +1.20 | +1.68 | +0.48 |
| protegi | +0.92 | +0.16 | -0.76 |
| hill_climb | +0.64 | +0.63 | -0.01 |
| spo | +0.39 | +1.88 | +1.49 |
| raw | +0.00 | +0.00 | +0.00 |
| cot | -10.15 | -9.48 | +0.67 |

Frozen tie groups: evoprompt > opro > {ape, protegi, hill_climb, spo, raw} > cot

PASS — between-group partial order respected.

Per-dataset mean accuracy shift (v2 − 0.1.0, recorded not asserted):

| ds | raw | cot | hill_climb | evoprompt | opro | ape | protegi | spo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pets | -0.57 | -0.60 | -0.69 | -0.54 | +0.18 | +1.26 | -3.42 | -1.32 |
| cub | +0.26 | +2.49 | +0.06 | +1.21 | +0.64 | -0.38 | +1.09 | +2.68 |
| sroie | +0.03 | +0.30 | +0.17 | +0.10 | +0.10 | +0.57 | -0.41 | +1.53 |
| textvqa | +0.31 | +0.53 | +0.44 | +0.76 | -0.44 | +0.49 | -0.27 | +3.11 |

### Card-hours in the comparison scope

Per tag × seed, four-dataset comparison scope:

| tag | seed | card-hours |
| --- | --- | --- |
| ivl2b | s42 | 3.25 |
| ivl2b | s43 | 3.28 |
| ivl2b | s44 | 3.12 |
| ivl4b | s42 | 3.53 |
| ivl4b | s43 | 3.45 |
| ivl4b | s44 | 3.47 |
| ivl8b | s42 | 5.18 |
| ivl8b | s43 | 4.96 |
| ivl8b | s44 | 5.12 |
| q2b | s42 | 1.75 |
| q2b | s43 | 1.94 |
| q2b | s44 | 1.86 |
| q4b | s42 | 7.66 |
| q4b | s43 | 8.41 |
| q4b | s44 | 9.15 |
| q9b | s42 | 9.16 |
| q9b | s43 | 9.32 |
| q9b | s44 | 9.18 |
| **total** | | **93.79** |

## Card-hours (full board)

All 18 batch containers of the board (six tags × three seeds), all six datasets:
serve wall time, deduplicated per batch — the serve lifecycle is counted once at
the maximum wall across its serve log, never summed per cell.

| batch | card-hours |
| --- | --- |
| m4rb2_q2b_s42 | 5.56 |
| m4rb2_q2b_s43 | 6.54 |
| m4rb2_q2b_s44 | 5.65 |
| m4rb2_q4b_s42 | 13.07 |
| m4rb2_q4b_s43 | 13.60 |
| m4rb2_q4b_s44 | 14.72 |
| m4rb2_q9b_s42 | 14.56 |
| m4rb2_q9b_s43 | 14.41 |
| m4rb2_q9b_s44 | 14.62 |
| m4rb2_ivl2b_s42 | 5.85 |
| m4rb2_ivl2b_s43 | 5.93 |
| m4rb2_ivl2b_s44 | 5.71 |
| m4rb2_ivl4b_s42 | 6.57 |
| m4rb2_ivl4b_s43 | 6.55 |
| m4rb2_ivl4b_s44 | 6.59 |
| m4rb2_ivl8b_s42 | 9.43 |
| m4rb2_ivl8b_s43 | 8.93 |
| m4rb2_ivl8b_s44 | 8.94 |
| **total** | **167.23** |

The board's full-scope total (167.23) and the four-dataset comparison-scope
total (93.79) are the same accounting rule applied to different dataset scopes;
do not mix them.

## Scoring-channel footnotes

### F1. Two scoring channels: rule vs judge

Final evaluation of a cell is scored by exactly one of two channels, and the
channels measure **different quantities**:

- the **rule channel** asks *did the model answer correctly, in the format the
  prompt demanded* — a correct answer the strict matcher cannot parse is scored
  wrong;
- the **judge channel** asks *is the answer correct, however it is written* —
  an LLM judge extracts the answer from free-form text first.

Two rulers, two quantities. On this board `raw` and `spo` run the rule channel
on every dataset (both methods keep the model's original answer format by
design — `spo`'s pairwise ballots even compare answers through their format
alignment), while the other six methods rewrite the output format and therefore
run the judge channel on the free-form datasets pets / cub / nextqa; on sroie /
textvqa / gsm8k every method is rule-scored (structured / numeric matching).
The channel of every method × dataset is recorded in the frozen baseline's
channel signatures and enforced by the acceptance tool (§F2): cross-channel
comparisons cannot enter an assertion.

**Is the judge the friendlier ruler?** On average yes — across the board's 324
judge-channel cells (6 methods × 3 free-form datasets × 18 model × seed
columns) the judge scores **+2.05 pp** above what the same stored answers score
under the rule matcher: pets **+0.72 pp** (n = 108, median +0.18, range
[−1.17, +14.32], 22/108 cells scored *lower* by the judge), cub **+1.30 pp**
(median +0.57, range [−0.57, +10.54], 20/108), nextqa **+4.13 pp** (median
+0.60, range [−4.80, +36.00], 18/108); 108/324 cells differ by more than 1 pp.
Per method × dataset (18 model-seed cells per row):

| dataset | method | cells | recorded (judge) | rule re-score | Δ (pp) | rule-channel parse-fail |
| --- | --- | --- | --- | --- | --- | --- |
| pets | cot | 18 | 64.41 | 64.28 | +0.13 | 0.2% |
| pets | hill_climb | 18 | 67.74 | 66.50 | +1.24 | 0.6% |
| pets | evoprompt | 18 | 69.90 | 69.82 | +0.09 | 0.7% |
| pets | opro | 18 | 67.72 | 66.15 | +1.57 | 1.6% |
| pets | ape | 18 | 67.27 | 67.04 | +0.23 | 0.7% |
| pets | protegi | 18 | 66.83 | 65.77 | +1.07 | 1.2% |
| cub | cot | 18 | 36.43 | 36.08 | +0.35 | 0.4% |
| cub | hill_climb | 18 | 35.69 | 33.42 | +2.27 | 1.6% |
| cub | evoprompt | 18 | 38.25 | 37.77 | +0.48 | 1.4% |
| cub | opro | 18 | 36.88 | 35.19 | +1.69 | 3.5% |
| cub | ape | 18 | 37.41 | 36.29 | +1.12 | 3.3% |
| cub | protegi | 18 | 36.47 | 34.59 | +1.88 | 3.4% |
| nextqa | cot | 18 | 72.38 | 63.87 | **+8.51** | 12.7% |
| nextqa | hill_climb | 18 | 75.78 | 73.47 | +2.31 | 4.1% |
| nextqa | evoprompt | 18 | 76.87 | 70.89 | +5.98 | 6.2% |
| nextqa | opro | 18 | 75.82 | 71.73 | +4.09 | 7.3% |
| nextqa | ape | 18 | 76.40 | 73.84 | +2.56 | 3.1% |
| nextqa | protegi | 18 | 76.00 | 74.64 | +1.36 | 3.4% |

The extreme cells, all on nextqa (the format-drift champion: 12.7% of `cot`'s
nextqa answers are correct-but-unparseable):

| cell | Δ (pp) | recorded | rule re-score | rule-channel parse-fail |
| --- | --- | --- | --- | --- |
| `ivl2b/nextqa/opro` | +36.00 | 0.632 | 0.272 | 60.4% |
| `q2b/nextqa/cot` | +31.60 | 0.652 | 0.336 | 46.4% |
| `ivl2b/nextqa/evoprompt` | +28.80 | 0.688 | 0.400 | 12.4% |

**This is not judge leniency.** Where both rulers can score the same sample,
every disagreement between them was attributed to one side or the other
(≈203 k samples, ≈199 k double-scorable):

| subset | samples | double-scorable | agreement | judge errors | rule errors |
| --- | --- | --- | --- | --- | --- |
| control (raw/spo, rule channel) | 44 918 | 44 064 (98.1%) | 100.00% | 2 (0.00%) | 0 (0.00%) |
| judge channel, pets | 119 880 | 118 909 (99.2%) | 99.06% | 169 (0.14%) | 953 (0.80%) |
| judge channel, cub | 56 376 | 55 107 (97.7%) | 97.79% | 432 (0.78%) | 785 (1.42%) |
| judge channel, nextqa | 27 000 | 25 345 (93.9%) | 97.61% | 241 (0.95%) | 364 (1.44%) |
| **judge channel, total** | 203 256 | 199 361 (98.1%) | **98.52%** | **842 (0.42%)** | **2 102 (1.05%)** |

The judge is the *more accurate* scorer (0.42% vs 1.05%), and the rescues it
grants (answers the matcher cannot parse but that plainly contain the gold
option, differing by hyphens, inflections or inserted words) are real. The
control arm — 68 cells that were already rule-scored (judge requests = 0),
re-scored offline from the stored raw responses with the framework's own rule
matcher — reproduced the recorded accuracies to within **0.004000** (mean
deviation 0.000118; worst cell: q4b / nextqa / raw, recorded 0.6520 vs
re-scored 0.6560 — one sample of 250), and on the double-scorable subset those
control cells agree with the judge path at 100.00% (2 of 44,064 samples
disagree).

**Zero-GPU sensitivity view.** Every cell archives the per-sample raw model
answers with its run directory, so the strict-format view of any judge-scored
column above can be re-derived completely offline — re-scoring the stored
answers with the shipped rule matcher, zero GPU, zero inference traffic. The
figures in this footnote are exactly that computation; spot re-derivations
reproduced them value-for-value. The main tables keep the configured scoring
channel; this footnote is the sensitivity disclosure, not a restatement.

### F2. Ranking acceptance methodology

The board's ordering claims are checked mechanically, and the check itself is
part of the release:

1. **Metric and anchor.** Per model tag, each method's mean Δ pp against the
   `raw` cell of the same tag and seed, averaged over seeds (four-dataset scope
   against the 0.1.0 baseline, six-dataset scope for the 0.2.0a1 baseline).
2. **Tie band.** Adjacent gaps under **0.5 pp** are ties; tie groups are the
   transitive closure of those ties in the order fixed *before* the board ran.
   The current board must respect the frozen between-group partial order;
   within-group permutations are legal. Any inversion is a failure, and the
   band is never loosened after seeing data.
3. **Same-channel constraint.** A comparison between a judge-channel cell and a
   rule-channel cell compares two different quantities (F1) and is *not a
   comparison at all* — such assertions are withdrawn from the assertion set
   and disclosed (withdrawn as invalid, not exempted). The acceptance tool
   classifies every inversion by channel before judging it.
4. **Same-channel inversions are re-frozen, not explained away.** When a clean
   same-channel inversion is measured, the assertion is re-frozen to the true
   order and the docs state the new order as a measurement — on this board:
   **ivl2b `raw` (+0.00) > `spo` (−0.69)** (both rule-scored; raw wins 10 of 18
   cells, spo 6, two ties; spo's deficit concentrates on nextqa / gsm8k and the
   outlier cell `ivl2b/pets/s44/spo` at −15.23 pp, published as measured with
   its parse-fail disclosure), and **ivl4b `protegi` (+2.63) > `hill_climb`
   (+2.00)** (both judge-scored, 0.63 pp outside the band, protegi wins 13 of
   18 cells, driven by protegi rising +1.50 pp, not hill_climb falling). These
   two ordering changes against the 0.1.0 frozen order are statements about
   this board, re-baselined and re-measured; neither is presented as a "fix" of
   the old board.
5. **Withdrawn cross-channel comparisons, disclosed:** ivl4b `protegi > spo`
   (judge column vs rule column) and q2b `spo > cot` (rule column vs judge
   column). Note the second one's direction — spo beat cot *under the stricter
   rule channel* — withdrawing it is a correctness decision, not a cover-up.
6. **The frozen artifact.** The 0.2.0a1 baseline released with this board carries
   per-tag orders and tie groups over all six datasets, the per-method ×
   per-dataset channel signatures, and the 0.5 pp band; the acceptance tool
   re-checks it against itself 6/6 PASS, and a channel-signature mismatch
   reddens the whole board.

### F3. What this page does not promise

This page does **not** claim to reproduce the numbers of any original paper.
Each published method's relationship to its paper — including every known
deviation, and including deviations that flatter our scores — is itemized in
[baseline fidelity](baselines-fidelity.md); that register, not any similarity
claim, is the conformance contract. The reproducibility promise covers *this
board itself*: same wheel, same spec, same seeds, and the run directories
regenerate every table above ([protocol](08-bench-benchmark.md),
[tutorial](tutorials/benchmark.md)).
