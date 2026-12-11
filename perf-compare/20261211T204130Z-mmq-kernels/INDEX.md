# Packed-weight MMQ kernels against the Q4_K kernel: Q2_K, Q3_K, Q8_0, Q4_0, IQ4_NL

Each packed-weight CUDA kernel added on branch `84-quant-coverage` timed against the existing Q4_K kernel on the
same shapes, in the same processes. Run by `scripts/gate/wait-and-run.sh` as one request of two steps, CPU clocks
pinned for both (performance governor, turbo off; the GPU clock is not lockable on this card and is recorded per
process in each `run.txt`), nothing else running.

- Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62 GiB RAM, NVIDIA GeForce GTX 1080 (Pascal, 8 GiB, driver
  580.196.07, CUDA 12).
- Jar: `juno-player-0.1.2-shaded.jar` built from the `84-quant-coverage` working tree (head `6235ab7` plus the
  IQ4_NL kernel and `PackedMmqMicrobench`, not yet committed), sha256 `c9b416307cffd089...`.
- Harness: `scripts/bench/mmq-microbench.sh --reps 3` runs `cab.ml.juno.node.PackedMmqMicrobench` in three JVMs. Each
  JVM warms the GPU for 3 s, then for each shape (4096x4096, 14336x4096, 4096x14336) and mode times the six types in
  five rounds, the order rotated by one type each round and started at 0, 2 and 4 in the three JVMs. Modes: `gemv`
  (one activation row, the decode GEMV), `rows8` (eight rows, the decode batch kernel), `gemm64` and `gemm512` (the
  tiled GEMM of prefill). A reading is about 30 ms of back-to-back launches on one stream, divided by the launch
  count; the JVM's figure is the median of its five rounds.
- Score (`scripts/bench/score-mmq-microbench.py`): in each JVM a type's speed relative to Q4_K is Q4_K's ms over its
  own; the score is the median over the three JVMs, PASS at >= 0.85. A row whose JVMs spread more than 15% of the
  median is NOISY and not scored (none were). The weight bandwidth (device bytes per second) is printed for the
  GEMV modes, which read each weight byte once.
- Step 1 `scored/` (20:41:30 to 20:42:24 UTC) and step 2 `rerun/` (20:42:24 to 20:43:18 UTC, the median of three a
  miss is re-run with). 216 readings each; `waiter.log` is the waiter's log.

## Verdicts: IQ4_NL passes every row; every miss reproduces in the re-run

Median speed relative to Q4_K over the three shapes (min to max of the per-shape medians), step 1 / step 2:

| Type | gemv | rows8 | gemm64 | gemm512 | Rows missed (of 12) |
|---|---|---|---|---|---|
| IQ4_NL | 0.875-0.932 / 0.878-0.940 | 1.087-1.114 / 1.094-1.110 | 0.964-0.983 / 0.967-0.983 | 0.963-0.971 / 0.967-0.972 | 0 / 0 |
| Q4_0 | 0.834-1.022 / 0.838-1.039 | 1.072-1.106 / 1.086-1.098 | 0.965-0.987 / 0.967-0.988 | 0.972-0.977 / 0.973-0.977 | 1 / 1 (gemv 4096x14336) |
| Q3_K | 0.787-0.890 / 0.787-0.893 | 0.886-0.957 / 0.910-0.968 | 0.969-1.053 / 0.974-1.074 | 0.964-0.966 / 0.958-0.963 | 1 / 1 (gemv 4096x14336) |
| Q8_0 | 0.301-0.562 / 0.303-0.572 | 0.973-1.013 / 0.998-1.018 | 0.821-0.848 / 0.835-0.866 | 0.886-0.895 / 0.890-0.896 | 6 / 5 (gemv all, gemm64) |
| Q2_K | 1.028-1.060 / 1.024-1.051 | 0.891-0.994 / 0.904-1.003 | 0.668-0.670 / 0.668-0.671 | 0.588-0.631 / 0.593-0.636 | 6 / 6 (gemm64, gemm512) |

Q8_0's gemm64 at 14336x4096 reads 0.848 in step 1 and 0.866 in step 2: a miss, then a pass. Every per-row figure,
with min, max and spread, is in `scored/score.md` and `rerun/score.md`.

## Reading

- **Q8_0's GEMV at 4096x4096 and 14336x4096 runs at Q4_K's weight bandwidth** (1.03x to 1.14x of it) but reads
  9 device bits per weight against Q4_K's 4.5, so its speed ratio (0.51 to 0.57) is about what the byte count
  allows; 0.85x of Q4_K is out of reach for an 8-bit format there. At 4096x14336 its bandwidth falls to 0.60x
  of Q4_K's (0.30x speed), as do Q3_K's (0.61x) and, less, Q4_0's (0.93x): the long-row GEMV (56 super-blocks a
  row, three or four per lane) is a weakness of these lanes, not of the format.
- **Q2_K's tiled GEMM** pays two half dots, two half sums and two minimums per 16-weight sub-block where Q4_K pays
  one dot and one sum per 32: 0.59x to 0.67x at every shape. Its decode GEMV and decode batch pass.
- **IQ4_NL's GEMV** reaches 0.96x to 1.04x of Q4_K's weight bandwidth while reading 5 device bits per weight
  (4.5 for Q4_K); the 16-value table lookup costs eight byte permutes per 32-bit word.

## Against the FP16 path each packed type replaced (readings, not scored)

Before these kernels, these types were expanded to FP16 at upload and multiplied by cuBLAS. A throwaway reading test
through `CudaMatVec` (host copies included, as a handler sees them): per case 3 s of the packed call to bring the
GPU to its clock, then seven rounds alternating which upload goes first, each round the median of 9 calls; the
figure is the median of the seven rounds.

| Case | Packed ms | FP16 ms | Packed speed / FP16 |
|---|---|---|---|
| Q8_0 4096x4096, 1 row | 0.157 | 0.729 | 4.64 |
| Q8_0 14336x4096, 1 row | 0.371 | 1.072 | 2.89 |
| Q8_0 4096x14336, 1 row | 0.583 | 0.724 | 1.24 |
| Q8_0 4096x4096, 64 rows | 0.711 | 0.990 | 1.39 |
| Q8_0 4096x14336, 64 rows | 1.980 | 4.713 | 2.38 |
| Q3_K 4096x14336, 1 row | 0.242 | 0.747 | 3.09 |
| Q4_0 4096x14336, 1 row | 0.226 | 0.716 | 3.17 |
| Q2_K 4096x4096, 64 rows | 0.818 | 1.074 | 1.31 |
| Q2_K 14336x4096, 512 rows | 20.023 | 21.685 | 1.08 |
| Q4_K 4096x14336, 1 row (reference) | 0.202 | 0.726 | 3.59 |
| Q4_K 4096x4096, 64 rows (reference) | 0.633 | 1.023 | 1.62 |
| Q4_K 14336x4096, 512 rows (reference) | 16.530 | 21.653 | 1.31 |

Every missed row is faster packed than on the FP16 path it replaced; Q2_K's 512-row prefill by the smallest margin.

**Correction.** A first reading of the same cases (5 warm-up calls, packed timed before FP16, one sequence) put
Q2_K at 512 rows at 29.5 ms packed against 21.3 ms FP16 (0.72x). It timed the packed call first, right after seconds
of host-side matrix generation, while the GPU was still raising its clock; with the warm-up and the alternation
above the same case reads 1.08x. The first reading is superseded.

## Q2_K's tiled GEMM against the dequantize route, by width (one JVM, not scored)

`route-sweep/results.jsonl`: `PackedMmqMicrobench --route-widths 64,128,192,256,320,384,448,512 --types Q2_K,Q4_K
--rounds 3`, device time only, from the FP16 window both prefill paths hold: `tiled` is the Q8_1 packing and the
tiled GEMM, `dequant` the weights dequantized to FP16 and the FP16 GEMM. Tiled is faster at every width and shape:
Q2_K 1.08x to 2.42x at 4096x4096 and 14336x4096, 1.68x to 3.62x at 4096x14336 (512 rows: 1.28x, 1.29x, 1.79x);
Q4_K 1.82x to 5.55x. There is no width above which Q2_K's packed weights would be better dequantized.
