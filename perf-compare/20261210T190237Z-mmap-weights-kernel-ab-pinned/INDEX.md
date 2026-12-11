# CPU kernels reading weights from native segments (mapped-weight build) against the pre-tier `byte[]` kernels, pinned clocks

Two pinned runs of the same A/B as `20261210T152934Z-mmap-weights-kernel-ab` (same jars, same harness), plus one
focused check. Clocks pinned for both runs: performance governor, turbo off (`clocks.log` in `single-thread/`
samples both every 30 s: 203 samples, all pinned).

- Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads, AVX, no AVX2), 62 GiB RAM. A desktop session with a browser
  was open during both runs.
- A: Juno at the 0.1.3 release-branch head `eb895c4`, shaded jar sha256 `4ac439802924c810...`; weights in heap
  arrays.
- B: the same tree with mapped weight loading; every kernel reads its weights from a read-only `MemorySegment`
  (native here, `-Djuno.microbench.nativeWeights=true`; a slice of the mapped file in production). Jar sha256
  `ec9277c9002ff4b7...`.
- Harness: `scripts/loading/kernel-ab.sh --rounds 3` (no `--unpinned`): `CpuDecodeBatchMicrobench` (Q4_K 2048x2048,
  Q4_K 5632x2048, Q6_K 2048x5632, Q4_K 11008x2048, Q6_K 2048x11008, Q5_K 2048x2048, Q8_0 2048x2048 in that order;
  batches 1, 2, 4, 8), `CpuPrefillKernelVariantMicrobench` (128 and 741 rows) and `FloatPathBench` (two threads).
  Scored by `score-kernel-ab.py`: B/A <= 1.05 on the median of three rounds per production row; a row whose
  repetitions (all rounds, one side) spread more than 15% of their median is NOISY and not scored.

## Scored run: one thread (`single-thread/`), 20:25-22:06 UTC

`JUNO_THREADS=1`. **57 scored, 3 failed, 45 noisy.**

| Rows | Count | B/A | Verdicts |
|---|---|---|---|
| Prefill, `d-int-gemm` (Q4_K, Q5_K, Q6_K) | 6 | 0.970-1.061 | 2 PASS, 4 NOISY |
| Prefill, float (`a-float-ws`, `a-float-per-row`) | 6 | 1.015-1.043 | 6 PASS |
| Decode, Q4_K (`decode-batch`, `gemm`, `single-calls`) | 36 | 0.766-1.055 | 23 PASS, 13 NOISY |
| Decode, Q5_K | 12 | 0.940-1.020 | 6 PASS, 6 NOISY |
| Decode, Q8_0 `decode-batch` and `single-calls` | 8 | 0.458-0.496 | 5 PASS, 3 NOISY |
| Decode, Q8_0 `gemm` | 4 | 0.849-0.956 | 3 PASS, 1 NOISY |
| Decode, Q6_K `decode-batch` | 8 | 1.004-1.044 | 5 PASS, 3 NOISY |
| Decode, Q6_K `single-calls` | 8 | 1.045-1.074 | 3 PASS, 3 FAIL, 2 NOISY |
| Decode, Q6_K `gemm` | 8 | 0.860-1.283 | 1 PASS, 7 NOISY |
| Float path (two threads) | 6 | 0.981-1.082 | 6 NOISY |

## Reading

- **Q6_K `single-calls` fails, 1.063-1.074** (2048x11008 batch 1; 2048x5632 batches 1 and 8; spreads 5-11%).
  The same rows read 1.03-1.09 in the unpinned single-thread run and 1.101 at 12 threads (below): a steady
  5-7% on this path, not noise. Q6_K `decode-batch`, which runs the same row function from another caller,
  is 1.004-1.044.
- **Q6_K `gemm` 2048x11008, batches 2 and 4: B in two states.** B's round medians are 39.6, 27.7, 39.3 ms
  (batch 2) and 40.4, 28.6, 39.5 ms (batch 4); A's are 30.4-32.2 ms in every round. In its fast state B is
  faster than A, as it is at batch 1 (28.0-28.2 against 30.4-31.8 ms) and batch 8 (46.0-48.1 against
  53.2-53.9 ms). The unpinned run showed the slow state in every round of the same command line, and none
  under any change to the process's memory layout (`20261210T152934Z-mmap-weights-kernel-ab/q6k-gemm-layout/`).
  Here it appears in two of three rounds. A never shows it.
- **The noisy rows are single outliers, not unstable kernels.** Over all decode rows, the median spread of
  one JVM's five repetitions is 4.1% (A) and 5.0% (B), and the median spread of the three round medians is 2.8%
  (A) and 4.1% (B). A row turns NOISY when one repetition lands far out (for example Q4_K 11008x2048 batch 1:
  B 6.45-6.52 ms and one 7.99 ms). The pinned run has more of these than the unpinned one (45 against 13), with
  the desktop session active.
- Float path rows (two threads, millisecond calls) spread 29-127% in every run; this bench cannot score them on
  this host.
- Q8_0 decode takes about half of A's time, as in the unpinned run.

## Twelve threads (`twelve-threads/`), 19:02-19:58 UTC

The default thread count (`JUNO_THREADS` unset, 12). **3 scored, 3 failed, 99 noisy.** At 12 threads the five
repetitions inside one JVM disagree by 15-25% on most rows, including Q8_0 rows where B takes half of A's time
(for example A 4.27-4.77 ms, B 2.12-2.52 ms), so this host cannot score this harness at 12 threads. The three
rows that stayed under 15%:

- Q6_K `single-calls` 2048x11008 batch 4: 1.101 (13% / 11%), the same path as the single-thread failures.
- Q6_K prefill `a-float-per-row`, 128 rows: 1.057 (13% / 8%); 741 rows: 1.086 (5% / 12%). Per round, B/A was
  1.12, 1.08 and 1.03 (741 rows). At one thread the same rows score 1.020 and 1.015.

## Focused check: Q6_K prefill alone at 12 threads (`q6k-prefill-isolated-12-threads/`), 20:19-20:25 UTC

`CpuPrefillKernelVariantMicrobench --types 14 --batch 128,741`, 12 threads, same JVM flags as the harness, five
interleaved A/B pairs of fresh JVMs, pinned. `a-float-per-row` 741 rows: **B/A 1.007** (spreads 8% / 9%; per pair
0.953-1.025); 128 rows: 0.995 (25% / 10%, NOISY). The 12-thread failure did not repeat with the Q6_K bench
alone. In the harness the same JVM runs the Q4_K and Q5_K variants first.
