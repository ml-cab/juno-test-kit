# CPU kernels reading weights from native segments (mapped-weight build) against the pre-tier `byte[]` kernels, pinned clocks, idle host

The A/B of `20261210T190237Z-mmap-weights-kernel-ab-pinned` again, with every desktop program closed and nobody at
the machine. Run by `scripts/gate/wait-and-run.sh` as one request of three steps, clocks pinned for all three
(performance governor, turbo off; every round's header line in `waiter.log` records governor, turbo and load:
all 18 pinned, load 1.0-1.1 at one thread). Same jars, same harness:

- Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads, AVX, no AVX2), 62 GiB RAM.
- A: Juno at the 0.1.3 release-branch head `eb895c4`, shaded jar sha256 `4ac439802924c810...`; weights in heap
  arrays.
- B: the same tree with mapped weight loading; every kernel reads its weights from a read-only `MemorySegment`
  (native here, `-Djuno.microbench.nativeWeights=true`; a slice of the mapped file in production). Jar sha256
  `ec9277c9002ff4b7...`.
- Harness: `scripts/loading/kernel-ab.sh --rounds 3` (A then B per round): `CpuDecodeBatchMicrobench` (Q4_K
  2048x2048, Q4_K 5632x2048, Q6_K 2048x5632, Q4_K 11008x2048, Q6_K 2048x11008, Q5_K 2048x2048, Q8_0 2048x2048 in
  that order; batches 1, 2, 4, 8), `CpuPrefillKernelVariantMicrobench` (128 and 741 rows; Q4_K, Q5_K, then Q6_K in
  one JVM) and `FloatPathBench` (two threads). Scored by `score-kernel-ab.py`: B/A <= 1.05 on the median of three
  rounds per production row; a row whose repetitions (all rounds, one side) spread more than 15% of their median
  is NOISY and not scored.

| Step | Folder | Threads | UTC | Scored | Failed | Noisy |
|---|---|---|---|---|---|---|
| 1 | `one-thread/` | 1 | 03:24-05:02 | 99 | 11 | 3 |
| 2 | `one-thread-decode-rerun/` (`--decode-only`) | 1 | 05:02-05:50 | 82 | 3 | 2 |
| 3 | `twelve-threads/` | 12 | 05:50-06:46 | 69 | 8 | 33 |

## Every row outside Q6_K passes at one thread

| Rows (one thread) | Count | B/A, step 1 | Step 1 | B/A, step 2 | Step 2 |
|---|---|---|---|---|---|
| Decode, Q4_K (`decode-batch`, `gemm`, `single-calls`) | 36 | 0.768-1.037 | 36 PASS | 0.775-1.032 | 36 PASS |
| Decode, Q5_K | 12 | 0.951-0.997 | 12 PASS | 0.960-1.009 | 12 PASS |
| Decode, Q8_0 `decode-batch` and `single-calls` | 8 | 0.451-0.482 | 8 PASS | 0.455-0.483 | 8 PASS |
| Decode, Q8_0 `gemm` | 4 | 0.809-0.875 | 4 PASS | 0.830-0.894 | 4 PASS |
| Prefill, `d-int-gemm` (Q4_K, Q5_K, Q6_K) | 6 | 0.958-1.017 | 6 PASS | | |
| Prefill, float (`a-float-ws`, `a-float-per-row`) | 6 | 0.964-1.006 | 6 PASS | | |
| Float path (two threads) | 6 | 0.985-1.031 | 3 PASS, 3 NOISY | | |
| Decode, Q6_K `decode-batch` | 8 | 1.012-1.059 | 5 PASS, 3 FAIL | 0.975-1.023 | 8 PASS |
| Decode, Q6_K `single-calls` | 8 | 1.043-1.065 | 2 PASS, 6 FAIL | 1.036-1.062 | 5 PASS, 3 FAIL |
| Decode, Q6_K `gemm` | 8 | 0.833-1.275 | 6 PASS, 2 FAIL | 0.846-1.220 | 6 PASS, 2 NOISY |

## Reading

- **Q6_K reads 4-7% slower on B on every path that streams the whole matrix one row at a time.** `single-calls`
  1.036-1.065 at one thread in both steps, 1.052-1.064 at 12 threads (scored rows); `decode-batch` 0.975-1.059 at
  one thread, 1.068 and 1.086 at batch 8 with 12 threads. The spreads of these rows are 1-10%. The same rows read
  1.03-1.09 in the two earlier runs, so the gap is the kernel's, not the host's.
- **Q6_K `gemm` 2048x11008 at batches 2 and 4, one thread: B in a slow state in five of six JVMs.** Round
  medians: step 1 B 37.9-38.7 ms in all three rounds against A's 30.0-30.4 ms (B/A 1.27, spreads 2%); step 2 B
  37.9 / 28.4 / 38.6 ms (batch 2) and 38.2 / 28.6 / 38.8 ms (batch 4). A was never slow. At batch 1 and batch 8,
  and in B's fast state, B is faster than A. At 12 threads there is no slow state: B 5.3-5.4 ms against A's
  5.8-6.7 ms (0.91).
- **Q6_K prefill `a-float-per-row` (the float path of CPU LoRA training) at 12 threads: 1.053 and 1.052**, B
  5.2-5.3% slower in every round (A 844.9-847.4 / 4915.7-4925.2 ms, B 887.0-894.2 / 5176.2-5181.5 ms). At one
  thread the same rows read 1.006 and 0.997. Alone in a JVM at 12 threads the row read 1.007
  (`20261210T190237Z-mmap-weights-kernel-ab-pinned/q6k-prefill-isolated-12-threads/`); here the JVM ran the Q4_K
  and Q5_K variants first, as a JVM serving a Q4_K_M model (Q4_K and Q6_K tensors) does.
- 12 threads, otherwise: Q4_K 11008x2048 batch 4 `decode-batch` 1.052 (spreads 8% / 6%) is the one failing row
  outside Q6_K; of the 33 noisy rows (spreads 15-52%), 17 are noisy on A's side alone, 7 on B's alone, 9 on both.
- An idle host turns most noisy rows into scored ones: at one thread 3 noisy rows against 45 with a desktop
  session open, at 12 threads 33 against 99.
- Float path rows `type 12 integer decode` and `type 12 lora transposed` were NOISY in both full steps (B/A
  1.008-1.014 and 0.985-0.986).
