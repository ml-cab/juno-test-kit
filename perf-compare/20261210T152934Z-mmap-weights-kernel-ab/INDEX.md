# CPU kernels reading weights from native segments (mapped-weight build) against the pre-tier `byte[]` kernels

Run 2026-12-10 15:29-17:06 UTC, three interleaved rounds (A then B per round), one CPU thread. Clocks not
pinned (no prompt-free sudo): a reading, not a scored run. The scored run is the same script without
`--unpinned` (performance governor, turbo off) at the default thread count.

- Host: Intel Xeon E5-1650 v2 (12 threads, AVX, no AVX2), 62 GiB RAM.
- A: Juno at the 0.1.3 release-branch head `eb895c4`, shaded jar sha256 `4ac439802924c810...`; weights in heap
  arrays.
- B: the same tree with mapped weight loading; every kernel reads its weights from a read-only `MemorySegment`
  (native here, `-Djuno.microbench.nativeWeights=true`; a slice of the mapped file in production). Jar sha256
  `ec9277c9002ff4b7...` (built before a comment-only edit).
- Harness: `JUNO_THREADS=1 scripts/loading/kernel-ab.sh --unpinned --rounds 3`: `CpuDecodeBatchMicrobench`
  (Q4_K 2048x2048, Q4_K 5632x2048, Q6_K 2048x5632, Q4_K 11008x2048, Q6_K 2048x11008, Q5_K 2048x2048, Q8_0
  2048x2048 in that order; batches 1, 2, 4, 8), `CpuPrefillKernelVariantMicrobench` (128 and 741 rows) and
  `FloatPathBench` (two threads). Scored by `score-kernel-ab.py`: B/A <= 1.05 on the median of three rounds per
  production row; a row whose rounds spread more than 15% is NOISY.

## Result: 89 scored, 6 failed, 13 noisy

| Rows | Count | B/A | Verdicts |
|---|---|---|---|
| Prefill, `d-int-gemm` (Q4_K, Q5_K, Q6_K) | 6 | 0.968-1.000 | 6 PASS |
| Prefill, float (`a-float-ws`, `a-float-per-row`) | 6 | 0.943-1.013 | 6 PASS |
| Decode, Q4_K (`decode-batch`, `gemm`, `single-calls`) | 36 | 0.762-1.047 | 32 PASS, 4 NOISY |
| Decode, Q5_K | 12 | 0.944-0.991 | 11 PASS, 1 NOISY |
| Decode, Q8_0 `decode-batch` and `single-calls` | 8 | 0.451-0.498 | 8 PASS |
| Decode, Q8_0 `gemm` | 4 | 0.827-0.893 | 4 PASS |
| Decode, Q6_K `decode-batch` | 8 | 1.016-1.040 | 7 PASS, 1 NOISY |
| Decode, Q6_K `single-calls` | 8 | 1.030-1.086 | 3 PASS, 4 FAIL, 1 NOISY |
| Decode, Q6_K `gemm` | 8 | 0.845-1.240 | 6 PASS, 2 FAIL |
| Float path (two threads) | 6 | 0.957-1.062 | 6 NOISY (spreads 21-69%) |

`score.md` in `single-thread/` lists every row.

## Reading

- Q8_0 decode takes about half the time: B forms each block's sum with a vector dot, where A ran a scalar loop.
- **Q6_K `single-calls`, 1.03-1.09.** One activation row through `CpuIntegerKernels.matVecInto`. In absolute
  time B's `single-calls` is still faster than B's `decode-batch`, which runs the same row function (2048x5632
  batch 1: 6.95 against 7.30 ms). A's `single-calls` is 9% faster than A's `decode-batch`, B's 5%: the two callers
  get different compiled copies of the row function. With the row in cache the segment row function measured
  0.96x A's. Streaming the whole matrix at one thread, both builds move between 12.5 and 14.7 ms from JVM to JVM
  with where the weights land (`single-thread-iterations/`).
- **Q6_K `gemm` 2048x11008, batches 2 and 4, 1.24.** B ran 26 ms at batch 1, 36 ms at batches 2 and 4 and 43 ms
  at batch 8, against A's 29, 29, 29 and 50 ms. That held in all three rounds and in four more runs of the same
  command line. It went away under any change to the process's memory layout, with the same code and data:
  - a GC log file open: 26.4 and 26.2 ms;
  - `-XX:+UseParallelGC`: 26.5 and 27.5 ms;
  - batch order 1, 2, 1, 4, 1, 8, 1: 26.0 to 27.9 ms at batches 1 to 4;
  - the shape alone: 26.2 and 26.9 ms;
  - heap weights: 27.1 ms;
  - twelve runs with a padded system property or a malloc top pad (`q6k-gemm-layout/layout-sweep.tsv`): B 24.9
    to 28.2 ms at batches 1 to 4 in every run, A 28.8 to 30.8 ms.

  A compilation log of one slow run has no compile, trap or deoptimization of any gemm method from the batch 1
  measurement to the batch 8 one. The GC log has two young pauses in the first two seconds and none after. The
  slow state belongs to one memory layout of this command line, not to B's kernel. Hardware counters (4K address
  aliasing, TLB walks) were not readable on this host without root.
- The float path rows ran at two threads with other programs on the host. Every row spread more than 15%.

## Earlier readings (superseded candidates, same harness unless stated)

- `first-candidate-12-threads/`: the first segment kernels, 12 threads, three rounds. 74 of 79 rows NOISY. Q4_K
  `gemm` leaned 1.16-1.32 and Q6_K decode 1.08-1.21; both were fixed before the runs above.
- `earlier-candidate-single-thread-decode/` and `earlier-candidate-12-threads-decode/` (`--decode-only`): the
  candidate before the gemm's per-format unpack methods. The decode kernels are the same as in B above.
- `single-thread-iterations/`: focused single-thread readings taken while the segment kernels were fixed. The
  scripts `run2.sh` and `run3.sh` are beside them. Each side is a jar or a classpath; `@native` marks native
  weights.
