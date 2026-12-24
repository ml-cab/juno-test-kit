# Quantization-coverage tier close: the standing gate's CPU lane re-run on the fixed build, owner run, pinned

**Purpose.** The first close gate
([`20261212T104504Z-quant-coverage-close-gate`](../20261212T104504Z-quant-coverage-close-gate/INDEX.md)) met every bar on
the GPU lane and missed CPU generation on TinyLlama 1.1B and Qwen2.5-3B. Owner decision 18 (a): fix, then re-run the CPU
lane pinned, with the same three sides, method and bars.

**Result: every bar met on both sides.** CPU generation 1.008x to 1.057x, prefill 1.002x to 1.069x, allocation per token
1.000x to 1.051x, no GC pause in a token span. With the first run's GPU lane, the mapped side (B-on) meets every bar of
the gate, so `--mmap-weights auto` becomes `on`.

**The fix.** `GgufReader.f16ToF32` converts FP16 zeros and subnormals inline and exactly (the 10-bit significand times
2^-24, with the sign bit); only infinities and NaN still go to `f16ToF32Special`. Q6_K's block scale is subnormal in 99.5%
to 100% of blocks in the sweep models, so the CPU decode loop no longer makes a call per Q6_K block. Results are bit for
bit those of the call it replaces: `GgufReaderTest.f16ToF32_every_bit_pattern` compares all 65,536 patterns.

**Builds.**
- A, baseline: the pre-tier jar (`dist/mmap-baseline/`, `eb895c4`); sha256 `4ac439802924c810`, as in the first run.
- B-off and B-on: one jar, juno `195cc1e` plus the tier's uncommitted last change and the fix; sha256 `4f1613ff03e0949f`,
  equal to the tree's own shaded jar (`run-gate.sh` checks it). The request is `READY`.

**Pinned.** CPU yes: every run's `host.json` reads `clock_pinned: true` (9 of 9): governor `performance`, turbo off.

**Method.** As the first run, CPU lane only: `run-gate.sh` started by `wait-and-run.sh`, A B-off B-on three times,
`--n-prompt 128`, 64 generated tokens, medians of three. Bars, each side against A: prefill and generation t/s >= 0.95x;
allocation per token <= 1.10x; GC pause in the token span <= 1.25x.

## 1. CPU lane, `--n-prompt 128`

| Model | pp A | pp B-off | x | pp B-on | x | tg A | tg B-off | x | tg B-on | x | alloc B-off / B-on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TinyLlama 1.1B | 35.25 | 35.30 | **1.002** | 36.66 | **1.040** | 12.03 | 12.13 | **1.008** | 12.14 | **1.009** | 1.016 / 1.051 |
| Qwen2.5-3B | 12.25 | 13.09 | **1.069** | 12.99 | **1.061** | 4.29 | 4.33 | **1.009** | 4.36 | **1.015** | 1.021 / 1.022 |
| Phi-3.5-mini | 10.09 | 10.51 | **1.042** | 10.50 | **1.041** | 3.09 | 3.24 | **1.048** | 3.26 | **1.057** | 1.012 / 1.000 |
| Mistral 7B | 5.37 | 5.46 | **1.017** | 5.41 | **1.006** | 2.15 | 2.19 | **1.023** | 2.20 | **1.027** | 1.006 / 1.012 |

`gate.log` ends `GATES MET`. `hot-methods-cpu.txt`: `f16ToF32` leaves the top ten on B-off for all four models and on
B-on for three (TinyLlama B-on: 24 samples), since the JIT now inlines it into the kernels; on A it takes 39 to 340.

## 2. The GPU lane

Not re-run. The first run measured it on the build before the fix and met every bar on both sides (generation 0.986x to
1.023x, prefill 0.975x to 1.030x). The fix changes only a scalar conversion the CPU runs, its results are bit-identical,
and it can only make that conversion cheaper.

## 3. How the fix was found (unpinned, reported, not gated)

- JFR on the first run's B jar: the Q6_K row kernel calls `f16ToF32Special` from its block scale read; the scale is
  subnormal in 99.5% to 100% of Q6_K blocks in the four sweep models.
- Three candidate jars, decoding with 12 threads, three alternating rounds of five requests, unpinned (desktop host,
  turbo on); medians of the round medians, generation t/s:

| Jar | TinyLlama 1.1B | x | Qwen2.5-3B | x |
|---|---:|---:|---:|---:|
| A, pre-tier | 12.415 | 1.000 | 4.431 | 1.000 |
| E2, the inline subnormal conversion (kept) | 12.485 | **1.006** | 4.485 | **1.012** |
| E3, E2 plus copying each Q6_K row into a `byte[]` first | 12.461 | 1.004 | 4.396 | 0.992 |

  The row copy alone (E1) gained nothing on the first run's jar; it was dropped.

## 4. Reported, not gated

- **Greedy output**, each side against A: equal in 3 of 3 rounds on every model.
- **Against the reference tool**, same runs: CPU pp 0.455x to 0.542x, tg 0.287x to 0.342x (`score.txt`).

Files: `INDEX.md`, `READY`, `gate.log`, `score.txt`, `gate.env`, `hot-methods-cpu.txt`, `run-gate.sh` and
`wait-and-run.sh` as run, `ab/` (per run: `host.json`, and per model the result `*-juno.json` and the greedy response).

*Added 2026-12-14:* the reference tool's result for every run and model, `ab/<lane>-<side>-<round>-<model>-llama-cpp.json`
(copied from the run folders, home paths replaced by `<repos>`), so the "against the reference tool" ratios above can
be re-derived. Its CPU decode readings are not stable within this session: TinyLlama 1.1B reads 32.1 to 43.2 t/s across
the rounds, while Phi-3.5-mini stays within 10.6 to 11.4.
