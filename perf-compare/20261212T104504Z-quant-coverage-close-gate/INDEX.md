# Quantization-coverage tier close: the standing throughput and allocation gate, three builds, owner run, pinned

**Purpose.** The owner's pinned no-regression gate for the quantization-coverage tier's final build against the build
before it: generation and prompt throughput, allocation per token and GC pause on the GPU and CPU lanes of the four sweep
models. The final build runs twice, with weights read into memory (`--mmap-weights off`) and mapped from the file
(`--mmap-weights on`), and each is scored against the pre-tier build. `auto` may become `on` only if the mapped side
meets every bar. This run also scores the Q6_K CPU kernel rows the tier moved to this gate (owner decision 8 (a)).

**Result: GPU lane met; CPU lane missed generation on TinyLlama 1.1B and Qwen2.5-3B, on both sides.** The cause was found
and fixed, and the CPU lane was re-run on the fixed build:
[`20261212T195824Z-quant-coverage-close-regate-cpu`](../20261212T195824Z-quant-coverage-close-regate-cpu/INDEX.md), where
every bar is met.

**Builds.**
- A, baseline: the pre-tier jar (`dist/mmap-baseline/`, `eb895c4`, `byte[]` weights); sha256 `4ac439802924c810`.
- B-off and B-on: one jar, juno `195cc1e` plus the tier's uncommitted last change (`./juno quantize`); sha256
  `b56812dcdd56f105`, equal to the tree's own shaded jar (`run-gate.sh` checks it). B-off runs it with
  `--mmap-weights off`, B-on with `--mmap-weights on`. The request is `READY`.

**Pinned.** CPU yes: every run's `host.json` reads `clock_pinned: true` (18 of 18): governor `performance`, turbo off. GPU
clock: a 1,911 MHz lock was requested and recorded, as in earlier gates.

**Method.** `run-gate.sh`, started by `wait-and-run.sh` once `READY` existed: each lane runs A B-off B-on three times
(`compare-llama-cpp.sh --juno-warmup 2 --juno-reps 1 --reps 1 --no-tuned-lane`), GPU lane `--n-prompt 512`, CPU lane
`--n-prompt 128`, 64 generated tokens; each metric is the median of three. Bars, each side against A: prefill and
generation t/s >= 0.95x; allocation per token <= 1.10x; GC pause in the token span <= 1.25x. Terminal output: `gate.log`;
the scorer's table: `score.txt`; per-run results: `ab/`.

## 1. GPU lane, `--n-prompt 512`: every bar met

| Model | pp A | pp B-off | x | pp B-on | x | tg A | tg B-off | x | tg B-on | x | alloc B-off / B-on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TinyLlama 1.1B | 3,102.56 | 3,194.19 | **1.030** | 3,192.92 | **1.029** | 162.50 | 166.23 | **1.023** | 166.02 | **1.022** | 1.095 / 0.964 |
| Qwen2.5-3B | 1,266.03 | 1,275.63 | **1.008** | 1,243.56 | **0.982** | 62.05 | 62.39 | **1.005** | 62.31 | **1.004** | 0.977 / 0.988 |
| Phi-3.5-mini | 903.47 | 919.18 | **1.017** | 901.64 | **0.998** | 58.71 | 58.22 | **0.992** | 57.91 | **0.986** | 1.030 / 1.051 |
| Mistral 7B | 566.06 | 551.71 | **0.975** | 561.10 | **0.991** | 39.44 | 39.58 | **1.004** | 39.40 | **0.999** | 1.038 / 1.024 |

No GC pause in a token span on any side.

## 2. CPU lane, `--n-prompt 128`: generation missed on two models

| Model | pp A | pp B-off | x | pp B-on | x | tg A | tg B-off | x | tg B-on | x | alloc B-off / B-on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TinyLlama 1.1B | 35.10 | 36.51 | **1.040** | 36.24 | **1.032** | 12.13 | 11.16 | **0.920 FAIL** | 11.22 | **0.925 FAIL** | 1.024 / 1.031 |
| Qwen2.5-3B | 12.51 | 13.06 | **1.044** | 13.05 | **1.043** | 4.32 | 3.97 | **0.919 FAIL** | 3.94 | **0.912 FAIL** | 0.984 / 0.989 |
| Phi-3.5-mini | 10.08 | 10.42 | **1.034** | 10.49 | **1.041** | 3.10 | 3.07 | **0.990** | 3.11 | **1.000** | 0.997 / 0.983 |
| Mistral 7B | 5.08 | 5.54 | **1.091** | 5.59 | **1.100** | 2.17 | 2.08 | **0.961** | 2.10 | **0.970** | 1.006 / 0.993 |

No GC pause in a token span on any side. The rounds agree: TinyLlama A 12.13 / 11.99 / 12.14 t/s, B-off 11.29 / 11.07 /
11.16. The mapped side is not slower than the read side; both lost the same generation rate.

**Cause.** `hot-methods-cpu.txt`: `GgufReader.f16ToF32` takes 332 samples on B-off against 34 on A (TinyLlama), 891
against 106 (Qwen2.5-3B), 1,002 against 177 (Phi-3.5-mini), and `f16ToF32Special` appears on B. The tier had moved FP16
zeros, subnormals, infinities and NaN out of `f16ToF32` into `f16ToF32Special`, which the JIT does not inline. In the four
sweep models 99.5% to 100% of Q6_K blocks have a subnormal FP16 scale, so each Q6_K block in the CPU decode loop paid a
call. The loss follows each model's share of Q6_K weights (the output projection and half of `ffn_down`), largest in
TinyLlama and Qwen2.5-3B. The fix converts zeros and subnormals inline and exactly; the re-gate scores it.

## 3. Reported, not gated

- **Greedy output**, each side against A: equal in 3 of 3 rounds on every model and lane.
- **Against the reference tool**, same runs: GPU pp 0.781x to 0.860x, tg 0.882x to 1.104x; CPU pp 0.469x to 0.543x, tg
  0.269x to 0.324x (`score.txt`).

Files: `INDEX.md`, `READY`, `gate.log`, `score.txt`, `gate.env`, `hot-methods-cpu.txt`, `hot-methods-gpu.txt`,
`run-gate.sh` and `wait-and-run.sh` as run, `ab/` (per run: `host.json`, and per model the result `*-juno.json` and the
greedy response).

*Added 2026-12-14:* the reference tool's result for every run and model, `ab/<lane>-<side>-<round>-<model>-llama-cpp.json`
(copied from the run folders, home paths replaced by `<repos>`), so the "against the reference tool" ratios above can
be re-derived. Its CPU decode readings are not stable within this session: TinyLlama 1.1B reads 33.2 to 42.6 t/s across
the rounds, while Phi-3.5-mini stays within 10.8 to 11.5.
