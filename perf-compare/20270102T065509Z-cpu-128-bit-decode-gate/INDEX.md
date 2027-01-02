# 128-bit CPU decode kernels, rewritten: the standing gate's CPU lane on a CPU without AVX2, pinned

**Purpose.** The change gated in [`20261226T144737Z-cpu-256-bit-default-gate`](../20261226T144737Z-cpu-256-bit-default-gate/INDEX.md)
also rewrote the 128-bit Q4_K and Q5_K decode loops, which a CPU without AVX2 still runs. That gate ran on a CPU that takes the
256-bit kernels, so it did not measure them. This run does: both builds run 128-bit lanes here. The 128-bit prefill arithmetic is
the same in both.

**Result: every bar met, no noisy row, the same greedy text.** Generation 0.980x to 0.990x, prefill at 128 tokens 0.978x to
1.011x, allocation per token 0.999x to 1.027x. Generation is 1 to 2% slower on every model (section 2).

**Host.** Intel Xeon E5-1650 v2 (6 cores, 12 threads, AVX, no AVX2 or FMA), 62.7 GiB RAM, Linux, OpenJDK 25.0.5.1, CPU only,
12 threads. Every server log reads "CPU integer kernels: 128-bit lanes (host preferred 128-bit)".

**Builds.** A: the release branch at juno `666a1c7`, sha256 `b958abe8cd10f40c`. B: the change merged with it, juno `0c78414`,
sha256 `dfd142cf1335503c`. Both were built from clean clones with the same command. `juno_commit` in the `host.json` files is the
checkout beside the kit, not the side: go by the jar hashes.

**Method.** `run-gate.sh` started by `wait-and-run.sh`, A B three times, `--n-prompt 128`, 64 generated tokens, medians of three,
the script's heap per model (4, 5, 6 and 9 GB). Clocks pinned in 6 of 6 runs (governor `performance`, turbo off). Bars, B against
A: prefill and generation t/s >= 0.95x; allocation per token <= 1.10x; GC pause in the token span <= 1.25x, or <= 5 ms.

## 1. CPU lane, `--n-prompt 128`

| Model | pp A | pp B | x | tg A | tg B | x | alloc x |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 37.58 | 37.88 | **1.008** | 12.64 | 12.44 | **0.984** | 1.027 |
| Qwen2.5-3B | 13.38 | 13.51 | **1.009** | 4.48 | 4.44 | **0.990** | 0.999 |
| Phi-3.5-mini | 10.83 | 10.95 | **1.011** | 3.34 | 3.28 | **0.981** | 1.000 |
| Mistral 7B | 5.74 | 5.61 | **0.978** | 2.28 | 2.23 | **0.980** | 1.001 |

No GC pause in a token span, either side, every model. Widest spread of three rounds: 7.1% of the median (Mistral 7B prefill, A).

## 2. Generation, round by round

| Model | A, rounds 1 to 3 | B, rounds 1 to 3 |
|---|---|---|
| TinyLlama 1.1B | 12.52, 12.70, 12.64 | 12.50, 12.44, 12.08 |
| Qwen2.5-3B | 4.49, 4.47, 4.48 | 4.44, 4.36, 4.46 |
| Phi-3.5-mini | 3.34, 3.37, 3.34 | 3.32, 3.28, 3.28 |
| Mistral 7B | 2.28, 2.25, 2.28 | 2.21, 2.23, 2.25 |

B is slower in all 12 pairs, so this is probably a small real cost and not noise. The rewritten loops add a few vector additions so
that no method is called on a vector carried around the loop (the defect described in section 4 of the earlier gate). Not separated
from run order: A ran first in every round.

## 3. Reported, not gated

- **Greedy output**, B against A: equal in 3 of 3 rounds on all four models, as expected: the order of arithmetic did not change.
- **Very short prompts**, prefill t/s of the generation requests (`jfr.prompt_eval_tps`), B/A: TinyLlama 1.087x (18 tokens; A spread
  11.6%), Qwen2.5-3B 0.996x (8), Phi-3.5-mini 1.023x (9), Mistral 7B 0.978x (8). The 256-bit kernels' slower short prompts do not
  apply here.
- **Against the reference tool**: in `score.txt`. Not quoted: its TinyLlama generation moved from 40.9 to 52.6 t/s within this run.

## 4. Vision: `compare-vision.sh --cpu`, moondream2 Q5_K, clocks not pinned

The same two builds, before the gate. `fixtures/vision-bench.jpg`, "What is in this image?", 743 prompt tokens, 29 generated. Medians of
three rounds, A B A B A B. Bars: latency <= 1.25x, generation t/s >= 0.80x, a reply that is not empty.

| Prefill | Latency A | Latency B | x | Generation A | Generation B | x |
|---|---:|---:|---:|---:|---:|---:|
| `batched` | 44.2 s | 44.5 s | **1.007** | 5.52 | 5.45 | **0.986** |
| `single`, first set | 135.6 s | 134.7 s | 0.993 | 5.53 | 5.53 | noisy |
| `single`, repeated | 136.0 s | 136.4 s | **1.003** | 5.55 | 5.53 | **0.997** |

PASS. The reply is the same text in all 18 runs. In the first `single` set one B round generated at 4.71 t/s, a spread of 15.4%, over
the 15% limit, so the set was repeated and is not scored. That round shows no extra allocation (12.8 GB over the process; the others
11.9 to 15.7 GB) and no GC pause in the token span; its cause is not known. Spreads in the repeated set are under 2%.

Files: `INDEX.md`, `READY`, `gate.log`, `score.txt`, `gate.env`, `hot-methods-cpu.txt`, `ab/` (per run: `host.json`, and per model
`*-juno.json`, `*-llama-cpp.json` and the greedy response), `vision/` (`<prefill>-<side>-<round>.json`, `single-rerun-*` the repeated set).
