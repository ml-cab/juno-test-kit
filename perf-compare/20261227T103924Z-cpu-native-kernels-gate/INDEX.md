# Native CPU kernels (AVX-VNNI): the standing gate's CPU lane, owner run, pinned

**Purpose.** On Linux x86-64 Juno now runs its Q4_K, Q5_K, Q6_K and Q8_0 matmuls in a small native library, with the VNNI byte dot
product where the CPU has it. This run compares that build with the one before it, which runs 256-bit Java kernels.

**Result: every bar met on all four models, Mistral 7B in a rerun.** Prefill at 128 tokens 2.024x to 2.341x, generation 2.669x to
3.059x, allocation per token 0.983x to 1.055x. In the first run one Mistral 7B round of the older build was noisy, so that model was
not scored there and was run again (section 4).

**Host.** Core i5-1240P (4 performance and 8 efficiency cores, 16 threads, AVX2 and AVX-VNNI, no AVX-512), 15.3 GiB RAM, no swap,
Linux, JDK 25.0.5.1, CPU only, 16 threads.

**Builds.** A: juno `b8794885`, 256-bit Java kernels, sha256 `e8f90a591ec0f442`. B: the same commit with the change, not yet committed
at the time of the run, sha256 `6587c88c0b655ba4`; it ran at the AVX-VNNI level.

**Method.** `run-gate.sh` started by `wait-and-run.sh`, A B three times, `--n-prompt 128`, 64 generated tokens, medians of three.
Clocks pinned in every run (governor `performance`, turbo off). Heap 6 GB for every model (`COMPARE_HEAP=6g`): readings are not
comparable with runs at the per-model heaps. Bars, B against A: prefill and generation t/s >= 1.15x, set for this
change (the standing gate asks 0.95x, which is what the script scores); allocation per token <= 1.10x; GC pause in the token span
<= 1.25x, or <= 5 ms.

## 1. CPU lane, `--n-prompt 128`

| Model | pp A | pp B | x | tg A | tg B | x | alloc x |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 39.89 | 80.74 | **2.024** | 14.51 | 38.72 | **2.669** | 0.983 |
| Qwen2.5-3B | 14.71 | 30.53 | **2.075** | 5.27 | 15.15 | **2.876** | 0.999 |
| Phi-3.5-mini | 11.58 | 25.58 | **2.209** | 4.04 | 11.66 | **2.886** | 0.996 |
| Mistral 7B (rerun) | 6.26 | 14.66 | **2.341** | 2.69 | 8.22 | **3.059** | 1.055 |

Median GC pause in the token span: 0 ms on both sides, every model.

## 2. Very short prompts (reported, not gated)

Prefill t/s of the generation requests (`jfr.prompt_eval_tps`), medians of three, Mistral 7B from the rerun:

| Model | A | B | x |
|---|---:|---:|---:|
| TinyLlama 1.1B | 33.34 | 80.62 | 2.418 |
| Qwen2.5-3B | 10.83 | 29.37 | 2.712 |
| Phi-3.5-mini | 7.75 | 24.99 | 3.222 |
| Mistral 7B | 4.73 | 14.67 | 3.105 |

## 3. Reported, not gated

- **Greedy output**, B against A: equal in 3 of 3 rounds on Qwen2.5-3B and Phi-3.5-mini, different in 3 of 3 on TinyLlama and Mistral
  7B. The kernels add in a different order, so results differ in the last bits.
- **Against the reference tool**, same runs: pp 0.545x to 0.652x, tg 0.797x to 0.986x (`score.txt`, `mistral-rerun/score.txt`).

## 4. Mistral 7B: the first run and the rerun

**First run** (`20261227T103924Z`, `score.txt`, which ends "GATES MISSED"). In round 1 the older build, A, generated at
0.27 t/s in its prefill request against 2.5 in the other two rounds (its generation reading was withheld), with ordinary allocation and no GC pause; its prefill rounds spread 32% of their median, over
the 15% limit. Side B was steady. The cause is not established; a shortage of memory on this host is a guess. Unscored
medians: pp 2.281x, tg 3.085x.

**Rerun** (`20261227T151300Z`, `mistral-rerun/`), same two builds and settings, Mistral 7B only: "GATES MET", every round of both sides
within the limit. The laptop was on battery for about the first two minutes, part of round 1 of A, and on mains from then on. The
clocks were pinned throughout, and that round agrees with the later two within 3% (pp 6.24 against 6.37 and 6.26, tg 2.70 against 2.69 and
2.68).

Files: `INDEX.md`, `READY`, `gate.log`, `score.txt`, `gate.env`, `hot-methods-cpu.txt`, `ab/` (per run: `host.json`, and per model
`*-juno.json`, `*-llama-cpp.json` and the greedy response), `mistral-rerun/` (the same files for the rerun).
