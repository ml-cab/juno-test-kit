# 256-bit CPU integer kernels by default: the standing gate's CPU lane, owner run, pinned

**Purpose.** Juno now picks the lane width of its CPU integer kernels from the CPU: 256 bits with AVX2 or wider, 128 bits
otherwise. Until now it ran 128 bits everywhere. This run compares the two builds on a CPU with 256-bit integer instructions.

**Result: every bar met, no noisy row.** Generation 1.051x to 1.166x, prefill at 128 tokens 0.969x to 1.000x, allocation per
token 0.969x to 1.020x. Prefill of very short prompts is slower (section 2).

**Host.** Core i5-1240P (4 performance and 8 efficiency cores, 16 threads, AVX2, no AVX-512), 15.3 GiB RAM, no swap, Linux,
JDK 25.0.5.1, CPU only, 16 threads.

**Builds.** A: release branch at juno `accfedd0`, sha256 `cbec1d8a0ed4b554`. B: the same commit with the change, not yet
committed at the time of the run, sha256 `e8f90a591ec0f442`.

**Method.** `run-gate.sh` started by `wait-and-run.sh`, A B three times, `--n-prompt 128`, 64 generated tokens, medians of
three. Clocks pinned in 6 of 6 runs (governor `performance`, turbo off). Bars, B against A: prefill and generation t/s >= 0.95x;
allocation per token <= 1.10x; GC pause in the token span <= 1.25x, or <= 5 ms.

**Heap: 6 GB for every model** (`COMPARE_HEAP=6g`), not the script's per-model sizes. With its 9 GB for Mistral 7B this host
runs out of memory and pages (first row of section 4). Readings are not comparable with runs at the per-model heaps.

## 1. CPU lane, `--n-prompt 128`

| Model | pp A | pp B | x | tg A | tg B | x | alloc x |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 40.35 | 39.09 | **0.969** | 13.15 | 13.82 | **1.051** | 0.969 |
| Qwen2.5-3B | 14.39 | 14.38 | **1.000** | 4.57 | 4.99 | **1.091** | 1.004 |
| Phi-3.5-mini | 11.54 | 11.38 | **0.986** | 3.48 | 3.90 | **1.122** | 1.020 |
| Mistral 7B | 6.25 | 6.14 | **0.982** | 2.28 | 2.66 | **1.166** | 1.003 |

Median GC pause in the token span: 0 ms on both sides, every model.

## 2. Very short prompts (reported, not gated)

Prefill t/s of the generation requests (`jfr.prompt_eval_tps`), medians of three:

| Model | Tokens prefilled | A | B | x |
|---|---:|---:|---:|---:|
| TinyLlama 1.1B | 18 | 35.68 | 33.09 | 0.927 |
| Qwen2.5-3B | 8 | 12.49 | 10.09 | 0.808 |
| Phi-3.5-mini | 9 | 8.44 | 7.29 | 0.863 |
| Mistral 7B | 8 | 5.60 | 4.70 | 0.840 |

That is at most about 0.3 s per request (Mistral 7B), recovered after about 4 to 11 generated tokens. Likely cause, not timed
separately: the 256-bit prefill kernel reorders each block of weights before multiplying, a cost per block that few tokens share.

## 3. Reported, not gated

- **Greedy output**, B against A: equal in 3 of 3 rounds on TinyLlama and Phi-3.5-mini, different in 3 of 3 on Qwen2.5-3B and
  Mistral 7B. Each side repeats its own text in every round. The widths add in a different order.
- **Against the reference tool**, same runs: pp 0.268x to 0.282x, tg 0.287x to 0.365x (`score.txt`).

## 4. The two runs before this one (`earlier/`)

Both compared A with an earlier build of the change, sha256 `ab3e5e5c904a6042`. Neither is scored.

| Run | Heap | Outcome |
|---|---|---|
| `20261226T090740Z`, four models | per model | TinyLlama and Qwen2.5-3B met the bars; Phi-3.5-mini prefill noisy on both sides; Mistral 7B paging on both sides (0.16 t/s) |
| `20261226T125905Z`, Phi-3.5-mini and Mistral 7B | 6 GB | Phi-3.5-mini met the bars; Mistral 7B generation noisy on B, a defect of that build |

The defect: in one of three Mistral 7B rounds the server allocated 21 GB per generated token instead of 0.35 MB and generated at
0.93 t/s instead of 2.75 (the three `earlier/*-juno.json`). The JIT had boxed a vector that the 256-bit Q4_K row kernel carries
around its loop. The build of this run no longer calls a method on such a vector, in the decode kernels of either width. The
defect could not be provoked on demand; no round here shows it.

The fix leaves the greedy text of all four models unchanged. B's advantage over A is smaller than in the earlier runs, generation by 1
to 6 points and prefill by 3 to 6. The prefill kernel is the same in both builds, so at least that part is variation
between sessions; a cost of the fix in generation is not excluded.

Files: `INDEX.md`, `READY`, `gate.log`, `score.txt`, `gate.env`, `hot-methods-cpu.txt`, `ab/` (per run: `host.json`, and per model
`*-juno.json`, `*-llama-cpp.json` and the greedy response), `earlier/`.
