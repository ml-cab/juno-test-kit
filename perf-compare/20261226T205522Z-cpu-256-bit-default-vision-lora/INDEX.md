# 256-bit CPU integer kernels by default: vision and LoRA against the release build

**Purpose.** The vision and LoRA comparisons for the change gated in
[`20261226T144737Z-cpu-256-bit-default-gate`](../20261226T144737Z-cpu-256-bit-default-gate/INDEX.md), same two builds, CPU only.

**Result.** Vision: PASS, same answers, no regression. LoRA: PASS on TinyLlama, whose adapters do not run the changed kernels.

**Host.** Core i5-1240P (16 threads, AVX2), 15.3 GiB RAM, Linux, JDK 25.0.5.1, mains power. **Clocks not pinned.** Sides alternate.

**Builds.** A: juno `accfedd0`, sha256 `cbec1d8a0ed4b554` (128-bit lanes). B: sha256 `e8f90a591ec0f442` (256-bit lanes), the sources of juno
`b8794885`. Both ran from copies outside a git checkout, so the JSON files read `git_commit: unknown`.

## 1. Vision: `compare-vision.sh --cpu`, moondream2 Q5_K

`moondream2-q5_k.llamafile` (sha256 `df6cf6bc97999464`), `fixtures/vision-bench.jpg`, "What is in this image?", 743 prompt tokens, 29 generated.
Medians of three rounds, A B A B A B. Bars: latency <= 1.25x, generation t/s >= 0.80x, a reply that is not empty.

| Prefill | Latency A | Latency B | x | Generation A | Generation B | x |
|---|---:|---:|---:|---:|---:|---:|
| `single` (one token at a time) | 90.8 s | 88.3 s | **0.972** | 8.25 | 8.45 | **1.024** |
| `batched` | 31.1 s | 30.8 s | **0.992** | 8.02 | 8.27 | **1.032** |

The reply is the same text in all 12 runs. No GC pause in a token span; allocation over the process is of the same size on both sides
(10.0 to 14.3 GB on A, 10.3 to 14.2 GB on B).

## 2. LoRA: `compare-lora.sh --cpu`, TinyLlama 1.1B Q4_K_M

One run per side. Bars: recall; training total and per pass <= 1.25x; playback t/s >= 0.80x.

| | A | B | x |
|---|---:|---:|---:|
| Training, total | 396 s | 453 s | 1.144 |
| Training, per pass (13 passes on both, final loss 0.4678 on both) | 30.5 s | 34.8 s | 1.144 |
| Playback t/s (7 tokens) | 1.285 | 1.186 | 0.923 |
| Recall | ok | ok | |

Training and playback of a TinyLlama adapter run the float-activation kernels, which the change does not touch, so the 1.144x is not
attributed to it: one unpinned reading per side. The first run of A after it was slow as well (table below).

## 3. LoRA replies, same adapter on both sides (reported)

Milliseconds for one 200-token reply, rounds 1 to 3 (`lora/replies.tsv` has every reply):

| Command | A | B | Median, B/A |
|---|---|---|---:|
| `juno lora` | 48543, 43226, 43340 | 43217, 42849, 43552 | 0.997 |
| `juno local --lora-play` | 41666, 43311, 43360 | 43223, 48568, 42822 | 0.998 |

Every reply is the same text on both sides, and the trained answer is recalled each time.

**Not covered:** adapters on Phi-3 models, which run part of each layer on the integer kernels; no such adapter was run.

Files: `vision/<prefill>-<side>-<round>.json`, `lora/train-<side>.json`, `lora/replies.tsv`.
