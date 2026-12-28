# The memory Juno says its weights will take on the GPU, against what they take

Before it uploads a model, Juno now works out what the weights will take on the card and logs it: "weight upload budget 2076 MiB
for 16 of 16 layers and the output projection". Formats without a packed GPU kernel are counted at the 2 bytes a weight they
are expanded to, and startup names them. This run checks both on 18 files.

**PASS.** The bar, set before the change: the budget within 5% of the memory held on the first three files below, and no
out-of-memory fallback in a 512-token prefill.

| File | Budget MiB | Held MiB | Budget / held | Bar | Out-of-memory fallbacks |
|---|---:|---:|---:|---|---:|
| `Llama-3.2-1B.Q4_1` (expanded) | 2076 | 2078 | 0.999 | 0.95 to 1.05 | 0 |
| `Llama-3.2-1B.i1-IQ4_XS` (expanded) | 2055 | 2060 | 0.998 | 0.95 to 1.05 | 0 |
| `tinyllama-1.1b.Q4_K_M` (packed) | 793 | 796 | 0.996 | 0.95 to 1.05 | 0 |

Over all 18 files the ratio is 0.995 to 1.000, with no out-of-memory fallback. Every file with a format that has no packed kernel is
announced once, and no other file is.

Before the change there was no such figure. The rule that decides when to stop uploading left out the first layer and, on
LLaMA-family models, the output layer: 338 of the 2078 MiB on the Q4_1 file
([inventory](../20261224T023134Z-fp16-fallback-inventory/INDEX.md)).

## Phi-3 and Qwen3 keep their output layer packed

These two families used to expand their output layer to FP16 although its format, Q6_K, has a packed kernel.

| File | Held before MiB | Held now MiB | Less | Decode before, tokens/s | Decode now | Mean NLL before | Mean NLL now |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Phi-3.5-mini-Q4_K_M` | 2496 | 2392 | 104 | 58.0 | 59.3 | 1.3593 | 1.3589 |
| `Qwen3-1.7B-Q4_K_M` | 1660 | 1326 | 334 | 77.8 | 85.1 | 2.4096 | 2.4100 |

- "Held before" is from the inventory, taken on the same host earlier the same day.
- Decode is a reading, not a gate: 128 greedy tokens over the time of the whole reply, median of six (two JVMs of three replies, the two
  builds alternating), clocks not pinned.
- Mean NLL is over 2048 tokens of the kit's quality text on the GPU, one run each.
- **The greedy reply of Qwen3 changed** somewhere in its 128 tokens; the reply of Phi-3.5 did not. The packed kernel rounds
  activations to 8 bits, as it already does for every other packed matrix.

## With `--mmq off`

`--mmq off` expands every format, for debugging. The budget follows it, and startup logs that the flag asked for it.

| File | Budget MiB | Held MiB | Budget / held | Held with packed weights |
|---|---:|---:|---:|---:|
| `Phi-3.5-mini-Q4_K_M` | 7100 | 7100 | 1.000 | 2392 |
| `Qwen3-1.7B-Q4_K_M` | 3282 | 3284 | 0.999 | 1326 |
| `tinyllama-1.1b.Q4_K_M` | 1974 | 1974 | 1.000 | 796 |

## All files

Medians of three; the three repetitions of each file gave the same budget, held and peak. "Held" is what the load added, "peak" the
most reached in the prefill, both for Juno's own process.

| File | Weights in FP16 | Budget MiB | Held MiB | Budget / held | Peak MiB | Announced |
|---|---:|---:|---:|---:|---:|---|
| `Llama-3.2-1B-IQ4_NL` | 0% | 849 | 852 | 0.996 | 942 | no |
| `Llama-3.2-1B.Q4_0` | 0% | 848 | 852 | 0.995 | 942 | no |
| `Phi-3.5-mini-Q4_K_M` | 0% | 2388 | 2392 | 0.998 | 2764 | no |
| `Qwen3-1.7B-Q4_K_M` | 0% | 1324 | 1326 | 0.998 | 1444 | no |
| `tinyllama-1.1b.Q4_K_M` | 0% | 793 | 796 | 0.996 | 864 | no |
| `Llama-3.2-1B.i1-IQ1_M` | 75% | 1955 | 1958 | 0.998 | 2048 | yes |
| `Llama-3.2-1B.i1-IQ1_S` | 75% | 1955 | 1958 | 0.998 | 2048 | yes |
| `Llama-3.2-1B.i1-IQ2_XS` | 75% | 1955 | 1958 | 0.998 | 2048 | yes |
| `Llama-3.2-1B.i1-IQ2_XXS` | 75% | 1955 | 1958 | 0.998 | 2048 | yes |
| `Llama-3.2-1B.i1-IQ2_M` | 77% | 2007 | 2010 | 0.999 | 2094 | yes |
| `Llama-3.2-1B.i1-IQ2_S` | 77% | 2007 | 2010 | 0.999 | 2094 | yes |
| `Llama-3.2-1B.i1-IQ3_S` | 77% | 2053 | 2056 | 0.999 | 2140 | yes |
| `Llama-3.2-1B.i1-IQ3_XXS` | 77% | 2007 | 2010 | 0.999 | 2094 | yes |
| `Llama-3.2-1B.i1-IQ4_XS` | 77% | 2055 | 2060 | 0.998 | 2140 | yes |
| `Llama-3.2-1B.Q4_1` | 79% | 2076 | 2078 | 0.999 | 2160 | yes |
| `Llama-3.2-1B.Q5_0` | 79% | 2076 | 2078 | 0.999 | 2160 | yes |
| `Llama-3.2-1B.Q5_1` | 79% | 2076 | 2078 | 0.999 | 2160 | yes |
| `TinyLlama-1.1B.f16` | 100% | 1974 | 1974 | 1.000 | 2038 | no: FP16 in the file too |

The few MiB missing from the budget are allocations that are not weight matrices.

## Run

- Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB, driver 580.196.07), Linux,
  JDK 25. The card also drives the desktop. Clocks not pinned: the scored figures are memory. Taken 2026-12-24 UTC.
- Juno: working tree on `3837c57`, branch `98-packed-weight-matmul`, release 0.1.3, with the uncommitted change measured here;
  `juno-player-0.1.3-shaded.jar`, sha256 `aeb213f7ef2fd1a6...`. "Before" in the decode and NLL columns is `3837c57` itself.
- Harness: `scripts/bench/Fp16FallbackInventory.java --reps 3 --n-prompt 512`, with `--mmq off` for the second table; one JVM per
  reading, one reading at a time. Other tests ran on the CPU meanwhile, which does not change a process's device memory. Decode
  and NLL were read afterwards, on an idle machine. NLL: the kit's `QualityRunMain`.
- "Held" is the driver's figure for the process, not the card's free memory.
- Every layer fits this card in every file, so this run does not show an upload that stops early. Tests on a card made small cover it.
- CUDA only. No AMD device was available.

Files: `results.tsv` (54 readings), `results-mmq-off.tsv` (9), `tensors.tsv` (matrices by file, tensor, format and residency),
`summary.md` and `summary-mmq-off.md` (the tool's own tables; their "rule" column is what the stop rule counted before this change).
