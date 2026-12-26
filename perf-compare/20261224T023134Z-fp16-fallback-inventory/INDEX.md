# What Juno still expands to FP16 on the GPU, and what that costs

Juno keeps quantized weights packed on a CUDA device when a kernel multiplies that format. Every other matrix is expanded to
FP16 when the model loads: 2 bytes a weight for as long as the model stays loaded. This inventory lists which matrices those
are in 18 files, what they take on the card, and which way of counting an upload in advance matches the memory it takes.

Three results:

1. **Twelve formats are expanded, at 2.0 bytes a weight**: Q4_1, Q5_0, Q5_1, the eight IQ formats measured other than IQ4_NL,
   and F16 (already that size in the file). The others take 2.7 to 10.2 times their size in the file. A 0.39 GB IQ1_S file
   holds 1958 MiB on the card.
2. **Phi-3 and Qwen3 also expand their output layer, although its format (Q6_K) has a packed kernel.** On Qwen3-1.7B that one
   matrix takes 594 of the 1660 MiB held; packed it would take 260.
3. **Matrix sizes rounded up to the driver's 2 MiB pages match the memory held within 0.5% in all 18 files.** The other
   counts do not: file sizes read as low as 0.19 of it, and the unrounded sizes 0.77 on a fully packed TinyLlama.

No reading ran out of device memory, and none expanded weights during the forward pass.

## Formats that are expanded

| Format | Bytes a weight, file | On the device | Times larger |
|---|---:|---:|---:|
| IQ1_S | 0.195 | 2.0 | 10.2 |
| IQ1_M | 0.219 | 2.0 | 9.1 |
| IQ2_XXS | 0.258 | 2.0 | 7.8 |
| IQ2_XS | 0.289 | 2.0 | 6.9 |
| IQ2_S | 0.320 | 2.0 | 6.2 |
| IQ3_XXS | 0.383 | 2.0 | 5.2 |
| IQ3_S | 0.430 | 2.0 | 4.7 |
| IQ4_XS | 0.531 | 2.0 | 3.8 |
| Q4_1 | 0.625 | 2.0 | 3.2 |
| Q5_0 | 0.688 | 2.0 | 2.9 |
| Q5_1 | 0.750 | 2.0 | 2.7 |
| F16 | 2.000 | 2.0 | 1.0 |
| Q6_K, output layer of Phi-3 and Qwen3 only | 0.820 | 2.0 | 2.4 |

The reason is the format in every case but the last. The other possible reason, a row that is not a multiple of 256 weights,
occurs in no file here. Packed on the device: Q2_K 0.328, Q4_K 0.5625, Q4_0 and IQ4_NL 0.625, Q5_K 0.6875, Q6_K 0.875.

An IQ file mixes formats: its `attn_v`, its output layer and, in the smallest files, two `ffn_down` matrices are K-quants and stay
packed. `tensors.tsv` lists every file by tensor.

## Files

Medians of three; the three repetitions of each file held and peaked at the same figure. "Held" is what the load added,
"peak" the most reached in a 512-token prefill, both for Juno's own process. The four ratios are counts of the upload over
"held":

- **file**: the uploaded matrices at their size in the file;
- **rule**: what the `--gpu-layers auto` stop rule goes by: each layer at the dearest one before it, so nothing for the first
  layer, and nothing for the output layer in the LLaMA-family handler. Worked out from the matrix sizes, not read from the rule;
- **sizes**: the matrices at their size on the device;
- **pages**: the same, each matrix over 1 MiB rounded up to 2 MiB.

| File | Weights in FP16 | Bytes a weight, file | On the device | Held MiB | Peak MiB | file | rule | sizes | pages | Card free before MiB | after | lowest in prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama-3.2-1B-IQ4_NL` | 0% | 0.619 | 0.679 | 852 | 942 | 0.856 | 0.692 | 0.939 | 0.996 | 7481 | 6629 | 6539 |
| `Llama-3.2-1B.Q4_0` | 0% | 0.617 | 0.678 | 852 | 942 | 0.854 | 0.691 | 0.938 | 0.995 | 7545 | 6694 | 6604 |
| `tinyllama-1.1b.Q4_K_M` | 0% | 0.609 | 0.619 | 796 | 864 | 0.755 | 0.916 | 0.767 | 0.997 | 7544 | 6748 | 6680 |
| `Phi-3.5-mini-Q4_K_M` | 3% | 0.628 | 0.665 | 2496 | 2866 | 0.893 | 1.019 | 0.945 | 0.998 | 7511 | 5032 | 4664 |
| `Qwen3-1.7B-Q4_K_M` | 18% | 0.640 | 0.860 | 1660 | 1778 | 0.633 | 1.008 | 0.850 | 0.999 | 7531 | 5870 | 5722 |
| `Llama-3.2-1B.i1-IQ1_M` | 75% | 0.328 | 1.656 | 1958 | 2048 | 0.198 | 0.851 | 0.997 | 0.998 | 7481 | 5524 | 5443 |
| `Llama-3.2-1B.i1-IQ1_S` | 75% | 0.312 | 1.656 | 1958 | 2048 | 0.188 | 0.851 | 0.997 | 0.998 | 7608 | 5650 | 5560 |
| `Llama-3.2-1B.i1-IQ2_XS` | 75% | 0.379 | 1.656 | 1958 | 2048 | 0.228 | 0.851 | 0.997 | 0.998 | 7574 | 5635 | 5546 |
| `Llama-3.2-1B.i1-IQ2_XXS` | 75% | 0.355 | 1.656 | 1958 | 2048 | 0.214 | 0.851 | 0.997 | 0.998 | 7599 | 5624 | 5534 |
| `Llama-3.2-1B.i1-IQ2_M` | 77% | 0.411 | 1.702 | 2010 | 2094 | 0.241 | 0.855 | 0.998 | 0.999 | 7589 | 5523 | 5443 |
| `Llama-3.2-1B.i1-IQ2_S` | 77% | 0.389 | 1.702 | 2010 | 2094 | 0.228 | 0.855 | 0.998 | 0.999 | 7553 | 5556 | 5473 |
| `Llama-3.2-1B.i1-IQ3_S` | 77% | 0.515 | 1.741 | 2056 | 2140 | 0.295 | 0.836 | 0.998 | 0.999 | 7575 | 5465 | 5375 |
| `Llama-3.2-1B.i1-IQ3_XXS` | 77% | 0.448 | 1.702 | 2010 | 2094 | 0.263 | 0.855 | 0.998 | 0.999 | 7517 | 5446 | 5362 |
| `Llama-3.2-1B.i1-IQ4_XS` | 77% | 0.595 | 1.743 | 2060 | 2140 | 0.340 | 0.835 | 0.997 | 0.998 | 7455 | 5396 | 5384 |
| `Llama-3.2-1B.Q4_1` | 79% | 0.667 | 1.761 | 2078 | 2160 | 0.378 | 0.837 | 0.999 | 0.999 | 7546 | 5468 | 5402 |
| `Llama-3.2-1B.Q5_0` | 79% | 0.716 | 1.761 | 2078 | 2160 | 0.406 | 0.837 | 0.999 | 0.999 | 7576 | 5433 | 5352 |
| `Llama-3.2-1B.Q5_1` | 79% | 0.765 | 1.761 | 2078 | 2160 | 0.434 | 0.837 | 0.999 | 0.999 | 7512 | 5404 | 5321 |
| `TinyLlama-1.1B.f16` | 100% | 2.000 | 2.000 | 1974 | 2038 | 0.999 | 0.894 | 0.999 | 1.000 | 7545 | 5570 | 5506 |

`IQ2_S` in a file name is not the format: that file's matrices are IQ2_XS, and the IQ2_S format is in the IQ2_M file.

## Reading

- **Every layer went to the card in every file**, so nothing here shows a model that does not fit. The gaps matter there: for the
  Q4_1 file the rule leaves out 338 of 2078 MiB: the first layer (116 MiB), the output layer (220 MiB) and 2 MiB of other allocations.
- **Rounding is invisible on the Llama-3.2-1B fallback files**, whose FP16 matrices are whole multiples of 2 MiB: "sizes" reads
  0.997 to 0.999 there. A check of a budget on those files alone would pass without the rounding, and be 23% short on the packed
  TinyLlama file.
- **Expansion costs more than memory**: on the 13 files whose attention matrices are in FP16, the device-resident decode region
  declines ("this shard has no layer whose Q/K/V projections are all K-quant MMQ matrices on the device") and decoding takes the
  existing path. Its speed was not measured here.
- **`juno.WeightDequant` misses the Phi-3 and Qwen3 output layer**: it counted 0 on both files. Those handlers expand that matrix
  while reading the file, before the counted step. On the other fallback files its host count equals the matrices expanded. The
  device count, weights expanded during a matmul, was 0 in all 54 readings.

## Run

- Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB, driver 580.196.07), Linux,
  JDK 25. The card also drives the desktop. Clocks not pinned: these are memory figures. Taken 2026-12-24 UTC.
- Juno: working tree on `3837c57`, branch `98-packed-weight-matmul`, release 0.1.3, with the uncommitted change that gives Phi-3 and
  Qwen3 the upload stop rule; `juno-player-0.1.3-shaded.jar`, sha256 `487ac736036b9b1a...`. Defaults: `--mmq auto`, `--gpu-layers auto`.
- Harness: `scripts/bench/Fp16FallbackInventory.java --reps 3 --n-prompt 512`, one JVM per reading, one reading at a time.
- **Held and peak are the driver's figure for the process, not the card's free memory.** A trial that used free memory put an F16
  file at 1841 MiB, below the 1973 MiB of its weights: other programs' use of the card moved by over 100 MiB during the load.
  The free-memory columns are for reading only. The stop rule itself goes by free memory, so it is exposed to the same movement.
- CUDA only. No AMD device was available.

Files: `results.tsv` (the 54 readings), `tensors.tsv` (matrices by file, tensor, format and residency), `summary.md` (the tool's own
table).
