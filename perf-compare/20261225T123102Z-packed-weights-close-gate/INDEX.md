# Standing speed gate: before and after the change to how model weights are held on the GPU

Juno now announces and budgets the weights it has to expand on the GPU, keeps the output layer of Phi-3 and Qwen3 packed, reads BF16
files, and holds weights packed when it answers through a saved LoRA adapter. This is the standing gate on that change: generation,
prompt speed, memory allocation and garbage collection on four models, on the GPU and on the CPU, with clocks pinned.

**PASS: every bar met on both devices.** Generation 0.995x to 1.034x, prompt 0.996x to 1.033x, allocation per token at most 1.067x,
no garbage-collection pause while tokens were produced. Both builds gave the same text in every round.

| Bar, new build against the build before | Limit | GPU | CPU |
|---|---|---|---|
| Generation, tokens/s | >= 0.95x | 0.995 to 1.034 | 0.999 to 1.005 |
| Prompt, tokens/s | >= 0.95x | 0.996 to 1.013 | 0.999 to 1.033 |
| Allocation per token | <= 1.10x | 0.684 to 1.067 | 0.996 to 1.007 |
| Garbage-collection pause while producing tokens | <= 1.25x, or <= 5 ms | 0 ms | 0 ms |

## 1. GPU, 512-token prompt

| Model (Q4_K_M) | Prompt before | now | x | Generation before | now | x | Allocation x |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 3154 | 3169 | **1.005** | 162.0 | 163.1 | **1.007** | **1.067** |
| Qwen2.5-3B | 1257 | 1273 | **1.013** | 62.40 | 62.81 | **1.007** | **0.981** |
| Phi-3.5-mini | 908 | 904 | **0.996** | 58.93 | 60.91 | **1.034** | **0.684** |
| Mistral 7B | 566 | 567 | **1.002** | 39.86 | 39.67 | **0.995** | **1.000** |

## 2. CPU, 128-token prompt

| Model (Q4_K_M) | Prompt before | now | x | Generation before | now | x | Allocation x |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 36.81 | 36.98 | **1.004** | 12.29 | 12.34 | **1.004** | **1.000** |
| Qwen2.5-3B | 13.19 | 13.18 | **0.999** | 4.39 | 4.40 | **1.002** | **1.007** |
| Phi-3.5-mini | 10.53 | 10.60 | **1.006** | 3.27 | 3.28 | **1.005** | **0.996** |
| Mistral 7B | 5.47 | 5.65 | **1.033** | 2.21 | 2.21 | **0.999** | **0.997** |

## 3. How far to trust the readings

- Juno's rounds differ by at most 6.0% of their median (limit 15%). All 48 Juno results are complete, at the exact prompt length.
- **One allocation reading is missing.** TinyLlama on the GPU, new build, round 1 reads 0: the recording held one allocation sample per
  thread and the figure needs two. The other two rounds read 403,632 and 408,468 bytes per token against 378,240 before, so the median
  of three lies between them whatever the missing reading was: 1.067x to 1.080x, inside the limit of 1.10x.
- Allocation on Phi-3.5-mini moves between two levels (about 287,000 and 430,000 bytes per token) on the build before, so its 0.684x is
  not claimed as a saving.

## 4. Against the reference tool, same runs (reported, not gated)

| Model | GPU prompt | GPU generation | CPU prompt | CPU generation | Juno's CPU generation, share of the memory bandwidth |
|---|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 0.776 | 0.877 | 0.464 | not quoted | 19.5% |
| Qwen2.5-3B | 0.848 | 0.925 | 0.479 | 0.315 | 21.8% |
| Phi-3.5-mini | 0.777 | 1.047 | 0.545 | 0.281 | 18.5% |
| Mistral 7B | 0.854 | 1.104 | 0.479 | not quoted | 22.8% |

- A CPU ratio is quoted only when the reference tool's own readings are steady in this session and in the last pinned one
  ([`20261212T195824Z`](../20261212T195824Z-quant-coverage-close-regate-cpu/INDEX.md)). Its CPU generation on TinyLlama spread 28% in
  each, and on Mistral 7B 49% in the last one. `score.txt` holds the raw ratios.
- The last column is tokens/s times the file size, over this host's 42.4 GB/s.

## 5. Setup

- Host: Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, GeForce GTX 1080 8 GB (driver 580.196.07), Linux, OpenJDK 25.0.5.
- Before: juno `3837c57`, jar sha256 `2de60d425620eb07`. Now: the change on top of it, not yet committed, jar sha256 `112fb26249f9c5a3`.
- `scripts/gate/run-gate.sh`, started by `wait-and-run.sh` (request `READY`), both as in this repository at `69b7332`: the two builds alternate, three rounds, one measured request per round after two
  warm-up requests, 64 generated tokens, medians of three. CPU: governor `performance`, turbo off in all 12 runs.
- The GPU clock was set to 1911 MHz, but the card lowers it for power and temperature (up to 86 C): busy medians 1607 to 1822 MHz. That did
  not favour the new build: while generating, the two clocks are within 1.5% on every model (Phi-3.5-mini: 1809 MHz on both); on Mistral 7B's
  prompt the new build ran at the lower clock (1607 against 1658 MHz). On Qwen2.5-3B's prompt it ran 1.4% faster, about the 1.013x read there.
- LoRA training and image chat on the same two builds: [`20261225T102200Z`](../20261225T102200Z-packed-weights-lora-vision/INDEX.md).

Files: `score.txt`, `gate.log`, `gate.env`, `READY`, `hot-methods-gpu.txt`, `hot-methods-cpu.txt` and `ab/`: per run
(`<device>-<A before, B now>-<round>-`) the host, and per model the results of Juno and of the reference tool and
Juno's reply. User name, host name and home paths are replaced.
