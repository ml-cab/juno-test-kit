# The GPU memory a model takes when it answers through a LoRA adapter

With `--lora-play`, Juno kept the model's weights on the GPU at 4 bytes each (2 where that did not fit), even for formats it keeps
packed when no adapter is loaded. Now an adapter changes nothing about that: weights stay packed where a packed GPU kernel exists and
take 2 bytes each elsewhere. This run compares the two builds on three models.

**PASS.** The bars: at most 1.05x the memory the same file takes without an adapter; generation and prompt speed at least 0.95x the
build before; the reply unchanged, or mean NLL at most 1.01x.

| File | Without an adapter MiB | Before MiB | Now MiB | Now / without | Generation before, tokens/s | Now | Ratio | Prompt before, tokens/s | Now | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama-3.2-1B.Q4_1` | 2418 | 4052 | 2218 | 0.92 | 25.5 | 31.8 | 1.25 | 32.2 | 117.7 | 3.66 |
| `Qwen3-1.7B.Q4_K_M` | 1578 | 5494 | 1180 | 0.75 | 9.3 | 11.1 | 1.19 | 10.5 | 13.9 | 1.32 |
| `Phi-3.5-mini.Q4_K_M` | 2770 | 7030 | 2422 | 0.87 | 13.0 | 22.1 | 1.70 | 13.7 | 20.5 | 1.50 |

- Memory is what the driver reports for Juno's own process after the replies. It is below the figure without an adapter because
  with one, attention runs on the CPU, and so does the output layer of Phi-3 and Qwen3.
- "Before" and "now" are medians of three rounds, the two builds alternating. In every column the slowest new round is faster than the
  fastest old one. "Without an adapter" is one run.
- Phi-3.5-mini did not fit at 4 bytes a weight: the old build tried, then took 2 bytes, which left about 1 GiB of the card free.
  Loading it now takes 5 s, from 30 s.

## The replies

| File | Reply | Mean NLL before | Now | Ratio |
|---|---|---:|---:|---:|
| `Llama-3.2-1B.Q4_1` | changed from two thirds in | 3.64089 | 3.64089 | 1.0000 |
| `Qwen3-1.7B.Q4_K_M` | changed from a fifth in | 3.38216 | 3.38479 | 1.0008 |
| `Phi-3.5-mini.Q4_K_M` | same | 2.52717 | 2.52616 | 0.9996 |

Mean NLL is over 699 predictions of one English text (a chapter of the user documentation), one run each, through the adapter. The weights
are rounded differently, to 2 bytes for the Q4_1 file; the packed kernels round activations to 8 bits, as they do without an adapter.

## What an adapter still costs

Answering through an adapter remains much slower than without one, above all on the prompt:

| File | Prompt without, tokens/s | With | Generation without, tokens/s | With |
|---|---:|---:|---:|---:|
| `Llama-3.2-1B.Q4_1` | 1098.7 | 117.7 | 43.6 | 31.8 |
| `Qwen3-1.7B.Q4_K_M` | 999.4 | 13.9 | 75.2 | 11.1 |
| `Phi-3.5-mini.Q4_K_M` | 237.3 | 20.5 | 57.6 | 22.1 |

Attention runs on the CPU, and Phi-3 and Qwen3 read the prompt one token at a time. A merged model (`./juno merge`) has neither cost.
Weights that do not fit on the card still go to the CPU all together, not layer by layer.

## Run

- Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB, driver 580.196.07), Linux,
  JDK 25. The card also drives the desktop. Clocks not pinned. Taken 2026-12-25 UTC.
- One JVM per reading, `-Xmx12g`: load, a short warm-up reply, one reply of 1 token to time the prompt (443, 225 and 82 tokens), then one of
  96 (48 on Phi-3.5) greedy tokens; generation is the second time less the first.
- Adapters: rank 8 on Q and V for Phi-3.5 and Qwen3, small random values; the one for Llama-3.2-1B was trained on that file.
- Builds: `3837c57` with the uncommitted changes of ticket #98, without and with the playback change (and BF16 support, which none of these files uses).
- `results.tsv`: every reading. `nll.tsv`: the NLL runs.
