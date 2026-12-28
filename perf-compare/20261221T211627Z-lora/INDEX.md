# LoRA perf compare — 20261221T211627Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=gpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| HEAD rep 1 | 17b26a1 | 37000 | 2846.153846 | 13 | 11.290323 | 37.35669607159151 | true |
| HEAD rep 2 | 17b26a1 | 37000 | 2846.153846 | 13 | 11.666667 | 38.11705702471823 | true |
| HEAD rep 3 | 17b26a1 | 36000 | 2769.230769 | 13 | 11.456628 | 38.251344674382715 | true |
| **median of 3** | 17b26a1 | 37000 | 2846.153846 | 13 | 11.456628 | 38.11705702471823 | true |

(The script wrote the median row twice; the three repetitions above come from `current-rep<N>.json`.)

## Run

Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB), Linux, JDK 25.
Clocks pinned by hand: performance governor, turbo off (the GPU clock is not locked; this consumer GPU refuses it).
Juno `17b26a1` (branch `88-tokenizer-fidelity`, release 0.1.3): LoRA training stops when the mean loss over every scored
token of a pass reaches the QA target, now `0.5` (`LORA_PERF_LOSS_TARGET`); TinyLlama's merges ranked by the file's merge
list, so the four training phrasings are 136 tokens per pass (138 before). Each repetition: 13 passes, 78 optimizer
updates, pass mean `0.4678` at stop (`TARGET_REACHED`), reply `My name is Juno` (backend: resident CUDA matmuls only,
`juno.MatVec.backend.cuda_resident*` in the JFR summary). Run 2026-12-21 UTC. This run is the new pinned GPU baseline.

## Scored against the last published GPU run

Reference: [`20261212T100732Z-lora`](../20261212T100732Z-lora/), its current build `195cc1e` (and its baseline `eb895c4`),
one run each, clocks not pinned (turbo on). Thresholds from `compare-lora.sh`: train ms per pass <= 1.25x, playback t/s
>= 0.80x. Total train ms is not compared: the pass count moved from 15 to 13 with the stop rule and the target.

| Metric | This run (median of 3) | `195cc1e` | Ratio | `eb895c4` | Ratio | Threshold | Status |
|---|---:|---:|---:|---:|---:|---|---|
| Train ms per pass | 2846 | 2667 | 1.067 | 2733 | 1.041 | <= 1.25 | PASS |
| Playback t/s (wall) | 11.457 | 11.765 | 0.974 | 11.200 | 1.023 | >= 0.80 | PASS |
| Train total ms (13 vs 15 passes) | 37000 | 40000 | 0.925 | 41000 | 0.902 | not compared | |

Dispersion: train ms per pass 2769 to 2846 (2.7% of the median), playback 11.290 to 11.667 t/s (3.3%); both under 15%.

Per pass, from the REPL's progress line (pass 1 is the warm-up pass):

| Run | Pass 1 ms | Passes 2 to N, median ms | Min | Max |
|---|---:|---:|---:|---:|
| this run, rep 1 / 2 / 3 | 3609 / 3682 / 3499 | 2837.5 / 2826 / 2773 | 2769 | 2856 |
| `195cc1e` | 3282 | 2677 | 2662 | 2695 |
| `eb895c4` | 3591 | 2671.5 | 2662 | 2719 |

The steady passes are 1.056x those of `195cc1e`. Measurement boundaries between the two runs, each named, none
separated here: clocks pinned with turbo off now, turbo on then (slower CPU-side work now); 136 tokens per pass now, 138
then (faster now, at most 1.4%); median of three now, one run then.

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
