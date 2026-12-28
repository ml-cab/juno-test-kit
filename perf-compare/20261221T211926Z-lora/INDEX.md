# LoRA perf compare — 20261221T211926Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=cpu · scenario: train-qa name recall · JFR `40m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| HEAD rep 1 | 17b26a1 | 738000 | 56769.230769 | 13 | 0.809529 | 4.000962548369117 | true |
| HEAD rep 2 | 17b26a1 | 735000 | 56538.461538 | 13 | 0.681862 | 3.6416716230363706 | true |
| HEAD rep 3 | 17b26a1 | 719000 | 55307.692308 | 13 | 0.773566 | 3.890540044890996 | true |
| **median of 3** | 17b26a1 | 735000 | 56538.461538 | 13 | 0.773566 | 3.890540044890996 | true |

(The script wrote the median row twice; the three repetitions above come from `current-rep<N>.json`.)

## Run

Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB, not used), Linux, JDK 25.
Clocks pinned by hand: performance governor, turbo off. Juno `17b26a1` (branch `88-tokenizer-fidelity`, release 0.1.3):
LoRA training stops when the mean loss over every scored token of a pass reaches the QA target, now `0.5`
(`LORA_PERF_LOSS_TARGET`); TinyLlama's merges ranked by the file's merge list, so the four training phrasings are 136 tokens
per pass (138 before). Each repetition: 13 passes, 78 optimizer updates, pass mean `0.4678` at stop (`TARGET_REACHED`),
reply `My name is Juno`. JFR `40m` covers the whole run, playback included. Run 2026-12-21 UTC. This run is the new pinned
CPU baseline for train ms per pass; its playback row is NOISY (below).

## Scored against the last published CPU run

Reference: [`20261212T091135Z-lora`](../20261212T091135Z-lora/), its current build `195cc1e` (and its baseline `eb895c4`),
one run each, clocks not pinned (turbo on). Thresholds from `compare-lora.sh`: train ms per pass <= 1.25x, playback t/s
>= 0.80x. Total train ms is not compared: the pass count moved from 15 to 13 with the stop rule and the target.

| Metric | This run (median of 3) | `195cc1e` | Ratio | `eb895c4` | Ratio | Threshold | Status |
|---|---:|---:|---:|---:|---:|---|---|
| Train ms per pass | 56538 | 52333 | 1.080 | 49067 | 1.152 | <= 1.25 | PASS |
| Playback t/s (wall) | 0.774 | 0.811 | 0.954 | 0.878 | 0.881 | >= 0.80 | NOISY, not scored |
| Train total ms (13 vs 15 passes) | 735000 | 785000 | 0.936 | 736000 | 0.999 | not compared | |

Dispersion: train ms per pass 55308 to 56769 (2.6% of the median), under 15%. Playback 0.682 to 0.810 t/s, 16.5% of the
median: over 15%, so the row is NOISY and not scored (dispersion rule). For reading only: the slowest repetition is 0.841x
of `195cc1e` and 0.776x of `eb895c4`. Playback is 7 tokens (8.6 to 10.3 s).

Per pass, from the REPL's progress line (pass 1 is the warm-up pass):

| Run | Pass 1 ms | Passes 2 to N, median ms | Min | Max |
|---|---:|---:|---:|---:|
| this run, rep 1 / 2 / 3 | 53351 / 57214 / 58674 | 53425.5 / 56452 / 55689 | 51140 | 87776 |
| `195cc1e` | 54174 | 52234 | 51748 | 52972 |
| `eb895c4` | 50781 | 49096 | 48651 | 49246 |

One pass of repetition 1 took 87.8 s, against 52 to 54 s for its others; that repetition's ms per pass is still within 0.5%
of the median. The steady passes are 1.066x those of `195cc1e`. Measurement boundaries between the two runs, each named,
none separated here: clocks pinned with turbo off now, turbo on then (slower now); 136 tokens per pass now, 138 then
(faster now, at most 1.4%); JFR recording through playback now, while on 12 December the `10m` recording ended during
training (`tps_jfr` 0.0 there); median of three now, one run then.

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
