# LoRA perf compare — 20261212T091135Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=cpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| eb895c4 | eb895c4 | 736000 | 49066.666667 | 15 | 0.878183 | 0.0 | true |
| HEAD | 195cc1e | 785000 | 52333.333333 | 15 | 0.810560 | 0.0 | true |

## Comparison

- baseline: eb895c4 (eb895c4)
- current: HEAD (195cc1e)
- train_total_ms ratio: 1.0665760869565217
- train_ms_per_pass ratio: 1.0665760869424825
- playback_tps ratio (wall): 0.9229966874785778
- status: **ok**

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
