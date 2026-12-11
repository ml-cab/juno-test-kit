# LoRA perf compare — 20261210T083537Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=cpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| origin/release-0.1.3 | eb895c4 | 844000 | 56266.666667 | 15 | 0.790157 | 0.0 | true |
| HEAD | eb895c4 | 987000 | 65800.000000 | 15 | 0.685267 | 0.0 | true |

## Comparison

- baseline: origin/release-0.1.3 (eb895c4)
- current: HEAD (eb895c4)
- train_total_ms ratio: 1.169431279620853
- train_ms_per_pass ratio: 1.1694312796139252
- playback_tps ratio (wall): 0.8672542292227999
- status: **ok**

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
