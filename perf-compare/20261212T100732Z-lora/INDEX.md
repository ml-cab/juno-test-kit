# LoRA perf compare — 20261212T100732Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=gpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| eb895c4 | eb895c4 | 41000 | 2733.333333 | 15 | 11.200000 | 38.75840488606436 | true |
| HEAD | 195cc1e | 40000 | 2666.666667 | 15 | 11.764706 | 38.063598761922066 | true |

## Comparison

- baseline: eb895c4 (eb895c4)
- current: HEAD (195cc1e)
- train_total_ms ratio: 0.975609756097561
- train_ms_per_pass ratio: 0.975609756338489
- playback_tps ratio (wall): 1.0504201785714287
- status: **ok**

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
