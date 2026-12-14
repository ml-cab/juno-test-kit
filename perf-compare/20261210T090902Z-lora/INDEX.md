# LoRA perf compare — 20261210T090902Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=gpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| origin/release-0.1.3 | eb895c4 | 42000 | 2800.000000 | 15 | 8.244994 | 36.14437485961525 | true |
| HEAD | eb895c4 | 42000 | 2800.000000 | 15 | 10.479042 | 34.4353772040544 | true |

## Comparison

- baseline: origin/release-0.1.3 (eb895c4)
- current: HEAD (eb895c4)
- train_total_ms ratio: 1
- train_ms_per_pass ratio: 1
- playback_tps ratio (wall): 1.2709581110671517
- status: **ok**

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
