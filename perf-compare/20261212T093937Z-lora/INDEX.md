# LoRA perf compare — 20261212T093937Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=cpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| eb895c4 | eb895c4 | 737000 | 49133.333333 | 15 | 0.881501 | 0.0 | true |
| HEAD | 195cc1e | 786000 | 52400.000000 | 15 | 0.811218 | 0.0 | true |

## Comparison

- baseline: eb895c4 (eb895c4)
- current: HEAD (195cc1e)
- train_total_ms ratio: 1.0664857530529173
- train_ms_per_pass ratio: 1.0664857530601526
- playback_tps ratio (wall): 0.9202689503471919
- status: **ok**

Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).

Run with `JUNO_MMAP_WEIGHTS=on` in the environment: the current side reads mapped weights; the baseline build has no such option and ignores it.
