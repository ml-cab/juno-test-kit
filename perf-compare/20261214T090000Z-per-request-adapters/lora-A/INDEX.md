# LoRA perf compare — 20261214T074542Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=cpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| HEAD | unknown | 448000 | 29866.666667 | 15 | 1.461073 | 7.37710334882559 | true |
| HEAD | unknown | 448000 | 29866.666667 | 15 | 1.461073 | 7.37710334882559 | true |


Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
