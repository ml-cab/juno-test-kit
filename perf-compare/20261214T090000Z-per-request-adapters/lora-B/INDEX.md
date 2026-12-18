# LoRA perf compare — 20261214T080909Z

Model: `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` · backend=cpu · scenario: train-qa name recall · JFR `10m`

| ref | commit | train ms | ms/pass | passes | playback tps (wall) | tps_jfr | recall |
|-----|--------|----------:|--------:|-------:|---------------------:|--------:|:------:|
| HEAD | 56247b11 | 434000 | 28933.333333 | 15 | 1.477729 | 7.520695374324111 | true |
| HEAD | 56247b11 | 434000 | 28933.333333 | 15 | 1.477729 | 7.520695374324111 | true |


Train timings from REPL log. Playback gate uses wall-clock tokens/ms (REPL `Generated` line).
`juno.TokenProduced.tps` is informational only here (short decode after train; GC spikes dominate first→last span).
