# Vision perf compare — 20261210T091152Z

Model: `moondream2-q5_k.llamafile` · backend=gpu · prefill=`single` · prompt: *What is in this image?* · max_tokens=32 · JFR `30m`

| ref | commit | prompt tok | latency ms | prefill ms | decode tps | status |
|-----|--------|----------:|-----------:|-----------:|-----------:|:------:|
| origin/release-0.1.3 | eb895c4 | 741 | 179733 | 1421.929246 | 2.8505501767214305 | success |
| HEAD | eb895c4 | 741 | 191165 | 1489.239968 | 3.468386340478007 | success |

## Comparison

- baseline: origin/release-0.1.3 (eb895c4)
- current: HEAD (eb895c4)
- latency_ms ratio: 1.0636054592089377
- prefill_ms ratio: 1.0473376029006722
- decode tps ratio: 1.2167427778686508
- status: **ok**

Decode tps prefers `juno.TokenProduced.tps` from JFR when present; latency from `x_juno_latency_ms`.
Prefill: `juno.ForwardPass.prefill.total_ms` (vision+text). Default launch uses `--prefill single` for caption quality.
