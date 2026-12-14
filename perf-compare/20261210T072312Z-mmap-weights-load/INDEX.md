# Mapped weight loading (`--mmap-weights on`) against read-and-copy, llama-1-30b Q4_K_M, CPU

Run 2026-12-10 07:23-08:05 UTC. Three interleaved rounds; each round: read-and-copy cold, mapped cold,
read-and-copy warm, mapped warm with a second JVM on the same file.

- Host: Intel Xeon E5-1650 v2 (12 threads, AVX, no AVX2), 62 GiB RAM, model on a SATA SSD reading 104 MB/s
  cold. Clocks not pinned (no prompt-free sudo); 12 CPU threads; `-Xms512m -Xmx32g` (the launcher's derived
  heap for this file) on both sides.
- Model: `llama-1-30b.Q4_K_M.gguf`, 19,621,140,384 bytes.
- Read-and-copy (A): Juno at the 0.1.3 release-branch head `eb895c4`, shaded jar sha256 `4ac439802924c810...`.
- Mapped (B): the same tree with mapped weight loading, `--mmap-weights on`, jar sha256 `a35ae50a403fdcb5...`.
- Harness: `scripts/loading/mmap-load-medians.sh` driving `scripts/loading/mmap-load-bench.sh`: `--local --cpu`
  with the REST API, load = JVM start to the first answer of `GET /v1/models`, first request = one greedy
  one-token chat completion, memory sampled from `/proc/<pid>/status` every 250 ms, PSS from `smaps_rollup`.
  Cold = the file evicted from the page cache first (`dd iflag=nocache count=0`).

## Medians of three (min, max)

| Metric | Read-and-copy | Mapped | Change |
|---|---|---|---|
| Load to ready, cold (s) | 179.15 (178.89, 220.11) | 5.51 (5.25, 5.70) | -96.9% |
| Time to first token, cold (s) | 214.71 (214.49, 254.17) | 222.50 (219.49, 228.64) | +3.6% |
| Load to ready, warm (s) | 22.95 (22.64, 34.27) | 5.56 (5.48, 5.92) | -75.8% |
| First request, warm (s) | 35.49 (34.09, 35.54) | 35.51 (34.99, 47.27) | +0.1% |
| Time to first token, warm (s) | 58.13 (57.04, 69.81) | 41.07 (40.47, 53.19) | -29.3% |
| Peak private (anonymous) memory, warm (MiB) | 33,782 (33,781, 33,785) | 3,185 (3,132, 3,295) | -90.6% |
| Peak resident memory, warm (MiB) | 33,853 (33,852, 33,856) | 21,855 (21,801, 21,965) | -35.4% |
| PSS of two JVMs on the file (MiB) | 67,692 (twice one load; two do not fit) | 25,222 | -62.7% |

Two read-and-copy JVMs on this file need about 66 GiB, more than the host has; the read-and-copy pair is twice
one load. The mapped pair: JVM B's PSS (12,698) plus JVM A's after B started (12,515), per round.

## Reading

- The cold first request of the mapped load reads the file from disk as the forward pass touches it; on this
  disk that alone takes about 189 s, so cold time to first token stays near the read-and-copy figure.
- The warm first request costs the same either way (prompt prefill on the CPU); mapping removes the load,
  which is 40% of the read-and-copy warm time to first token here.
- The mapped file's pages count in resident memory while the forward pass reads them; private memory is what
  the copy cost.

Files: `results.tsv` (every row), `first-runs.tsv` (the single runs taken before the medians).
