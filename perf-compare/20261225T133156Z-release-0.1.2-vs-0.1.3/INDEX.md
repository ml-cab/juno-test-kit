# Juno 0.1.2 against 0.1.3 (in progress) on a 2 GB laptop GPU host, CPU and GPU

**Purpose.** Compare the 0.1.2 release with the current 0.1.3 release branch. Reported, not a gate: this is not
`run-gate.sh` (the host has no `jq` and no reference tool), and it covers one model, TinyLlama 1.1B, in two formats.

**Result.** No slowdown on either path. Q2_K on the GPU gains most: generation 2.04x, prefill 1.69x. Greedy text was
identical between the sides in every lane.

**Builds.** Both built from `git archive` exports, `mvn package -DskipTests`.
- A: tag `v0.1.2` (`4aa88ca4`); shaded jar sha256 `eeac92d672407c57`.
- B: branch `release-0.1.3` at `b8c85425`, not tagged; shaded jar sha256 `d3a1a46ef3b52fb2`.

**Host.** Intel Core i7-8550U (4 cores, 8 threads), 8 GB RAM, NVIDIA GeForce MX150 2 GB (driver 535.288.01, CUDA 12),
Linux 6.17, Corretto 25.0.2.

**Pinned.** CPU yes: governor `performance`, turbo off (1.8 GHz). GPU clocks not locked.

**Method.** `Ab.java` in this directory: a fresh engine per run, order A B, B A, alternating; `-Xmx3g`, `--local`, static
schedule, defaults otherwise. Each run: two warmups, then two measured requests per figure. Prefill: 128 prompt tokens, one
generated, a different first word each time. Generation: 64 tokens from a short prompt. Rates are wall clock over HTTP, no
JFR, so they are not comparable with the JFR figures of other entries. The committed `Ab.java` is the CPU lane; the GPU lane
replaces `--cpu` with `--gpu`.

## Medians

| Lane | Runs per side | pp A | pp B | x | tg A | tg B | x | load A s | load B s | x | peak RSS A MB | peak RSS B MB | x |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU Q4_K_M | 4 | 17.46 | 18.28 | 1.047 | 5.33 | 5.43 | 1.020 | 5.78 | 5.17 | 0.895 | 2024 | 1514 | 0.748 |
| CPU Q2_K | 3 | 1.13 | 1.19 | 1.047 | 1.09 | 1.14 | 1.042 | 7.35 | 7.42 | 1.010 | 1631 | 1207 | 0.740 |
| GPU Q4_K_M, first | 4 | 362.92 | 379.51 | 1.046 | 37.61 | 37.94 | 1.009 | 6.80 | 6.77 | NOISY | 1936 | 1914 | 0.988 |
| GPU Q4_K_M, repeat | 3 | 359.42 | 378.27 | 1.052 | 37.55 | 37.71 | 1.004 | 6.95 | 6.85 | 0.987 | 1933 | 1907 | 0.986 |
| GPU Q2_K | 3 | 204.90 | 345.46 | 1.686 | 14.00 | 28.56 | 2.040 | 14.78 | 8.71 | 0.590 | 3300 | 1717 | 0.520 |

Minimum and maximum of every figure are in the `*-summary.txt` files, every run in the `.csv` files.

## Notes

- The first GPU Q4_K_M set has one B load of 13.8 s, and the CPU read 400 MHz at the end of that run, so the set was
  repeated. One B run of the repeat also ended at 400 MHz, with no visible effect on its figures.
- Likely causes, not isolated here: 0.1.3 keeps Q2_K weights packed on CUDA, and maps the model file by default.
- Not covered: LoRA training, vision, larger models, allocation and GC.

Model files (sha256): Q4_K_M `72143b484d2d5434`, Q2_K `030a469a63576d59`.
