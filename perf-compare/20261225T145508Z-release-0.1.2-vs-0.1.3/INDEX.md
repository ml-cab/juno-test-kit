# Juno 0.1.2 against the 0.1.3 branch with the tokenizer and retrieval changes, CPU and GPU

**Purpose.** Repeat of [`20261225T133156Z-release-0.1.2-vs-0.1.3`](../20261225T133156Z-release-0.1.2-vs-0.1.3/INDEX.md)
after the branch gained #88 (tokenizer fidelity) and #99 (retrieval). Reported, not a gate.

**Result.** No slowdown on either path; the ratios agree with the first run. On Q2_K the greedy text now differs from
0.1.2.

**Builds.** Both built from `git archive` exports, `mvn package -DskipTests`.
- A: tag `v0.1.2` (`4aa88ca4`); shaded jar sha256 `eeac92d672407c57`.
- B: branch `release-0.1.3` at `accfedd0`, not tagged; shaded jar sha256 `9101a95a14b26f24`.

**Host, method, harness, model files.** As the first run: Intel Core i7-8550U, 8 GB RAM, NVIDIA GeForce MX150 2 GB,
Linux 6.17, Corretto 25.0.2; `Ab.java` of that entry (`--gpu` in place of `--cpu` for the GPU lane). Wall clock over
HTTP, no JFR.

**Pinned.** CPU yes: governor `performance`, turbo off (1.8 GHz). GPU clocks not locked.

## Medians

| Lane | Runs per side | pp A | pp B | x | tg A | tg B | x | load A s | load B s | x | peak RSS A MB | peak RSS B MB | x |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU Q4_K_M | 3 | 17.62 | 18.48 | 1.049 | 5.32 | 5.50 | 1.034 | 5.81 | 5.21 | 0.897 | 2003 | 1546 | 0.772 |
| GPU Q4_K_M | 3 | 360.73 | 386.64 | 1.072 | 37.65 | 37.84 | 1.005 | 6.96 | 6.81 | 0.979 | 1923 | 1909 | 0.993 |
| GPU Q2_K | 3 | 204.72 | 363.55 | 1.776 | 13.97 | 28.52 | 2.041 | 14.90 | 8.88 | 0.596 | 3301 | 1713 | 0.519 |

Minimum and maximum of every figure are in the `*-summary.txt` files, every run in the `.csv` files.

## Notes

- Q2_K text: B differs from A on the GPU here, and on the CPU in a separate single request. At `b8c85425` the two sides
  agreed, so the change arrived with #88 or #99; the likely cause is #88, which tokenizes TinyLlama as it was trained. The
  prompt token count is the same (22). Q4_K_M text is still equal.
- A tokenizer change is a measurement boundary for prefill figures.
- One B run (GPU Q4_K_M, round 1) ended with the CPU reading 400 MHz, with no visible effect on its figures.
- CPU Q2_K was not repeated.
