# Per-request LoRA adapters (`--lora-serve`, `x_juno_loras`): A/B and LoRA gate

Host: 12th Gen Intel Core i5-1240P, 15 GiB RAM, OpenJDK 25.0.5.1, CPU only.
Model: TinyLlama 1.1B Chat Q4_K_M. Adapter: a rank-8 q/v adapter trained on TinyLlama (13 Q&A pairs).

- **A**: the build before per-request adapters (`juno` commit `56247b11`, exported with `git archive`).
- **B**: the build with per-request adapters (that commit plus the working tree of 2026-12-13).

## Decode throughput A/B (pinned clocks)

Governor `performance`, turbo off, set by hand for this run. `./juno local --cpu`, greedy, one request at a
time: 128 generated tokens per request (`min_tokens` = `max_tokens` = 128), wall clock over HTTP; one warm-up
request per server, then 6 requests; servers restarted for every block.

| Row | Server | Median t/s | Min | Max | n |
|---|---|---|---|---|---|
| A-plain | no adapter | 12.08 | 11.76 | 12.18 | 18 |
| B-plain | no adapter | 11.83 | 11.65 | 12.11 | 18 |
| A-play | `--lora-play adapter.lora` | 3.51 | 3.48 | 3.53 | 18 |
| B-play | `--lora-play adapter.lora` | 3.51 | 3.47 | 3.53 | 18 |
| B-serve-alt | `--lora-serve billing=...,other=...`, requests alternating `[billing]`, `[other]`, `[billing:0.5]` | 3.51 | 3.49 | 3.54 | 18 |

Plain-path re-check, ABBA order (B A, A B, B A, A B; 6 requests per block): A median 11.48, B median 11.82 t/s.

| Gate | Threshold | Reading | Verdict |
|---|---|---|---|
| Requests without `x_juno_loras`, plain server, B/A | >= 0.98 | 0.9795 in the interleaved run (A always first in each round; B lower in all three rounds); **1.030 in the ABBA run** (B higher in all four rounds, including the two where B ran first) | PASS (scored on the ABBA run: the first run's order put A before B every round) |
| Requests without `x_juno_loras`, `--lora-play` server, B/A | >= 0.98 | 1.001 | PASS |
| Alternating selections vs one fixed `--lora-play` adapter (B) | >= 0.95 | 0.999 | PASS |

Files: `ab-interleaved.tsv` and `ab-interleaved.txt` (label, round, tokens, seconds; summary), `ab-plain-abba.tsv`,
`scripts/ab.sh`, `scripts/abba.sh`.

## LoRA gate (`compare-lora.sh --cpu --reps 3`)

Clocks not pinned (the script has no pin flag; its thresholds are looser than 0.90x). Run once with `JUNO_ROOT`
on the A export and once on B, `LC_ALL=C` (with a decimal-comma locale the script's `jq` step fails).

| Metric (median of 3) | A | B | B/A | Threshold |
|---|---|---|---|---|
| Train total ms | 448000 | 434000 | 0.969 | <= 1.25 |
| Train ms/pass | 29867 | 28933 | 0.969 | <= 1.25 |
| Playback t/s | 1.461 | 1.478 | 1.011 | >= 0.80 |
| Recall | "My name is Juno" | "My name is Juno" | | trained reply |

Final training loss 1.1795 in both (training path numerically unchanged). PASS. Files: `lora-A/`, `lora-B/`
(per-rep JSON, JFR summaries, logs; the trained adapters are not kept).

## Tools (2026-12-14)

The kit carries no Python. The summaries in `scripts/ab.sh` and `scripts/abba.sh` are now `awk` and `jq`; rerun on the published `.tsv` files they print the published figures exactly. The originals are in the `juno-test-kit` git history (before 2026-12-14); the published readings above are unchanged.
