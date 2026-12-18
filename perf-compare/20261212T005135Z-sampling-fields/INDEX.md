# Sampling fields (`logit_bias`, `n`): pinned CPU A/B and the several-choices timing

**Purpose.** Two gates for the change that adds `logit_bias` and `n` (several choices) to every generating surface
(`85-sampling-fields`):

1. **Absent fields cost nothing.** With neither field in a request, decode (tg) t/s >= 0.98x the base and no added
   allocation per token; the standing gate's prefill (pp) >= 0.95x, allocation <= 1.10x, in-span GC pause <= 1.25x or
   <= 5 ms, dispersion <= 15%.
2. **Several choices batch.** One `n = 4` request against four sequential requests, `--parallel 4`, 128 tokens, median
   of five: <= 0.95x on the CPU (CPU static batching itself gains about 1.14x, kit reference run
   `20261104T173942Z-kit-reference`), <= 0.6x on a GPU (not covered here: no GPU Juno can use on this host).

**Pinned.** Governor `performance` on all 16 threads, turbo off (`ab.sh` refuses to start otherwise). One session,
A and B alternating round by round (A, B, A, B, A, B), the machine idle.

**Builds.** A = the `release-0.1.3` base (`eb895c42`), B = the change's working tree. One kit build; A and B share the
kit's classes and swap only the `cab.ml` jars (A built with `mvn package` from `git archive eb895c42`). Host: Intel
Core i5-1240P (12 cores, 16 threads, AVX2), 15.3 GiB, Linux x86_64, JDK 25.0.5.1, CPU only.

**Command:** `ab.sh` (`AB_DIR` = the working directory of the two classpaths): per round and side, one fresh JVM per
model running the kit's `ThroughputProbe` (`cpu.throughput.<model>.128`: 128-token prompt for prefill, 64 generated
tokens for generation, medians of 3 repetitions, `-Xms = -Xmx`, pre-touch). `score.py` takes the median of the three
rounds' medians.

## Gate 1: throughput and allocation, B over A

| Model | pp A | pp B | pp B/A | tg A | tg B | tg B/A | alloc/token A | alloc/token B | alloc B/A | GC ms A / B | spread | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TinyLlama 1.1B Q4_K_M | 37.08 | 37.02 | **0.998** | 12.09 | 12.41 | **1.027** | 394 KiB | 402 KiB | **1.021** | 0.00 / 0.00 | 3.8% | PASS |
| Qwen2.5-3B Q4_K_M | 13.46 | 13.49 | **1.003** | 4.42 | 4.50 | **1.020** | 1,325 KiB | 1,323 KiB | **0.998** | 0.00 / 0.00 | 3.2% | PASS |
| Phi-3.5-mini Q4_K_M | 11.00 | 11.06 | **1.005** | 3.28 | 3.24 | **0.990** | 449 KiB | 448 KiB | **0.997** | 0.00 / 0.00 | 5.1% | PASS |
| Mistral 7B v0.1 Q4_K_M | | | | | | | | | | | | not measured |

Mistral 7B was not measured: all six runs (three rounds, both sides) were ended by the operating system for memory
(exit 137): a 9 GiB pre-touched heap plus the 4 GiB mapped model file do not fit in this host's 15.3 GiB beside the
desktop. It needs a larger host.

The TinyLlama allocation ratio (1.021) is round-to-round variation, not an added allocation: with neither field set
the bias step returns on an empty bias without allocating, and an unpinned six-pair TinyLlama run the same night gave a
per-pair median of 0.992.

## Gate 2: several choices against sequential requests (kit probe)

`sampling-fields.tinyllama`, on mains power: 36 of 36 checks pass (local mode, a pipeline cluster and a tensor
cluster run the same request checks). Timing, CPU, `--parallel 4`, 128 tokens:

| | rounds (ms) | median |
|---|---|---|
| one `n = 4` request | 23795, 24333, 24129, 24174, 24304 | 24175 ms |
| four sequential requests | 28348, 28240, 28645, 28337, 28683 | 28349 ms |
| ratio | | **0.853** (bound 0.95) |

## Absent fields: output identical to the base

`byte-check.sh`: the base and the candidate player jar, each as a local CPU server on TinyLlama, answer the same three
requests without `logit_bias` or `n`: a greedy chat completion, a seeded stochastic one (temperature 0.9, seed 42) and
a greedy native `/v1/inference`. The replies (choices, usage, native text and token count) are byte-identical, 561
bytes on both sides (`byte-check-replies.jsonl`).

## Verdict

**PASS, CPU lane**, three of the four sweep models; Mistral 7B and the GPU lane are not covered by this run.

Files: `runs/<side><round>-<model>.json` (each probe report), `results.tsv` (each round's medians), `kit/` (the
several-choices probe's report and the kit's `SUMMARY.txt`).

## Tools (2026-12-14)

The kit carries no Python. `score.py` removed; the JSON one-liners in `byte-check.sh` now use `jq` (same comparison). The originals are in the `juno-test-kit` git history (before 2026-12-14); the published readings above are unchanged.
