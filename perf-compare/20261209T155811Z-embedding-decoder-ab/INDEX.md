# Decoder throughput and allocation, before and after the embedding encoders: pinned CPU A/B

**Purpose.** The standing throughput and allocation gate for the embedding-encoder change (`78-embedding-models`):
the change adds encoder classes and touches shared tokenizer and serving code, so decoder models must not move.
Gate: pp and tg >= 0.95x, allocation per token <= 1.10x, in-span GC pause <= 1.25x or <= 5 ms.

**Pinned.** Governor `performance`, turbo off (checked by `ab.sh` before it starts). One session, A and B
interleaved round by round (A, B, A, B, A, B), the machine idle; the kit sampled other programs at under 1% of the CPU.

**Builds.** A = `v0.1.2` (`4aa88ca4`), B = `1d23eb9a` (the embedding-encoder commit), each in its own worktree and
built by the kit from its own root. Host: Intel Core i5-1240P (12 cores, 16 threads, AVX2), 15.3 GiB, Linux x86_64,
JDK 25.0.5.1, CPU only (no GPU Juno can use on this host: the GPU lane needs another host).

**Command:** `ab.sh` (copied here): three rounds of

```bash
JUNO_ROOT=<worktree A|B> ./juno-kit.sh --probes cpu.throughput.{tinyllama,qwen2.5-3b,phi-3.5-mini,mistral-7b}.128 --yes
```

Each probe: 128-token prompt for prefill, 64 generated tokens for generation, medians of 3 repetitions. Cells below
are the median of the three rounds' medians.

## Throughput and allocation, B over A

| Model | pp A | pp B | pp B/A | tg A | tg B | tg B/A | alloc/token A | alloc/token B | alloc B/A |
|---|---|---|---|---|---|---|---|---|---|
| TinyLlama 1.1B Q4_K_M | 37.02 | 37.86 | **1.023** | 12.54 | 12.60 | **1.005** | 398 KiB | 400 KiB | **1.007** |
| Qwen2.5-3B Q4_K_M | 13.63 | 13.57 | **0.995** | 4.52 | 4.49 | **0.992** | 1,334 KiB | 1,327 KiB | **0.995** |
| Phi-3.5-mini Q4_K_M | 11.05 | 11.14 | **1.008** | 3.32 | 3.31 | **0.998** | 447 KiB | 447 KiB | **1.000** |
| Mistral 7B v0.1 Q4_K_M | 5.99 | 5.89 | **0.984** | 2.21 | 2.17 | **0.984** | 482 KiB | 482 KiB | **1.000** |

GC pause in the token span: none on either side except Qwen2.5-3B generation, max 6.01 ms (A) and 4.74 ms (B).
Spread across the three rounds' medians: at most 2.8% (A) and 3.6% (B), well under the 15% dispersion rule.

## Verdict

**PASS, CPU lane.** Lowest ratio 0.984 (Mistral 7B, both pp and tg; within the round-to-round spread), allocation
at most 1.007x, GC pause below A's. The GPU lane is not covered by this run.

Files: `A1..A3`, `B1..B3` (each round's `SUMMARY.txt` and probe JSON), `results.tsv` (every repetition).
