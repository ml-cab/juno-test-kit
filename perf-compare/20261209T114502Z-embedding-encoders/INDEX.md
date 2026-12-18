# Embedding encoders: Juno against llama.cpp `llama-server`, by stacking limit

Reported, not gated: the baseline for the postponed encoder thresholds. Directory: `20261209T114502Z-embedding-encoders`.

- Host: linux-x86_64, Intel Core i5-1240P (12 cores, 16 threads), CPU only, clocks **not pinned** (no
  prompt-free sudo on this host), idle apart from the measured server.
- Reference: llama.cpp build `ed7ac35e1`, `llama-server --embeddings -t 8 -c <ctx*32> -b <ctx> -ub <ctx> -np 32`.
- Juno: `release-0.1.2` head `4aa88ca4` plus the uncommitted `78-embedding-models` working tree,
  `./juno local --cpu --threads 8 --api-port`, default integer kernels; `-Djuno.encoder.batchRows` = 1, 512
  (the shipped default), 4096.
- Workload (`embedding-throughput.py`, copied here): `POST /v1/embeddings` with 32 inputs of about 16 /
  128 / 480 tokens (single-piece filler words; `prompt_tokens` identical on both engines: 512, 4096, 15360
  per request), median of 5 timed requests after 2 warm-ups; t/s = prompt_tokens / wall time.
- Files: same Q8_0 GGUFs as the model store pins (all-MiniLM-L6-v2, bge-small-en-v1.5, nomic-embed-text-v1.5).

Cells: Juno input t/s (ratio to the reference). NOISY: repetitions spread more than 15% of the median.

| Model | Input | Reference t/s | Juno, rows 1 | Juno, rows 512 | Juno, rows 4096 |
|---|---|---|---|---|---|
| all-minilm-l6-v2 | short | 6744 | 972 (0.14) | 968 (0.14) NOISY | 990 (0.15) |
| all-minilm-l6-v2 | medium | 7579 | 956 (0.13) | 976 (0.13) | 516 (0.07) |
| all-minilm-l6-v2 | long | 6374 | 902 (0.14) | 880 (0.14) | 503 (0.08) |
| bge-small-en-v1.5 | short | 3656 | 462 (0.13) | 565 (0.15) | 467 (0.13) |
| bge-small-en-v1.5 | medium | 3991 | 478 (0.12) | 483 (0.12) | 260 (0.07) |
| bge-small-en-v1.5 | long | 3264 | 454 (0.14) | 454 (0.14) | 255 (0.08) |
| nomic-embed-text-v1.5 | short | 861 | 343 (0.40) NOISY | 405 (0.47) NOISY | 351 (0.41) |
| nomic-embed-text-v1.5 | medium | 809 | 342 (0.42) | 350 (0.43) | 309 (0.38) |
| nomic-embed-text-v1.5 | long | 792 | 317 (0.40) | 320 (0.40) | 273 (0.35) |

Reading: the 384-wide models (MiniLM, bge) run their Q, K, V, O and up projections on the float-activation
Q8_0 matmul because the CPU integer GEMM requires a multiple of 256 columns; the 768-wide nomic model takes
the integer GEMM. Stacking 4096 rows per pass halves medium and long inputs on the 384-wide models; 512 is
the default. Raw rows: `results.tsv`; server logs beside it.

## Tools (2026-12-14)

The kit carries no Python. `embedding-throughput.py` removed; its successor is `scripts/embeddings/EncoderThroughput.java` (same method, also `/v1/rerank`). The originals are in the `juno-test-kit` git history (before 2026-12-14); the published readings above are unchanged.
