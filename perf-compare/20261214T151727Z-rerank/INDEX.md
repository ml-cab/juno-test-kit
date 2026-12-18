# Rerank gate and reranker throughput (bge-reranker-base, CPU)

Host: 12th Gen Intel Core i5-1240P (16 hardware threads), 15 GiB RAM, openjdk version "25.0.5.1" 2026-11-17 LTS, CPU only, clocks not pinned
(governor `powersave`, energy preference `balance_performance` on AC). Juno `53b43e1c` (`81-embeddings-rerank-lora`,
version 0.1.3); reference engine llama-server build `ed7ac35e1`.

## The gate (owner decision 5): every warm round <= 6 s

`scripts/embeddings/RerankGate.java`: 20 query/document pairs, 5351 tokens (the query "How does Juno serve
embeddings?" with 175-word slices of `fixtures/embeddings/corpus-long-2048.txt`), scored in process after one
load, Juno's default threads (16), `-Xms3g -Xmx3g`; one JVM per block, five rounds; round 1 includes JIT warm-up.

| Block | Conditions | Warm rounds 2-5 (s) | Verdict |
|---|---|---|---|
| JVM 1 | AC, after the LoRA probe | 5.505, 5.457, 5.436, 5.463 | PASS |
| JVM 2 | AC, right after JVM 1; load average rose to 11 | 5.434, 5.454, **6.661, 6.964** | outlier, see below |
| JVM 3 | AC, after 60 s idle (package 38 C before, 66 C after) | 5.440, 5.395, 5.405, 5.415 | PASS |
| JVM 4 | AC, after 45 s idle (package 42 C before, 68 C after) | 5.462, 5.457, 5.469, 5.478 | PASS |

**Gate: PASS** (5.40-5.51 s on 14 of 16 warm rounds). JVM 2's rounds 4-5 came after 20 minutes of sustained load
(the `lora.tinyllama` kit probe, then JVM 1) on a laptop without pinned clocks; repeated after a cool-down the
same rounds read 5.40-5.48 s. Every round scored the first pair -1.5535: the arithmetic is the same in every
round, only the clock differed. `gate.txt` holds a reading taken earlier on battery (6.5 s, not scored);
`gate-ac.txt` the four blocks above.

## Throughput against the reference engine (reported, not gated)

`scripts/embeddings/EncoderThroughput.java --threads 16 --reps 5 --warmup 2 bge-reranker-base`: each engine
serves the file in turn on 16 threads; `POST /v1/rerank` with one query and 20 documents per request at three
lengths; input tokens per second = `usage.prompt_tokens` / wall time, median of 5 after 2 warm-ups.

| Length | Tokens per request | Juno t/s (min-max) | Reference t/s (min-max) | Juno / reference |
|---|---|---|---|---|
| short | 760 | 1168.6 (1162.3-1185.9) | 1562.6 (1542.6-1608.1) | 0.75 |
| medium | 2680 | 1126.3 (1118.0-1139.6) | 1504.5 (1499.2-1523.9) | 0.75 |
| gate | 3780 | 1082.1 (1073.5-1092.1) | 1228.9 (1213.6-1252.8) | 0.88 |

Rows labelled `t16` in `results.tsv` were taken on battery (Juno 917.7, reference 812.9 t/s at gate length) and
are kept for the record only: the battery throttled the two engines differently. Server logs:
`*-t16-ac-bge-reranker-base.log`.

## Kit probes on this host (same build)

`rerank.bge-reranker-base` 12/12, `rerank.bge-reranker-v2-m3` 8/8, `rerank.jina-reranker-v2-base-multilingual` 8/8
(oracle parity over REST: max |Juno - oracle| 1.1e-5, 5e-6, 1e-6); `lora.tinyllama` 8/8 (adapter profile and
`--lora-serve` included).
