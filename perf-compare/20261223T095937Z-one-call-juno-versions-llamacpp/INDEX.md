# One HTTP call: Juno 0.1.1, 0.1.2, 0.1.3 and llama.cpp

One `POST /v1/chat/completions` to a freshly started server, prompt `write me a Quick sort in Java`, 200 tokens at most.
**Reported, no bar.**

Host: Intel Core i5-1240P (12 cores, 16 threads; AVX2, 256-bit), 15.3 GiB RAM, Linux x86_64, OpenJDK 25.0.5.1, on mains
power, desktop session open. Clocks **not pinned**. CPU only. Taken 2026-12-23 UTC.

## Results

Wall time of the call as curl measures it. All 12 calls returned HTTP 200 and exactly 200 tokens.

| Engine | Round 1 | Round 2 | Round 3 | Median | Tokens/s over the whole call |
|---|---|---|---|---|---|
| Juno 0.1.1 | 34.52 s | 34.33 s | 36.13 s | **34.52 s** | 5.8 |
| Juno 0.1.2 | 11.91 s | 11.93 s | 11.85 s | **11.91 s** | 16.8 |
| Juno 0.1.3 | 11.29 s | 11.51 s | 11.36 s | **11.36 s** | 17.6 |
| llama.cpp | 3.72 s | 3.76 s | 3.77 s | **3.76 s** | 53.3 |

- 0.1.3 takes 0.33x the time of 0.1.1. Against 0.1.2 it is 5% faster, inside the 15% noise rule: no difference claimed.
- llama.cpp takes 0.33x the time of Juno 0.1.3.
- **Cold calls:** the first request after start, so Juno's times include JVM warm-up. Warm servers were not measured.

## Sides

- Juno `v0.1.1` (`de85638c`), `v0.1.2` (`4aa88ca4`), `release-0.1.3` at `b8c85425` (without #88), each exported clean and
  built with `mvn package -DskipTests`.
- llama.cpp `db1abdd`, Release build, `GGML_NATIVE=ON`, OpenMP, no GPU backend.

## Parameters

| | Juno | llama.cpp |
|---|---|---|
| Model | TinyLlama 1.1B Chat Q4_K_M | the same file |
| max_tokens / temperature / top_p | 200 / 0.7 / 0.9 | the same |
| top_k | 50 (`x_juno_top_k`) | 50 (`top_k`) |
| Penalties | none (`frequency_penalty` 0 sets repetition penalty 1.0) | none |
| Sampler order | temperature, top-k, top-p | the same, set with `samplers`; `min_p` 0 |
| Threads | 16 (default, all processors) | 16 (`-t 16 -tb 16`) |
| Instances | one shard (`--nodes 1`), `--heap 4g` | one slot (`-np 1`), context 2048 |
| KV cache | f16 on 0.1.2 and 0.1.3; 0.1.1 has no setting, type not checked | f16 |

## What does not match

- Juno counts 25 prompt tokens, llama.cpp 24. Cause not checked.
- No seed: 0.1.1 has no such field. Every answer has different text; the token count is the same.
- Temperature 0 was avoided on purpose: 0.1.1 skips the scaling but still draws at random. `temperature-check.txt` has a
  short answer per engine at 0.01 and 1.9.
- Rounds 1 and 3 ran in the same order (0.1.1, 0.1.2, 0.1.3, llama.cpp); round 2 started at 0.1.3.

A first attempt was discarded: its readiness check failed under a comma-decimal locale. `run.sh` now sets `LC_ALL=C`.

## Files

- `results.txt`: one line per call; `t` holds llama.cpp's own timings.
- `raw/`: request, response and server log per engine and round. Model paths are shortened to the file name.
- `tools/`: `run.sh` and `srv.sh`. The run used the same commands with fixed paths; paths, engines and rounds became
  variables afterwards.
