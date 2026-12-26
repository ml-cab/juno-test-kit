| File | Layers on GPU | Weights packed / FP16 | File B/weight | Device B/weight | Held MiB (min to max) | Held at the prefill's peak MiB | file / held | rule / held | layout / held | pages / held | budget / held | Notices | Free MiB before, after, lowest in prefill | Chunk | Dequants host / device | Out-of-memory fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Phi-3.5-mini-instruct-Q4_K_M.gguf | 32/32 + output FP16 | 0% / 100% | 0.6276 | 2.0000 | 7100 (7100 to 7100) | 7448 | 0.314 | 0.970 | 1.000 | 1.000 | 1.000 | 1 | 7624, 519, 167 | 896 | 128 / 0 | 0 |
| Qwen3-1.7B-Q4_K_M.gguf | 28/28 + output FP16 | 0% / 100% | 0.6399 | 2.0000 | 3284 (3284 to 3284) | 3398 | 0.320 | 0.970 | 0.999 | 0.999 | 0.999 | 1 | 7620, 4340, 4226 | 17856 | 196 / 0 | 0 |
| tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf | 22/22 + output FP16 | 0% / 100% | 0.6089 | 2.0000 | 1974 (1974 to 1974) | 2038 | 0.304 | 0.894 | 0.999 | 1.000 | 1.000 | 1 | 7616, 5646, 5582 | 25875 | 155 / 0 | 0 |
