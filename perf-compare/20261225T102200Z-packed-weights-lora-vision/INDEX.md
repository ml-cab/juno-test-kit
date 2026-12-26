# LoRA training and image chat, before and after the change to how model weights are held on the GPU

Juno now announces and budgets the weights it has to expand on the GPU, keeps the output layer of Phi-3 and Qwen3 packed, reads BF16
files, and holds weights packed when it answers through a saved LoRA adapter. LoRA training and image chat were not meant to change.
This run checks that they did not get slower.

**PASS**: every median is within 1% of the build before.

| Test | Reading (median of 3) | Before | Now | Ratio | Bar |
|---|---|---:|---:|---:|---|
| LoRA, GPU | training, ms per pass | 2692 | 2692 | 1.000 | <= 1.25 |
| LoRA, GPU | training, total s | 35 | 35 | 1.000 | <= 1.25 |
| LoRA, GPU | reply, tokens/s | 11.42 | 11.36 | 0.995 | >= 0.80 |
| LoRA, CPU | training, ms per pass | 50000 | 50000 | 1.000 | <= 1.25 |
| LoRA, CPU | training, total s | 650 | 650 | 1.000 | <= 1.25 |
| LoRA, CPU | reply, tokens/s | 0.856 | 0.860 | 1.005 | >= 0.80 |
| Image chat, LLaVA 1.6 on Mistral 7B, GPU | time to the whole answer, s | 28.9 | 29.0 | 1.004 | <= 1.25 |
| Image chat, LLaVA 1.6 on Mistral 7B, GPU | generation, tokens/s | 41.33 | 41.03 | 0.993 | >= 0.80 |
| Image chat, moondream2 | time to the whole answer, s | 145.9 | 145.9 | 1.000 | <= 1.25 |
| Image chat, moondream2 | generation, tokens/s | 5.186 | 5.190 | 1.001 | >= 0.80 |

- All twelve LoRA runs trained in 13 passes to a loss of 0.4678 and answered "My name is Juno".
- Each image model gave the same description of the picture in all six of its runs.
- The script records training time in whole seconds. The progress lines are finer: the median pass after the first took 2670 ms before
  and 2663 ms now on the GPU (0.997), 49959 and 49932 ms on the CPU (0.999).

## All readings

| Reading | Before, runs 1 / 2 / 3 | Now, runs 1 / 2 / 3 | Widest spread |
|---|---|---|---:|
| LoRA GPU, median pass, ms | 2665 / 2670 / 2670 | 2653 / 2673 / 2663 | 0.8% |
| LoRA GPU, reply, tokens/s | 11.42 / 12.11 / 11.08 | 11.78 / 10.82 / 11.36 | 9.1% |
| LoRA CPU, median pass, ms | 49959 / 52486 / 49836 | 49932 / 49352 / 52395 | 6.1% |
| LoRA CPU, reply, tokens/s | 0.857 / 0.802 / 0.856 | 0.860 / 0.872 / 0.800 | 8.4% |
| LLaVA, whole answer, s | 28.8 / 28.9 / 28.9 | 28.6 / 29.0 / 29.0 | 1.5% |
| LLaVA, generation, tokens/s | 41.85 / 41.33 / 41.13 | 41.73 / 40.97 / 41.03 | 1.9% |
| moondream2, whole answer, s | 141.9 / 145.9 / 146.0 | 145.5 / 145.9 / 147.1 | 2.8% |
| moondream2, generation, tokens/s | 5.272 / 5.186 / 5.124 | 5.188 / 5.190 / 5.277 | 2.9% |

Spread is (max - min) / median; a reading over 15% would not have been scored.

## What each test covers

- LLaVA is the image test that matters here: its language half holds packed weights on the GPU. moondream2 runs on the CPU in every
  build, whatever the script is told, so it shows only that the CPU path is unchanged. In both, Java reads the picture on the CPU.
- The LoRA reply comes from the training session itself, which holds weights unpacked in both builds. The gain from packed weights
  shows when a saved adapter is loaded with `--lora-play`:
  [`20261225T054215Z-lora-playback-residency`](../20261225T054215Z-lora-playback-residency/).

## How it was run

Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB), Linux, OpenJDK 25. Clocks not pinned: the
bars are loose enough for that. The two builds alternated, three times each, with no other test running.

- Before: `3837c57`, jar sha256 `2de60d425620eb07`.
- Now: `3837c57` plus the change, not yet committed, jar sha256 `112fb26249f9c5a3`. The builds were made outside a git checkout, so the
  result files say `git_commit: unknown`.

```bash
JUNO_ROOT=<repo> scripts/gate/compare-lora.sh --gpu --skip-build --no-publish --out <run-dir>/lora-gpu-<build>-<run>
JUNO_ROOT=<repo> scripts/gate/compare-lora.sh --cpu --skip-build --no-publish --out <run-dir>/lora-cpu-<build>-<run>
JUNO_ROOT=<repo> scripts/gate/compare-vision.sh --gpu --skip-build --no-publish --out <run-dir>/vision-<build>-<run>
JUNO_ROOT=<repo> scripts/gate/compare-vision.sh --gpu --model llava-v1.6-mistral-7b.Q4_K_M.gguf \
  --mmproj-path <models>/llava-v1.6-mistral-7b.mmproj-f16.gguf --skip-build --no-publish --out <run-dir>/llava-<build>-<run>
```

Per run: `lora-perf.json`, or `vision-perf.json` and `current-response.json`, with local paths replaced. The files repeat the script's
expected prompt length of 700 to 800 tokens, which is moondream2's; LLaVA's prompt has 1168.
