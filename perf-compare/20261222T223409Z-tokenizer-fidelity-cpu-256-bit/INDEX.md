# Tokenizer fidelity on a 256-bit CPU: the change against `release-0.1.3`

**PASS** for #88 on a CPU with 256-bit vectors (AVX2, no AVX-512), CPU only.

Host: Intel Core i5-1240P (12 cores, 16 threads; 256-bit integer and float vectors), 15.3 GiB RAM, Linux x86_64,
OpenJDK 25.0.5.1, on mains power. Clocks **not pinned**. No GPU Juno can use: the ten GPU probes of the suite did not run.
Taken 2026-12-22 UTC.

## Sides

- **Change:** `88-tokenizer-fidelity` at `17b26a14`, clean tree. Kit suite `quick` (`20261222T223409Z`), then
  `lora.tinyllama` (`20261222T231205Z`).
- **Release, kit values:** two `quick` runs of the same day, `20261222T192104Z` (`release-1/`) and `20261222T195726Z`
  (`release-2/`). They were taken in the `99-retrieval` checkout, not on the release itself. The second names `39bc8d07`
  with uncommitted changes, the first recorded no commit. `99-retrieval` as committed changes no inference code against
  `8ba1c3a0`: it adds the `retrieval` module, launcher entries and documentation.
- **Release, direct readings:** token ids, encoding time and the alternating runs use a build of `8ba1c3a0`, the
  `release-0.1.3` commit the change is based on.

## Results

| TinyLlama 1.1B Chat Q4_K_M unless named | Release | Change | |
|---|---|---|---|
| Suite `quick`, checks | 12 of 12, twice | 11 of 11 | PASS (the twelfth is the retrieval probe, not on this branch) |
| Texts with wrong token ids, of 66 | 26 | **0** | PASS (bar 0) |
| The same: Qwen2.5-3B, Phi-3.5-mini, Mistral 7B v0.1 | 0 / 0 / 0 | 0 / 0 / 0 | PASS |
| Mean NLL, 2048 tokens, integer kernels | 2.455 | **1.544** | lower is better |
| Mean NLL, 2048 tokens, float-activation kernels | 2.456 | **1.543** | lower is better |
| Encode 2048 words, TinyLlama | 1766.4 ms | **6.3 ms** | PASS (bar 20 ms) |
| Encode 2048 words, Phi-3.5-mini | 2035.4 ms | **3.8 ms** | PASS (bar 20 ms) |
| Encode 2048 words, Mistral 7B v0.1 | 2083.6 ms | **3.6 ms** | PASS (bar 20 ms) |
| Encode 8192 words, the same three | not timed | 18.4 / 17.5 / 17.6 ms | PASS (bar 100 ms) |
| Prefill, 512 tokens | 54.1 / 53.8 t/s | 54.3 t/s | within noise |
| Generation, 512-token probe | 18.8 / 18.6 t/s | 19.7 t/s | within noise |
| Prefill, 128 tokens, alternating runs | 58.8 t/s | 59.2 t/s | 1.007x |
| Generation, alternating runs | 19.4 t/s | 19.6 t/s | 1.006x |

"Wrong" leaves out the texts Juno encodes differently on purpose (7 per SentencePiece file).

## The 128-token prefill reading

The suite read 58.0 t/s on the change against 72.9 and 70.9 t/s on the release, outside the 15% noise rule. That was the
second attempt of the probe; the first read 72.9 t/s and was repeated because its generation readings spread 23%. Eight fresh
JVMs, alternating between the two builds (`interleaved/`, `tools/ab.sh`), medians of three repetitions each:

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Side | release | change | change | release | release | change | change | release |
| Prefill t/s | 73.2 | 72.0 | 58.9 | 57.2 | 59.3 | 57.7 | 59.4 | 58.2 |
| Generation t/s | 24.5 | 24.1 | 19.7 | 19.2 | 19.6 | 19.1 | 19.5 | 19.3 |

Both builds start fast and settle about 20% lower after the first pair, which fits a laptop warming up under load. The drop
follows the machine, not the change. The table above gives the median of each side's four runs.

## LoRA training on the change: PASS, 8 of 8

`lora.tinyllama` at the default QA target 0.5: 13 passes, pass mean 0.4678, 33.7 s per pass. `--lora-play`, `--lora-serve` and
the merged model answer `My name is Juno`; the base model answers `My name is Sarah.`. Passes and loss equal the runs of
2026-12-21 on the reference host. The release was not run here.

## What this run does not cover

GPU paths; Phi-2 and moondream2 files (not on this host); throughput of models other than TinyLlama. With clocks not pinned it
is no standing gate, and it does not replace the pinned `compare-lora.sh` baseline.

## Files

`change/`, `release-1/`, `release-2/`, `change-lora/`: the kit's `SUMMARY.txt` and probe reports. `change/tokenizer.parity.json`,
`tokenizer.parity.release.txt`, `encode-time.txt`: direct readings, taken with `tools/`. Paths are scrubbed to `<repos>`,
`<scratch>` and `~`.
