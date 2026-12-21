# LoRA training stops on the mean loss of a pass: recall at the loss targets (TinyLlama)

Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB), Linux, OpenJDK 25.0.5.1.
Clocks not pinned. Juno: working tree on `8ba1c3a086a9`, branch `88-tokenizer-fidelity`, release 0.1.3, with the training loop
comparing its loss target with the mean over every scored token of a pass (before: the loss of the pass's last optimizer
update). Taken 2026-12-21 UTC. Each reading is one run.

## The kit probes at the default target (`--lora-loss-target-qa 1.2`): recall FAILS

| Probe | Passes | Pass mean at stop | Reply, `--lora-play` and merged | Time per pass |
|---|---|---|---|---|
| `lora.tinyllama` (CPU) | 10 | 1.1254 | `My name is AI.` | 53.7 s |
| `gpu.lora.tinyllama` | 10 | 1.1254 | `My name is AI.` | 2.84 s |

The trained reply is `My name is Juno`. The CPU probe's other checks pass: the adapter profile, `--lora-serve` answering as
`--lora-play`, the base model without `x_juno_loras` (`My name is Sarah.`), HTTP 400 for an adapter the server does not serve.
Files: `lora.tinyllama.json`, `gpu.lora.tinyllama.json`.

## The GPU probe at lower targets: recall from the 11th pass

| `lossTarget` | Passes | Pass mean at stop | Optimizer updates | Reply | Time per pass |
|---|---|---|---|---|---|
| 1.2 (default) | 10 | 1.1254 | 60 | `My name is AI.` | 2.84 s |
| 1.0 | 11 | 0.8492 | 66 | `My name is Juno` | 2.81 s |
| 0.8 | 12 | 0.6127 | 72 | `My name is Juno` | 2.81 s |
| 0.6 | 13 | 0.4678 | 78 | `My name is Juno` | 2.80 s |
| 0.5 | 13 | 0.4678 | 78 | `My name is Juno` | 2.81 s |

The pass means fall 1.13, 0.85, 0.61, 0.47 over passes 10 to 13. Files: `gpu.lora.tinyllama.target-<lossTarget>.json`, each the
kit's `LoraProbe` with the argument `lossTarget`. For comparison, the same probe with the last-update rule
(`20261219T185838Z-tokenizer-parity`): 23 passes at 2.70 s per pass on this tree's token ids, 15 on the previous ones.

## juno-cookbook `lora-tuner` at its targets (QA 1.2, raw text 1.8): PASS

`LoraTrainThenPlayTest` 2 of 2, `LoRATunerTest` 21 of 21 (`cookbook-lora-tuner.txt`). Q&A: 15 passes to 1.1341, reply `Orion.`
(the trained answer). Raw text: 36 passes to 1.7978, the reply names Helixa from the trained passage.

## Time per pass

53.7 s on the CPU and 2.80 to 2.84 s on the GPU, against 51.7 s and 2.70 s on 2026-12-19: 4% more on both, one unpinned run
each. The loop's change adds two additions per chunk. The pinned `compare-lora.sh` run of this release decides.

## Addendum 2026-12-21: the default QA target is 0.5 (from 1.2): PASS

The same kit probes after the default of `--lora-loss-target-qa` (and of `run.sh`, `run.bat`, `compare-lora.sh`) moved to 0.5,
kit run 2026-12-21 15:46 UTC; other programs used 5.0% of the CPU and 1% of the GPU.

| Probe | Checks | Passes | Pass mean at stop | Reply, `--lora-play`, merged (and `--lora-serve`) | Time per pass |
|---|---|---|---|---|---|
| `lora.tinyllama` (CPU) | 8 of 8 | 13 | 0.4678 | `My name is Juno` | 52.3 s |
| `gpu.lora.tinyllama` | 4 of 4 | 13 | 0.4678 | `My name is Juno` | 2.79 s |

The base model without `x_juno_loras` answers `My name is Sarah.`. Against 2026-12-19 (51.7 s, 2.70 s): +1.2% on the CPU and
+3.2% on the GPU, one unpinned run each, inside the kit's 15% noise rule. Files: `lora.tinyllama.default-0.5.json`,
`gpu.lora.tinyllama.default-0.5.json`.
