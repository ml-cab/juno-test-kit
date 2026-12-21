# Token ids and encoding time (tokenizer fidelity)

Host: Intel Xeon E5-1650 v2 (6 cores, 12 threads), 62.7 GiB RAM, NVIDIA GeForce GTX 1080 (8 GiB), Linux, OpenJDK 25.0.5.1.
Clocks not pinned. Juno: working tree on `8ba1c3a086a9`, branch `88-tokenizer-fidelity`, release 0.1.3. Taken 2026-12-19.

## Token ids: 0 lines differ (bar: 0)

66 texts per vocabulary, 41 model files, 14 vocabularies. The expected ids never come from Juno: `fixtures/tokenizer/oracles.tsv`
names the source per vocabulary (the reference tokenizer b9551-379ac6673, or the published `tokenizer.json` for Phi-2), and
`java scripts/tokenizer/TokenizerReference.java --check` regenerates them: 21 fixture files equal.

| Vocabularies | Files | Lines that differ | Different on purpose, per file |
|---|---|---|---|
| SentencePiece with merge scores | 8 | 0 | 7 |
| SentencePiece, every score zero (TinyLlama 1.1B Chat) | 11 | 0 | 7 |
| byte-level BPE, split declared (`llama-bpe`, `qwen2`, `modern-bert`) | 20 | 0 | 0 |
| byte-level BPE, split not declared (Phi-2, moondream2) | 2 | 0 | 0 |

**PASS.** Per file: `parity.tsv` (Juno's `TokenIdParityLiveTest`, 41 of 41). The seven lines different on purpose hold `<s>` or
`</s>` inside a text, which Juno keeps as ordinary characters (`fixtures/tokenizer/known-divergences.tsv`). The kit's own
probe on seven of the files: `tokenizer.parity.json`, 7 of 7.

Mean NLL on the kit's quality text (2048 tokens, integer kernels, CPU), TinyLlama Q4_K_M: **1.544**, from 2.455 before the
merge order was corrected. The seven other models of the `quality.*` probes read the same to six decimals as on 2026-12-12.

## Encoding time (bars: 20 ms at 2048 words, 100 ms at 8192)

`tokenizer.encode-time`: the kit's quality text repeated to length, five encodes after warm-up, median (min to max), in ms.

| Model | 2048 words | 8192 words | 8192 words in 100-word turns |
|---|---|---|---|
| TinyLlama 1.1B Chat Q4_K_M | 6.8 (6.6 to 7.2) | 25.8 (21.5 to 28.2) | 23.7 (21.6 to 27.1) |
| Phi-3.5-mini Q4_K_M | 5.2 (4.9 to 5.4) | 21.9 (19.9 to 26.4) | 23.6 (19.8 to 25.6) |
| Mistral 7B v0.1 Q4_K_M | 4.9 (4.8 to 5.4) | 25.5 (23.5 to 26.5) | 21.8 (20.7 to 41.2) |
| Llama-3.2-1B Q4_0 (reported, no bar) | 7.0 (6.5 to 7.2) | 17.8 (17.6 to 25.6) | 19.7 (18.9 to 25.6) |

**PASS** on the three models with a bar. The replaced encoder took 4756, 4006 and 3971 ms at 2048 words on the first three (same
host, 2026-12-18) and 60.8 to 78.3 s at 8192 words (one reading each). Raw: `tokenizer.encode-time.json`.

## The kit run

41 probes, each passed on its first attempt: 40 checks and this timing reading (`kit-summary.txt`; 16 h 23 min including a pause).
Probes whose replies changed with the token ids, as expected:

- TinyLlama's live checks, `long-prompt.tinyllama` and `grammar.tinyllama`: other wording, other prompt token counts.
- moondream2: 743 prompt tokens, from 741; the benchmark caption ends one sentence earlier, the one-sentence caption is the same.
- `lora.tinyllama` and `gpu.lora.tinyllama`: **23 training passes to the loss target, from 15**; time per pass unchanged (51.7 s on
  the CPU, 2.70 s on the GPU), the trained reply recalled.

The pass count follows from the tokens, shown by the GPU probe repeated with the previous commit's tokenizer classes and nothing
else changed: 15 passes, final loss 1.179659, equal to every earlier run (`gpu.lora.tinyllama.previous-tokenizer.json` against
`gpu.lora.tinyllama.json`). The trainer compares the target with the loss of a pass's last chunk. Of the fourth phrasing
("Please answer: ..."), 37 tokens before and 35 now, that chunk scored four end-of-turn pieces and now scores two; it holds no
token of the answer on either side.

*Addendum 2026-12-21:* training now compares its target with the mean loss of the whole pass, and the default QA target is 0.5:
13 passes on TinyLlama, the reply recalled ([`20261221T043026Z-lora-pass-mean`](../20261221T043026Z-lora-pass-mean/INDEX.md)).
