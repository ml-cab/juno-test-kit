# Token-id fixtures

The ids each generation model's vocabulary should give for a fixed set of texts. They hold Juno's `GgufTokenizer` to the
ids the models were trained on, so none of them comes from Juno.

| File | Holds |
|---|---|
| `corpus.tsv` | 65 texts: id, tab, text with the escapes of Java's `String.translateEscapes`. Written by hand |
| `files.tsv` | every model file in the model directory: its vocabulary here, and what its metadata declares |
| `oracles.tsv` | per vocabulary, where its expected ids come from; the reference tool's build |
| `expected/<vocabulary>.ids.tsv` | the expected ids, one line per text |
| `readings/*.ids.tsv` | what the reference tool gives where it is not the oracle. Readings only, never an expectation |
| `known-divergences.tsv` | the lines Juno encodes differently on purpose, with the cause. Written by hand |

Two files share a vocabulary when they declare the same pieces, types, scores, merges and split; the fingerprint in
`files.tsv` is a hash of those. A vocabulary of `-` is not held to this corpus: encoder and reranker vocabularies have
their own fixtures (`fixtures/embeddings/`, `fixtures/rerank/`), and the others belong to architectures Juno refuses.

No line carries the opening BOS; `files.tsv` says whether a file asks for one.

## Where the expected ids come from

- **The reference tool on the file**, for vocabularies that carry what it needs. It treats some pieces as control tokens
  by name, whatever the file declares (`</s>` is ordinary text in Qwen's vocabulary), so a text without any piece the file
  declares special is run as plain text.
- **The reference tool on the same model's F16 file**, for the TinyLlama files whose merge scores are all zero: without
  scores the tool breaks ties as they come, and gives 24 of the 65 lines other ids.
- **The reference tool with the leading space declared**, for Mistral 7B v0.1. Its GGUF declares
  `add_space_prefix = false`, but the model's own `tokenizer.model` adds the word-boundary mark to every text
  (`add_dummy_prefix = true`, no whitespace removed).
- **The published `tokenizer.json`**, for Phi-2's vocabulary (phi-2, moondream2), run by
  `scripts/tokenizer/PublishedTokenizer.java`. It implements the pipelines that file and Mistral's declare and refuses any
  other. Checked against the reference tool: on GPT-2's vocabulary every line without a run of spaces or tabs is equal
  (Phi-2 adds tokens for those runs). Mistral's `tokenizer.json` is a reading: it equals the oracle on every line that
  neither starts with a space nor holds a special token, where it adds no second mark.

## Regenerate

```bash
java scripts/tokenizer/TokenizerReference.java --check       # recompute and compare, write nothing
java scripts/tokenizer/TokenizerReference.java --juno-copy   # rewrite, and copy into Juno's tokenizer tests
```

Needs `jq`, the reference tool and every model named in `oracles.tsv`; the environment variables are in the script's header.
