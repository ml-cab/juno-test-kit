# Retrieval perf thresholds (in-memory indexes, CPU)

Host: 12th Gen Intel(R) Core(TM) i5-1240P (16 hardware threads), 15 GiB RAM, openjdk version "25.0.5.1" 2026-11-17 LTS, CPU only, clocks not pinned.
Juno `39bc8d07` (`99-retrieval`, version 0.1.3) with the working tree of the evaluation and `ret-eval` changes.

Run: `RetrievalBench` (`retrieval/src/test/java/cab/ml/juno/retrieval/research/`), synthetic data, no model,
`-Xmx4g`, one JVM; each timing is the median of 5 runs after 2 warm-up runs.

| Metric | Reading | Threshold | Verdict |
|---|---|---|---|
| Bm25Index.search, 10,000 passages, k = 20 | 0.0454 ms | <= 2.0 | PASS |
| Bm25Index heap / text bytes | 2.4244 x | <= 3.0 | PASS |
| Bm25Index after 10% churn and compact: same scores as a fresh index (1 = yes) | 1.0000 x | >= 1.0 | PASS |
| Bm25Index heap after 10% churn and compact / fresh heap | 0.9998 x | <= 1.25 | PASS |
| ExactVectorIndex.search, 100,000 x 768, k = 20 | 53.9008 ms | <= 60.0 | PASS |
| ExactVectorIndex rows after 10% churn / fresh rows | 1.0000 x | <= 1.25 | PASS |
| Fusion.rrf of two lists of 20 | 0.0022 ms | <= 0.1 | PASS |

Data: 10,000 passages of 120 words over a 20,000-word vocabulary (skewed draw), one identifier in every 50th; 100,000
unit vectors of 768 random values. Churn: delete and re-add 10% of the passages (and of the vectors), then
`compact()`. After churn the keyword index gives the same scores as a fresh one for every match; only the order of
equal scores differs, since an update is a delete then an add (the passage moves to the end of the insertion order).
The vector index frees a deleted row at once.

Files: `results.tsv` (metric, reading, unit, threshold, verdict).

## Research run: the default mode

`research/`: the scored runs behind the default `AUTO` mode, with `RetrievalResearch` (same module, `research/`) on
Juno's documentation at the commit before chapter 5.7 was added (617 passages at 150 words, fitted to 627 for
all-minilm-l6-v2, 634 for the rerank run), two frozen question sets of 20 (prose, identifiers; SHA-256 in
`frozen.sha256`), models all-minilm-l6-v2 and nomic-embed-text-v1.5, reranker bge-reranker-base.

- `report-four-arms.txt`: arms V (vector), K (keyword), H (hybrid), A (automatic); top-1, top-5, MRR and every rank.
- `report-rerank.txt`: A, and A with the reranker's order fused in.
