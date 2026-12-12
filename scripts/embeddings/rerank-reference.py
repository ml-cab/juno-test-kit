#!/usr/bin/env python3
# rerank-reference.py -- reference token ids and relevance scores for the reranker models (maintainer tool)
#
# For every reranker below, runs llama.cpp's llama-embedding with --pooling rank on the fixed pair corpus
# fixtures/rerank/pairs.tsv (pair_id <TAB> query <TAB> document) plus one long pair, and writes per model:
#   <model-id>.pairs.tsv    pair_id <TAB> query <TAB> document   (the corpus plus this model's long pair)
#   <model-id>.ids.tsv      pair_id <TAB> comma-separated token ids, exactly as the engine fed them
#   <model-id>.scores.tsv   pair_id <TAB> comma-separated raw scores (one per classifier output)
# into fixtures/rerank/reference/, and README.tsv (reference build, time).
#
# The long pair (id "long") is the query "How does Juno serve embeddings?" with a document cut from
# fixtures/embeddings/corpus-long-2048.txt (read twice over) so that the whole pair fills min(context, LONG_CAP) tokens exactly:
# the context limit of the model, capped to keep the float64 oracle affordable.
#
# Pair form: the engine's own (bos query eos [sep] document eos, or the file's rerank chat template).
# PAIR_ARGS adds the original tokenizer's form where a file's metadata leaves it out: XLM-RoBERTa pairs are
# <s> q </s></s> d </s> (add_sep_token true), which two of the files do not declare.
#
# Usage: python3 -I rerank-reference.py [--juno-copy] [model-id ...]
#   --juno-copy  also copy pairs and ids into $JUNO_ROOT/tokenizer/src/test/resources/rerank/ and ids and
#                scores into $JUNO_ROOT/node/src/test/resources/rerank/
# Environment: LLAMA_CPP_BIN (default ../llama.cpp/llama.cpp/build/bin beside the workspace),
#              JUNO_MODELS_DIR (default ~/.cache/juno/models, flat), JUNO_ROOT (default ../juno beside the kit).
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(os.path.dirname(HERE))
WORKSPACE = os.path.dirname(KIT)
BIN = os.environ.get("LLAMA_CPP_BIN", os.path.join(os.path.dirname(WORKSPACE), "llama.cpp", "llama.cpp", "build", "bin"))
STORE = os.environ.get("JUNO_MODELS_DIR", os.path.expanduser("~/.cache/juno/models"))
FIX = os.path.join(KIT, "fixtures", "rerank")
OUT = os.path.join(FIX, "reference")
LONG_TEXT = os.path.join(KIT, "fixtures", "embeddings", "corpus-long-2048.txt")
LONG_QUERY = "How does Juno serve embeddings?"
LONG_CAP = 2048
ADD_SEP = ["--override-kv", "tokenizer.ggml.add_sep_token=bool:true"]

# model-id: (file, context length, extra engine args, classifier outputs), checked on the files 2026-12-12.
# Qwen3-Reranker: two outputs, the softmax of the yes/no logits as the engine reports them.
MODELS = {
    "bge-reranker-base": ("bge-reranker-base-Q8_0.gguf", 512, [], 1),
    "bge-reranker-v2-m3": ("bge-reranker-v2-m3-Q8_0.gguf", 8192, ADD_SEP, 1),
    "jina-reranker-v2-base-multilingual": ("jina-reranker-v2-base-multilingual-Q8_0.gguf", 1024, ADD_SEP, 1),
    "qwen3-reranker-0.6b": ("qwen3-reranker-0.6b-q8_0.gguf", 40960, [], 2),
}


def run(args):
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(args[:3])} ...\n{r.stderr[-3000:]}")
    return r.stdout, r.stderr


def embed(model, ctx, extra, pairs, verbose, n_out=1):
    """Runs the engine on the pairs; returns (per-pair token ids, per-pair scores)."""
    with tempfile.TemporaryDirectory() as tmp:
        prompts = os.path.join(tmp, "prompts.txt")
        with open(prompts, "w", encoding="utf-8") as f:
            f.write("\n".join(q + "\t" + d for _, q, d in pairs))
        n = min(ctx, 8192)
        out, err = run([os.path.join(BIN, "llama-embedding"), "-m", model, "-f", prompts, "--pooling", "rank",
                        "-c", str(n), "-b", str(n), "-ub", str(n), "--embd-normalize", "-1",
                        "--embd-output-format", "array", "-t", "8"] + (["--verbose-prompt"] if verbose else []) + extra)
    # one row per pair, n_embd wide; only the first n_out values are the classifier's (the rest is unused memory)
    start = out.index("[[")
    rows = out[start + 2:out.rindex("]]")].split("],[")
    scores = [[float(x) for x in r.split(",")[:n_out]] for r in rows]
    if len(scores) != len(pairs):
        sys.exit(f"expected {len(pairs)} score rows, got {len(scores)}")
    ids = []
    if verbose:
        # stderr: "number of tokens in prompt = N" per prompt, in order; stdout, before the array: the N lines
        # "  <id> -> '<piece>'" of each prompt (a piece may hold a newline, so only line starts are matched)
        counts = [int(n) for n in re.findall(r"number of tokens in prompt = (\d+)", err)]
        toks = [int(t) for t in re.findall(r"^\s*(\d+) -> '", out[:start], re.M)]
        if len(counts) != len(pairs) or sum(counts) != len(toks):
            sys.exit(f"verbose prompt: {len(counts)} prompts, {sum(counts)} tokens announced, {len(toks)} read")
        at = 0
        for n in counts:
            ids.append(toks[at:at + n])
            at += n
    return ids, scores


def count(model, text):
    """Token count of a text without special tokens (llama-tokenize)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        out, _ = run([os.path.join(BIN, "llama-tokenize"), "-m", model, "-f", path, "--ids", "--no-bos",
                      "--log-disable"])
    return len([t for t in out.strip().splitlines()[-1].strip("[] ").split(",") if t.strip()])


def long_pair(model, ctx, extra):
    """The long pair cut so the whole pair fills min(ctx, LONG_CAP) tokens (binary search on words).

    Pair length = query tokens + document tokens + the pair form's own tokens, the last taken from one short
    engine run; the engine refuses a line longer than its batch, so it cannot be probed past the limit."""
    target = min(ctx, LONG_CAP)
    words = open(LONG_TEXT, encoding="utf-8").read().split() * 2  # twice: some vocabularies need more words
    probe = " ".join(words[:8])
    ids, _ = embed(model, ctx, extra, [("long", LONG_QUERY, probe)], True)
    overhead = len(ids[0]) - count(model, LONG_QUERY) - count(model, probe)
    lo, hi = 1, len(words)
    best = None
    while lo <= hi:  # largest prefix that fits
        mid = (lo + hi) // 2
        doc = " ".join(words[:mid])
        n = count(model, LONG_QUERY) + count(model, doc) + overhead
        if n <= target:
            best, lo = doc, mid + 1
        else:
            hi = mid - 1
    if best is None:
        sys.exit(f"long pair does not fit {target} tokens")
    ids, _ = embed(model, ctx, extra, [("long", LONG_QUERY, best)], True)
    if not target - 8 <= len(ids[0]) <= target:
        sys.exit(f"long pair has {len(ids[0])} tokens, wanted up to {target}")
    return ("long", LONG_QUERY, best), len(ids[0]), target


def main(argv):
    copy = "--juno-copy" in argv
    wanted = [a for a in argv if not a.startswith("--")] or list(MODELS)
    for tool in ("llama-embedding",):
        if not os.access(os.path.join(BIN, tool), os.X_OK):
            sys.exit(f"missing {BIN}/{tool}; set LLAMA_CPP_BIN")
    base = [tuple(l.rstrip("\n").split("\t")) for l in open(os.path.join(FIX, "pairs.tsv"), encoding="utf-8")]
    os.makedirs(OUT, exist_ok=True)
    for mid in wanted:
        rel, ctx, extra, n_out = MODELS[mid]
        model = os.path.join(STORE, rel)
        if not os.path.isfile(model):
            sys.exit(f"missing model {model}")
        lp, n_long, target = long_pair(model, ctx, extra)
        pairs = base + [lp]
        ids, scores = embed(model, ctx, extra, pairs, True, n_out)
        with open(os.path.join(OUT, mid + ".pairs.tsv"), "w", encoding="utf-8") as f:
            f.writelines("\t".join(p) + "\n" for p in pairs)
        with open(os.path.join(OUT, mid + ".ids.tsv"), "w", encoding="utf-8") as f:
            f.writelines(p[0] + "\t" + ",".join(map(str, t)) + "\n" for p, t in zip(pairs, ids))
        with open(os.path.join(OUT, mid + ".scores.tsv"), "w", encoding="utf-8") as f:
            f.writelines(p[0] + "\t" + ",".join(repr(float(x)) for x in s) + "\n" for p, s in zip(pairs, scores))
        print(f"== {mid}: {len(pairs)} pairs, long pair {n_long}/{target} tokens, {len(scores[0])} output(s)")
    build = subprocess.run(["git", "-C", os.path.join(BIN, "..", ".."), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip() or "unknown"
    with open(os.path.join(OUT, "README.tsv"), "w", encoding="utf-8") as f:
        f.write(f"generator\trerank-reference.py\nreference_build\t{build}\n"
                f"generated_utc\t{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
    if copy:
        juno = os.environ.get("JUNO_ROOT", os.path.join(WORKSPACE, "juno"))
        tok = os.path.join(juno, "tokenizer", "src", "test", "resources", "rerank")
        node = os.path.join(juno, "node", "src", "test", "resources", "rerank")
        os.makedirs(tok, exist_ok=True)
        os.makedirs(node, exist_ok=True)
        for mid in wanted:
            for kind, dests in (("pairs", [tok]), ("ids", [tok, node]), ("scores", [node])):
                for d in dests:
                    shutil.copy(os.path.join(OUT, f"{mid}.{kind}.tsv"), d)
        print(f"copied to {tok} and {node}")


if __name__ == "__main__":
    main(sys.argv[1:])
