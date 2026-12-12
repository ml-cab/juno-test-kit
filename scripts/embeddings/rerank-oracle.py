#!/usr/bin/env python3
# rerank-oracle.py -- float64 oracle relevance scores for the reranker models (maintainer tool)
#
# Computes every pair's score with an independent float64 implementation of the cross-encoder, read from the
# same GGUF file (weights dequantized exactly, activations never rounded): the correctness oracle for Juno's
# rerank head, as embedding-oracle.py is for the encoders. Families covered so far:
#   bert (XLM-RoBERTa rerankers): absolute positions from 0 (the files hold the table without RoBERTa's two
#   padding rows), one token type, separate Q/K/V or fused attn_qkv (with biases), post-norm blocks, GELU
#   (tanh form, as tier 78's encoders), head score = cls.output . tanh(cls . x[0] + cls.bias) + cls.output.bias.
#
# Input: fixtures/rerank/reference/<model-id>.ids.tsv (from rerank-reference.py).
# Output: fixtures/rerank/reference/<model-id>.oracle.tsv   pair_id <TAB> score
#         with --juno-copy also into $JUNO_ROOT/node/src/test/resources/rerank/.
#
# Usage: python3 -I rerank-oracle.py [--juno-copy] [model-id ...]
# Runs one layer at a time over all pairs, so at most one layer's weights are dequantized at once.
# Needs numpy and llama.cpp's gguf-py (GGUF_PY, default ../llama.cpp/llama.cpp/gguf-py beside the workspace).
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(os.path.dirname(HERE))
WORKSPACE = os.path.dirname(KIT)
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(WORKSPACE), "llama.cpp", "llama.cpp", "gguf-py")))
import numpy as np  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

MODELS = {
    "bge-reranker-base": "bge-reranker-base-Q8_0.gguf",
    "bge-reranker-v2-m3": "bge-reranker-v2-m3-Q8_0.gguf",
    "jina-reranker-v2-base-multilingual": "jina-reranker-v2-base-multilingual-Q8_0.gguf",
}


class Bert:
    def __init__(self, path):
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        arch = self.r.fields["general.architecture"].contents()
        if arch != "bert":
            sys.exit(f"{path}: architecture {arch}, this oracle covers bert")
        self.layers = int(self.r.fields["bert.block_count"].contents())
        self.width = int(self.r.fields["bert.embedding_length"].contents())
        self.heads = int(self.r.fields["bert.attention.head_count"].contents())
        self.eps = float(self.r.fields["bert.attention.layer_norm_epsilon"].contents())

    def w(self, name, rows=None):
        t = self.t[name]
        data = t.data if rows is None else t.data[rows]
        a = dequantize(data, t.tensor_type).astype(np.float64)
        shape = [int(d) for d in reversed(t.shape)]  # GGUF dims innermost first: [in, out] -> [out, in]
        if rows is not None:
            shape[0] = len(rows)
        return a.reshape(shape)

    def has(self, name):
        return name in self.t

    def lin(self, x, base):
        y = x @ self.w(base + ".weight").T
        return y + self.w(base + ".bias") if self.has(base + ".bias") else y

    def ln(self, x, base):
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + self.eps) * self.w(base + ".weight") + self.w(base + ".bias")

    def attend(self, q, k, v):
        hd = self.width // self.heads
        out = np.zeros_like(q)
        for h in range(self.heads):
            sl = slice(h * hd, (h + 1) * hd)
            s = q[:, sl] @ k[:, sl].T / math.sqrt(hd)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            out[:, sl] = s @ v[:, sl]
        return out

    def scores(self, seqs):
        """One score per token-id sequence; layer-major, so each layer's weights are dequantized once."""
        h = self.width
        pos = self.w("position_embd.weight")
        typ = self.w("token_types.weight").reshape(-1, h)[0]
        xs = [self.ln(self.w("token_embd.weight", ids) + typ + pos[: len(ids)], "token_embd_norm") for ids in seqs]
        del pos
        for l in range(self.layers):
            p = f"blk.{l}."
            names = [n for n in self.t if n.startswith(p)]
            cache = {n: self.w(n) for n in names}
            get = cache.__getitem__

            def lin(x, base):
                y = x @ get(base + ".weight").T
                return y + get(base + ".bias") if base + ".bias" in cache else y

            def ln(x, base):
                m = x.mean(-1, keepdims=True)
                v = ((x - m) ** 2).mean(-1, keepdims=True)
                return (x - m) / np.sqrt(v + self.eps) * get(base + ".weight") + get(base + ".bias")

            for i, x in enumerate(xs):
                if p + "attn_qkv.weight" in cache:  # fused Q|K|V rows
                    qkv = lin(x, p + "attn_qkv")
                    q, k, v = qkv[:, :h], qkv[:, h:2 * h], qkv[:, 2 * h:]
                else:
                    q, k, v = lin(x, p + "attn_q"), lin(x, p + "attn_k"), lin(x, p + "attn_v")
                x = ln(x + lin(self.attend(q, k, v), p + "attn_output"), p + "attn_output_norm")
                u = lin(x, p + "ffn_up")
                u = 0.5 * u * (1 + np.tanh(math.sqrt(2 / math.pi) * (u + 0.044715 * u ** 3)))
                xs[i] = ln(x + lin(u, p + "ffn_down"), p + "layer_output_norm")
            del cache
            print(f"   layer {l + 1}/{self.layers}", end="\r", flush=True)
        out = []
        for x in xs:
            c = x[0]
            if self.has("cls.weight"):
                c = np.tanh(self.lin(c[None, :], "cls")[0])
            out.append(float((c @ self.w("cls.output.weight").reshape(-1, h).T)[0] + self.w("cls.output.bias")[0]))
        return out


def main(argv):
    copy = "--juno-copy" in argv
    wanted = [a for a in argv if not a.startswith("--")] or list(MODELS)
    store = os.environ.get("JUNO_MODELS_DIR", os.path.expanduser("~/.cache/juno/models"))
    ref = os.path.join(KIT, "fixtures", "rerank", "reference")
    juno = os.environ.get("JUNO_ROOT", os.path.join(WORKSPACE, "juno"))
    for mid in wanted:
        model = Bert(os.path.join(store, MODELS[mid]))
        rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(ref, mid + ".ids.tsv"), encoding="utf-8")]
        scores = model.scores([[int(i) for i in ids.split(",")] for _, ids in rows])
        out = os.path.join(ref, mid + ".oracle.tsv")
        with open(out, "w", encoding="utf-8") as f:
            f.writelines(pid + "\t" + repr(s) + "\n" for (pid, _), s in zip(rows, scores))
        print(f"== {mid}: {len(rows)} pairs")
        if copy:
            dest = os.path.join(juno, "node", "src", "test", "resources", "rerank")
            os.makedirs(dest, exist_ok=True)
            shutil.copy(out, dest)


if __name__ == "__main__":
    main(sys.argv[1:])
