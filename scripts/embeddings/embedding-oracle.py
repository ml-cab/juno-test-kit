#!/usr/bin/env python3
# embedding-oracle.py -- float64 oracle vectors for the embedding models (maintainer tool)
#
# Computes every corpus text's pooled vector with an independent float64 implementation of the encoder,
# read from the same GGUF file (weights dequantized exactly, activations never rounded). This is the
# correctness oracle for Juno's encoders: the reference engine rounds activations to Q8_0 for Q8_0 weights
# and differs from exact math by up to ~5e-4 cosine on short texts, so it is compared with a looser bound.
#
# Input: fixtures/embeddings/reference/<model-id>.ids.tsv (from embedding-reference.sh).
# Output: fixtures/embeddings/reference/<model-id>.oracle.tsv   text_id <TAB> pooling <TAB> vector
#         (raw, not normalized); with --juno-copy also into $JUNO_ROOT/node/src/test/resources/embeddings/.
#
# Usage: python3 -I embedding-oracle.py [--juno-copy] [model-id ...]
#        python3 -I embedding-oracle.py --probe-resources
#   --probe-resources  computes nothing: writes the kit's probe resources
#                      src/main/resources/cab/ml/juno/kit/embeddings/<model-id>.tsv (text_id, text, oracle vector)
#                      for the texts in PROBE_TEXTS, from the existing oracle.tsv and corpus.tsv
# Needs numpy and llama.cpp's gguf-py (GGUF_PY, default ../llama.cpp/llama.cpp/gguf-py beside the workspace).
# Models: $JUNO_MODELS_DIR or ~/.cache/juno/models, flat (<dir>/<file>), as the model store keeps them.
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
    "nomic-embed-text-v1.5": "nomic-embed-text-v1.5.Q8_0.gguf",
    "bge-small-en-v1.5": "bge-small-en-v1.5-q8_0.gguf",
    "all-minilm-l6-v2": "all-MiniLM-L6-v2-Q8_0.gguf",
}
POOLING = {1: "mean", 2: "cls"}
# Short corpus texts the kit's embedding probes send: plain English, the question and its answer, accents, CJK.
PROBE_TEXTS = ["c01", "c03", "c04", "c06", "c09"]


def probe_resources():
    ref = os.path.join(KIT, "fixtures", "embeddings", "reference")
    texts = dict(l.rstrip("\n").split("\t", 1) for l in open(os.path.join(ref, "corpus.tsv"), encoding="utf-8"))
    dest = os.path.join(KIT, "src", "main", "resources", "cab", "ml", "juno", "kit", "embeddings")
    os.makedirs(dest, exist_ok=True)
    for mid in MODELS:
        oracle = {}
        for l in open(os.path.join(ref, mid + ".oracle.tsv"), encoding="utf-8"):
            tid, _pooling, vec = l.rstrip("\n").split("\t")
            oracle[tid] = vec
        with open(os.path.join(dest, mid + ".tsv"), "w", encoding="utf-8") as f:
            for tid in PROBE_TEXTS:
                f.write(tid + "\t" + texts[tid] + "\t" + oracle[tid] + "\n")
        print(f"== {mid}: {len(PROBE_TEXTS)} probe texts")


class Model:
    def __init__(self, path):
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        self.arch = self.meta("general.architecture")
        p = self.arch + "."
        self.layers = int(self.meta(p + "block_count"))
        self.width = int(self.meta(p + "embedding_length"))
        self.heads = int(self.meta(p + "attention.head_count"))
        self.eps = float(self.meta(p + "attention.layer_norm_epsilon"))
        self.pooling = POOLING[int(self.meta(p + "pooling_type"))]
        self.rope_base = float(self.meta(p + "rope.freq_base")) if self.arch == "nomic-bert" else 0.0
        self.cache = {}

    def meta(self, key):
        return self.r.fields[key].contents()

    def w(self, name):
        if name not in self.cache:
            t = self.t[name]
            a = dequantize(t.data, t.tensor_type).astype(np.float64)
            # GGUF dims are innermost first: [in, out] -> numpy [out, in]
            self.cache[name] = a.reshape([int(d) for d in reversed(t.shape)])
        return self.cache[name]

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

    def rope(self, x):
        """Split-half (NEOX) rotation of every head: pair (i, i + hd/2), angle pos * base^(-2i/hd)."""
        hd = self.width // self.heads
        half = hd // 2
        pos = np.arange(x.shape[0], dtype=np.float64)[:, None]
        ang = pos * self.rope_base ** (-2.0 * np.arange(half, dtype=np.float64) / hd)[None, :]
        c, s = np.cos(ang), np.sin(ang)
        out = x.copy()
        for h in range(self.heads):
            o = h * hd
            a, b = x[:, o:o + half], x[:, o + half:o + hd]
            out[:, o:o + half] = a * c - b * s
            out[:, o + half:o + hd] = a * s + b * c
        return out

    def encode(self, ids):
        h = self.width
        x = self.w("token_embd.weight")[ids] + self.w("token_types.weight")[0]
        if self.arch == "bert":
            x = x + self.w("position_embd.weight")[: len(ids)]
        x = self.ln(x, "token_embd_norm")
        for l in range(self.layers):
            p = f"blk.{l}."
            if self.arch == "bert":
                q, k, v = self.lin(x, p + "attn_q"), self.lin(x, p + "attn_k"), self.lin(x, p + "attn_v")
            else:  # nomic-bert: fused Q|K|V rows, RoPE on Q and K
                qkv = self.lin(x, p + "attn_qkv")
                q, k, v = self.rope(qkv[:, :h]), self.rope(qkv[:, h:2 * h]), qkv[:, 2 * h:]
            x = self.ln(x + self.lin(self.attend(q, k, v), p + "attn_output"), p + "attn_output_norm")
            if self.arch == "bert":  # GELU (tanh form)
                u = self.lin(x, p + "ffn_up")
                u = 0.5 * u * (1 + np.tanh(math.sqrt(2 / math.pi) * (u + 0.044715 * u ** 3)))
            else:  # SwiGLU: silu(gate x) * (up x)
                g = self.lin(x, p + "ffn_gate")
                u = g / (1 + np.exp(-g)) * self.lin(x, p + "ffn_up")
            x = self.ln(x + self.lin(u, p + "ffn_down"), p + "layer_output_norm")
        assert x.shape[1] == h
        return x.mean(0) if self.pooling == "mean" else x[0]


def main(argv):
    if "--probe-resources" in argv:
        probe_resources()
        return
    copy = "--juno-copy" in argv
    ids_wanted = [a for a in argv if not a.startswith("--")] or list(MODELS)
    store = os.environ.get("JUNO_MODELS_DIR", os.path.expanduser("~/.cache/juno/models"))
    ref = os.path.join(KIT, "fixtures", "embeddings", "reference")
    juno = os.environ.get("JUNO_ROOT", os.path.join(WORKSPACE, "juno"))
    for mid in ids_wanted:
        model = Model(os.path.join(store, MODELS[mid]))
        lines = []
        for line in open(os.path.join(ref, mid + ".ids.tsv"), encoding="utf-8"):
            tid, ids = line.rstrip("\n").split("\t")
            vec = model.encode([int(i) for i in ids.split(",")])
            lines.append(tid + "\t" + model.pooling + "\t" + ",".join(repr(float(f)) for f in vec))
        out = os.path.join(ref, mid + ".oracle.tsv")
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"== {mid}: {len(lines)} texts, dim {model.width}, pooling {model.pooling}")
        if copy:
            dest = os.path.join(juno, "node", "src", "test", "resources", "embeddings")
            os.makedirs(dest, exist_ok=True)
            shutil.copy(out, dest)


if __name__ == "__main__":
    main(sys.argv[1:])
