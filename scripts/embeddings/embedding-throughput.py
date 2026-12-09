#!/usr/bin/env python3
# embedding-throughput.py -- encoder throughput of Juno against llama.cpp's llama-server (maintainer tool)
#
# For each embedding model, serves the same file with each engine in turn (never both at once) on the same
# thread count, and times POST /v1/embeddings with batches of 32 inputs at three input lengths. Reports input
# tokens per second (prompt_tokens of the response / wall time) per engine, the median of --reps timed requests
# after --warmup untimed ones, min and max, and the Juno / reference ratio. Reported, not gated.
#
# Usage: python3 -I embedding-throughput.py --out DIR [--threads 8] [--reps 5] [--warmup 2]
#        [--engines juno,reference] [--juno-jvm "-Dkey=value ..."] [--label NAME] [model-id ...]
#   --juno-jvm  extra JVM arguments for Juno (JUNO_JVM_OPTS), e.g. "-Djuno.encoder.batchRows=1"
#   --label     names this configuration in the output files and results.tsv
# Needs: Juno built in ../juno (./juno launcher), llama-server in LLAMA_CPP_BIN (default
# ../llama.cpp/llama.cpp/build/bin beside the workspace), the models flat in JUNO_MODELS_DIR or
# ~/.cache/juno/models. Writes DIR/results.tsv, DIR/INDEX.md and one server log per engine and model.
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(os.path.dirname(HERE))
WORKSPACE = os.path.dirname(KIT)
JUNO = os.environ.get("JUNO_ROOT", os.path.join(WORKSPACE, "juno"))
BIN = os.environ.get("LLAMA_CPP_BIN", os.path.join(os.path.dirname(WORKSPACE), "llama.cpp", "llama.cpp", "build", "bin"))
STORE = os.environ.get("JUNO_MODELS_DIR", os.path.expanduser("~/.cache/juno/models"))

MODELS = {
    "all-minilm-l6-v2": ("all-MiniLM-L6-v2-Q8_0.gguf", 512),
    "bge-small-en-v1.5": ("bge-small-en-v1.5-q8_0.gguf", 512),
    "nomic-embed-text-v1.5": ("nomic-embed-text-v1.5.Q8_0.gguf", 2048),
}
BATCH = 32
# Approximate WordPiece tokens per input ([CLS] and [SEP] included); the exact count is read from the response.
LENGTHS = {"short": 16, "medium": 128, "long": 480}
# Common words that are one WordPiece each in these vocabularies, so an input of n words is n + 2 tokens.
WORDS = ("the of and to in is was for on with as at by from that this it are be he she they we you one two "
         "time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue").split()


def text(tokens, seed):
    # One word per token for this vocabulary (all words are whole pieces); seed varies the text per input.
    n = max(1, tokens - 2)
    return " ".join(WORDS[(seed + i) % len(WORDS)] for i in range(n))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code} on port {port}: {e.read().decode(errors='replace')[:300]}")
    return time.perf_counter() - t0, data


def wait(port, proc, log, limit=300):
    end = time.time() + limit
    while time.time() < end:
        if proc.poll() is not None:
            raise SystemExit(f"server exited {proc.returncode}; see {log}")
        try:
            post(port, {"input": ["ready"]})
            return
        except (Exception, SystemExit):  # not listening yet, or 503 while the model loads
            time.sleep(1)
    raise SystemExit(f"server did not answer within {limit} s; see {log}")


JUNO_JVM = ""


def serve(engine, file, ctx, threads, port, log):
    if engine == "juno":
        cmd = [os.path.join(JUNO, "juno"), "local", "--model-path", file, "--api-port", str(port), "--cpu",
               "--threads", str(threads)]
        stdin = subprocess.PIPE  # the embed console reads stdin; keep it open
    else:
        cmd = [os.path.join(BIN, "llama-server"), "-m", file, "--embeddings", "--port", str(port), "-t", str(threads),
               "-c", str(ctx * BATCH), "-b", str(ctx), "-ub", str(ctx), "-np", str(BATCH)]
        stdin = subprocess.DEVNULL
    f = open(log, "w")
    f.write(("JUNO_JVM_OPTS=" + JUNO_JVM + " " if engine == "juno" and JUNO_JVM else "") + " ".join(cmd) + "\n")
    f.flush()
    env = dict(os.environ)
    if engine == "juno" and JUNO_JVM:
        env["JUNO_JVM_OPTS"] = (env.get("JUNO_JVM_OPTS", "") + " " + JUNO_JVM).strip()
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=stdin, cwd=JUNO, env=env)


def measure(port, reps, warmup, model):
    rows = {}
    for name, tokens in LENGTHS.items():
        if tokens > MODELS[model][1]:
            continue
        body = {"input": [text(tokens, i) for i in range(BATCH)]}
        for _ in range(warmup):
            post(port, body)
        rates, prompt = [], 0
        for _ in range(reps):
            dt, data = post(port, body)
            prompt = data.get("usage", {}).get("prompt_tokens", 0)
            rates.append(prompt / dt)
        rows[name] = (prompt, statistics.median(rates), min(rates), max(rates))
    return rows


def main(argv):
    global JUNO_JVM
    out, threads, reps, warmup, models = None, 8, 5, 2, []
    engines, label = ["juno", "reference"], "default"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out":
            out = argv[i + 1]; i += 2
        elif a == "--threads":
            threads = int(argv[i + 1]); i += 2
        elif a == "--reps":
            reps = int(argv[i + 1]); i += 2
        elif a == "--warmup":
            warmup = int(argv[i + 1]); i += 2
        elif a == "--engines":
            engines = argv[i + 1].split(","); i += 2
        elif a == "--juno-jvm":
            JUNO_JVM = argv[i + 1]; i += 2
        elif a == "--label":
            label = argv[i + 1]; i += 2
        else:
            models.append(a); i += 1
    if not out:
        raise SystemExit("--out DIR is required")
    os.makedirs(out, exist_ok=True)
    results = []
    for model in models or list(MODELS):
        file, ctx = MODELS[model]
        path = os.path.join(STORE, file)
        per = {}
        for engine in engines:
            port = free_port()
            log = os.path.join(out, f"{engine}-{label}-{model}.log")
            proc = serve(engine, path, ctx, threads, port, log)
            try:
                wait(port, proc, log)
                per[engine] = measure(port, reps, warmup, model)
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for engine, rows in per.items():
            for name, (prompt, med, lo, hi) in rows.items():
                results.append((label, engine, model, name, prompt, med, lo, hi))
                print(f"{label:12s} {engine:9s} {model:22s} {name:6s} tokens {prompt:6d}  {med:9.1f} t/s "
                      f"(min {lo:.1f}, max {hi:.1f})", flush=True)
    path = os.path.join(out, "results.tsv")
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write("label\tengine\tmodel\tlength\tprompt_tokens\ttps_median\ttps_min\ttps_max\n")
        for row in results:
            f.write("\t".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    return results


if __name__ == "__main__":
    main(sys.argv[1:])
