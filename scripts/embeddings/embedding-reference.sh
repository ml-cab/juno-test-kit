#!/usr/bin/env bash
# embedding-reference.sh -- reference token ids and pooled vectors for the embedding models
#
# Maintainer tool (needs jq). For every model below, runs llama.cpp's llama-tokenize and llama-embedding on the fixed
# corpus in juno-test-kit/fixtures/embeddings/ and writes two TSV files per model:
#   <model-id>.ids.tsv       text_id <TAB> comma-separated token ids ([CLS] ... [SEP] included)
#   <model-id>.vectors.tsv   text_id <TAB> pooling <TAB> comma-separated raw pooled vector (not normalized)
# and corpus.tsv (text_id <TAB> text, every text id used).
# Text ids: c01..c16 (corpus.txt lines), l512 (corpus-long-512.txt), l2048 (corpus-long-2048.txt, only for
# models whose context holds it). Pooling is the file's own pooling_type (llama-embedding default), named
# in the vectors file as mean or cls.
#
# Usage: embedding-reference.sh [--out DIR] [--juno-copy]
#   --out DIR      output directory (default: fixtures/embeddings/reference)
#   --juno-copy    also copy corpus and ids into $JUNO_ROOT/tokenizer/src/test/resources/embeddings/ and
#                  ids and vectors into $JUNO_ROOT/node/src/test/resources/embeddings/
#
# Environment:
#   LLAMA_CPP_BIN  directory with llama-tokenize and llama-embedding
#                  (default: ../llama.cpp/llama.cpp/build/bin beside the workspace)
#   JUNO_MODELS_DIR  model directory (default ~/.cache/juno/models); files flat (<dir>/<file>), as the model store keeps them
#   JUNO_ROOT        the Juno checkout for --juno-copy (default: ../juno beside the kit)
set -euo pipefail
KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JUNO_ROOT="${JUNO_ROOT:-${KIT_ROOT}/../juno}"

FIX="${KIT_ROOT}/fixtures/embeddings"
OUT="${FIX}/reference"
JUNO_COPY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --juno-copy) JUNO_COPY=1; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

BIN="${LLAMA_CPP_BIN:-$(cd "${KIT_ROOT}/../.." && pwd)/llama.cpp/llama.cpp/build/bin}"
for tool in llama-tokenize llama-embedding; do
  [[ -x "${BIN}/${tool}" ]] || { echo "missing ${BIN}/${tool}; set LLAMA_CPP_BIN" >&2; exit 2; }
done
STORE="${JUNO_MODELS_DIR:-${HOME}/.cache/juno/models}"

# model-id | relative file | context length | pooling_type of the file (checked 2026-12-08)
MODELS=(
  "nomic-embed-text-v1.5|nomic-embed-text-v1.5.Q8_0.gguf|2048|mean"
  "bge-small-en-v1.5|bge-small-en-v1.5-q8_0.gguf|512|cls"
  "all-minilm-l6-v2|all-MiniLM-L6-v2-Q8_0.gguf|512|mean"
)

mkdir -p "${OUT}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

# One text per line, with its id, in corpus order.
texts_for() {
  local ctx="$1" n=0 line
  while IFS= read -r line; do
    n=$((n + 1)); printf 'c%02d\t%s\n' "${n}" "${line}"
  done < "${FIX}/corpus.txt"
  printf 'l512\t%s\n' "$(cat "${FIX}/corpus-long-512.txt")"
  if (( ctx >= 2048 )); then printf 'l2048\t%s\n' "$(cat "${FIX}/corpus-long-2048.txt")"; fi
}

for spec in "${MODELS[@]}"; do
  IFS='|' read -r id rel ctx pooling <<< "${spec}"
  model="${STORE}/${rel}"
  [[ -f "${model}" ]] || { echo "missing model ${model}" >&2; exit 2; }
  echo "== ${id}"
  texts_for "${ctx}" > "${WORK}/texts.tsv"
  cut -f2 "${WORK}/texts.tsv" > "${WORK}/texts.txt"
  if (( ctx >= 2048 )); then cp "${WORK}/texts.tsv" "${OUT}/corpus.tsv"; fi

  : > "${OUT}/${id}.ids.tsv"
  while IFS=$'\t' read -r tid text; do
    printf '%s' "${text}" > "${WORK}/one.txt"
    ids="$("${BIN}/llama-tokenize" -m "${model}" -f "${WORK}/one.txt" --ids --log-disable 2>/dev/null | tail -1)"
    ids="${ids//[\[\] ]/}"
    printf '%s\t%s\n' "${tid}" "${ids}" >> "${OUT}/${id}.ids.tsv"
  done < "${WORK}/texts.tsv"

  # One prompt per line; raw vectors (--embd-normalize -1); pooling = the file's pooling_type.
  "${BIN}/llama-embedding" -m "${model}" -f "${WORK}/texts.txt" -c "${ctx}" -b "${ctx}" -ub "${ctx}" \
    --embd-normalize -1 --embd-output-format array -t 4 ${LLAMA_EMBD_ARGS:-} 2>"${WORK}/embd.log" > "${WORK}/embd.json" \
    || { cat "${WORK}/embd.log" >&2; exit 1; }
  # text ids from texts.tsv, in order, beside the engine's vectors; a count mismatch stops the script
  jq -r --rawfile ids "${WORK}/texts.tsv" --arg pooling "${pooling}" '
    ($ids | split("\n") | map(select(length > 0) | split("\t")[0])) as $tid
    | if length != ($tid | length) then error("expected \($tid | length) vectors, got \(length)") else . end
    | to_entries[] | "\($tid[.key])\t\($pooling)\t\(.value | map(tostring) | join(","))"' \
    "${WORK}/embd.json" > "${OUT}/${id}.vectors.tsv"
  echo "   $(wc -l < "${OUT}/${id}.ids.tsv") texts, dim $(head -1 "${OUT}/${id}.vectors.tsv" | cut -f3 | tr ',' '\n' | wc -l)"
done

BUILD="$(git -C "${BIN}/../.." rev-parse --short HEAD 2>/dev/null || echo unknown)"
printf 'generator\tembedding-reference.sh\nreference_build\t%s\ngenerated_utc\t%s\n' \
  "${BUILD}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${OUT}/README.tsv"

if (( JUNO_COPY )); then
  # tokenizer: texts and ids (token-id parity); node: ids and vectors (encoder parity, no tokenizer needed)
  tok="${JUNO_ROOT}/tokenizer/src/test/resources/embeddings"
  node="${JUNO_ROOT}/node/src/test/resources/embeddings"
  mkdir -p "${tok}" "${node}"
  cp "${OUT}/corpus.tsv" "${OUT}"/*.ids.tsv "${tok}/"
  cp "${OUT}"/*.ids.tsv "${OUT}"/*.vectors.tsv "${node}/"
  echo "copied to ${tok} and ${node}"
fi
