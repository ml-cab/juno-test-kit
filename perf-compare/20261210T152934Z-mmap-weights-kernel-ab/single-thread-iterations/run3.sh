#!/usr/bin/env bash
# Quick single-thread A/B of decode kernels, batch 1. Usage: run3.sh OUT ROUNDS SHAPES side=cp[:native] ...
set -u
OUT=$1; ROUNDS=$2; SHAPES=$3; shift 3
mkdir -p "$OUT"; : > "$OUT/results.txt"
JVM=(java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseG1GC -XX:+AlwaysPreTouch -Xms2g -Xmx2g -Djuno.threads=1)
ARGS=(--shapes "$SHAPES" --batches 1,8 --reps 3 --target-ms 300 --warmup-ms 1500)
for r in $(seq 1 "$ROUNDS"); do
  for spec in "$@"; do
    side=${spec%%=*}; rest=${spec#*=}; cp=${rest%@*}; x=()
    [[ $rest == *@native ]] && x=(-Djuno.microbench.nativeWeights=true)
    "${JVM[@]}" "${x[@]}" -cp "$cp" cab.ml.juno.node.CpuDecodeBatchMicrobench "${ARGS[@]}" --out "$OUT/$side-$r.md" >/dev/null 2>"$OUT/$side-$r.err"
    grep '^| Q' "$OUT/$side-$r.md" | sed "s/^/$side $r /" >> "$OUT/results.txt"
  done
done
