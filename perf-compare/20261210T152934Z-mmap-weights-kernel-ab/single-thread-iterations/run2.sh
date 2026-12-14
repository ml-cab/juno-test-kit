#!/usr/bin/env bash
# Single-thread decode kernel A/B: A = pre-tier jar, B = previous candidate (native), N = fixed node jar (native), H = fixed (heap segment).
set -u
A=$1; C=$2; NODE=$3; OUT=$4; ROUNDS=${5:-3}
mkdir -p "$OUT"; : > "$OUT/results.txt"
JVM=(java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseG1GC -XX:+AlwaysPreTouch -Xms2g -Xmx2g -Djuno.threads=1)
ARGS=(--shapes 14:2048:5632,12:2048:2048,13:2048:2048,8:2048:2048 --batches 1,8 --reps 5 --target-ms 400 --warmup-ms 1500)
for r in $(seq 1 "$ROUNDS"); do
  for side in A B N H; do
    case $side in A) cp=$A; x=();; B) cp=$C; x=(-Djuno.microbench.nativeWeights=true);; N) cp=$NODE:$C; x=(-Djuno.microbench.nativeWeights=true);; H) cp=$NODE:$C; x=();; esac
    "${JVM[@]}" "${x[@]}" -cp "$cp" cab.ml.juno.node.CpuDecodeBatchMicrobench "${ARGS[@]}" --out "$OUT/$side-$r.md" >/dev/null 2>"$OUT/$side-$r.err"
    grep '^| Q' "$OUT/$side-$r.md" | sed "s/^/$side $r /" >> "$OUT/results.txt"
  done
done
