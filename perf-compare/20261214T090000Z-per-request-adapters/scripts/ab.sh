#!/usr/bin/env bash
# Step 06b gates, TinyLlama Q4_K_M, CPU, greedy, REST decode tokens/s, interleaved A/B, 3 reps.
#  gate 2a: plain server, B >= 0.98x A        gate 2b: --lora-play billing, B >= 0.98x A
#  gate 3 : B --lora-serve, alternating selections >= 0.95x of B --lora-play billing (fixed)
set -u
S=$SCRATCH
OUT=$S/perf06b/raw.tsv
M=$HOME/.cache/juno/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
A_JAR=$S/perf06b/a/juno-player/target/juno-player-0.1.3-shaded.jar
B_JAR=$HOME/dev/juno-space/juno/juno-player/target/juno-player-0.1.3-shaded.jar
L=$S/e2e/billing.lora
cp -f $L $S/perf06b/other.lora
PORT=28801
JAVA="java --enable-preview --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -Xmx3g"
start() { sleep 3600 | $JAVA -jar "$1" --model-path $M --local --cpu --temperature 0 --api-port $PORT "${@:2}" > $S/perf06b/server.log 2>&1 &
  for i in $(seq 1 180); do curl -s localhost:$PORT/v1/models >/dev/null 2>&1 && return 0; sleep 1; done; return 1; }
stop() { ps -eo pid,args | grep -E "api-port $PORT|sleep 3600" | grep -v grep | awk '{print $1}' | xargs -r kill; sleep 3; }
# one request: 128 new tokens; prints completion_tokens and seconds
req() { local t0=$(date +%s.%N); local n=$(curl -s localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"tinyllama\",\"temperature\":0,\"max_tokens\":128,\"min_tokens\":128,\"messages\":[{\"role\":\"user\",\"content\":\"Write a long story about a lighthouse keeper.\"}]$1}" \
  | jq -r '.usage.completion_tokens'); local t1=$(date +%s.%N)
  awk -v n="$n" -v a="$t0" -v b="$t1" 'BEGIN { printf "%s\t%.4f\n", n, b - a }'; }
run() { # label jar loras-json-per-request... ; server args after --
  local label=$1 jar=$2; shift 2; local sels=(); while [[ $1 != -- ]]; do sels+=("$1"); shift; done; shift
  start "$jar" "$@" || { echo "start failed $label"; tail -3 $S/perf06b/server.log; return; }
  req "${sels[0]}" > /dev/null   # warm-up
  local i=0; for k in 1 2 3 4 5 6; do r=$(req "${sels[$((i % ${#sels[@]}))]}"); i=$((i+1)); echo -e "$label\t$rep\t$r" >> $OUT; done
  stop; }
: > $OUT
NONE=''; BILL=',"x_juno_loras":[{"name":"billing"}]'; OTH=',"x_juno_loras":[{"name":"other"}]'; HALF=',"x_juno_loras":[{"name":"billing","scale":0.5}]'
for rep in 1 2 3; do
  run A-plain   $A_JAR "$NONE" --
  run B-plain   $B_JAR "$NONE" --
  run A-play    $A_JAR "$NONE" -- --lora-play $L
  run B-play    $B_JAR "$NONE" -- --lora-play $L
  run B-serve-alt $B_JAR "$BILL" "$OTH" "$HALF" -- --lora-serve billing=$L,other=$S/perf06b/other.lora
done
# t/s per request = tokens / seconds; median (mean of the middle two for an even count), min, max per label
rates() { LC_ALL=C awk -F'\t' -v l="$2" '$1 == l { print $3 / $4 }' "$1" | LC_ALL=C sort -g; }
stats() { rates "$1" "$2" | LC_ALL=C awk -v l="$2" -v f="$3" '{ v[NR] = $1 } END {
  med = NR % 2 ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2
  if (f == "med") { printf "%.6f", med; exit }
  printf "%-12s median %.2f t/s  min %.2f  max %.2f  n=%d  spread %.1f%%\n", l, med, v[1], v[NR], NR, (v[NR] - v[1]) / med * 100 }'; }
ratio() { LC_ALL=C awk -v b="$(stats "$1" "$2" med)" -v a="$(stats "$1" "$3" med)" -v t="$4" 'BEGIN { printf t, b / a }'; }
for lab in $(cut -f1 "$OUT" | sort -u); do stats "$OUT" "$lab"; done
ratio "$OUT" B-plain A-plain 'gate 2a plain  B/A = %.3f  (>= 0.98)\n'
ratio "$OUT" B-play A-play 'gate 2b play   B/A = %.3f  (>= 0.98)\n'
ratio "$OUT" B-serve-alt B-play 'gate 3  serve-alt / B-play = %.3f  (>= 0.95)\n'
