#!/usr/bin/env bash
# Standing decoder A/B, CPU lane: A = release-0.1.3 base (eb895c42), B = the working tree; same kit classes,
# the cab.ml jars swapped. Four sweep models, 128-token prompt, three rounds A then B, clocks pinned.
set -uo pipefail
S=${AB_DIR}
[[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" == performance ]] || { echo "pin clocks first: governor"; exit 1; }
[[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" == 1 ]] || { echo "pin clocks first: turbo"; exit 1; }
M=${HOME}/.cache/juno/models
declare -A FILE=([tinyllama-1.1b]=kit/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf [qwen2.5-3b]=qwen2.5-3b-instruct-q4_k_m.gguf
  [phi-3.5-mini]=Phi-3.5-mini-instruct-Q4_K_M.gguf [mistral-7b]=mistral-7b-instruct-v0.1-q4_k_m.gguf)
declare -A HEAP=([tinyllama-1.1b]=4g [qwen2.5-3b]=5g [phi-3.5-mini]=6g [mistral-7b]=9g)
declare -A PID=([tinyllama-1.1b]=cpu.throughput.tinyllama.128 [qwen2.5-3b]=cpu.throughput.qwen2.5-3b.128
  [phi-3.5-mini]=cpu.throughput.phi-3.5-mini.128 [mistral-7b]=cpu.throughput.mistral-7b.128)
for round in 1 2 3; do for side in A B; do for m in tinyllama-1.1b qwen2.5-3b phi-3.5-mini mistral-7b; do
  out=$S/ab4/$side$round/$m; mkdir -p $out; h=${HEAP[$m]}; f=$M/${FILE[$m]}
  java --enable-preview --enable-native-access=ALL-UNNAMED --add-opens java.base/java.lang=ALL-UNNAMED \
    --add-opens java.base/java.nio=ALL-UNNAMED --add-modules jdk.incubator.vector -XX:+UseG1GC \
    -Xms$h -XX:+AlwaysPreTouch -Xmx$h -cp "$(cat $S/ab/cp$side.txt)" cab.ml.juno.kit.ProbeMain \
    ThroughputProbe ${PID[$m]} $out/report.json nPrompt=128 gpu=false model=$f model.$m=$f logDir=$out \
    > $out/stdout.log 2>&1
  echo "round $round side $side $m exit $?"
done; done; done
