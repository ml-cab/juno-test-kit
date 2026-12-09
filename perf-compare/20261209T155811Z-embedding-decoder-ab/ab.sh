#!/usr/bin/env bash
# Standing decoder A/B, CPU lane: A = v0.1.2, B = the tier commit; three rounds of A then B, clocks pinned.
set -euo pipefail
cd "$(dirname "$0")"

AB=../ab
[[ -d $AB/juno-A ]] || git -C ../juno worktree add "$AB/juno-A" v0.1.2
[[ -d $AB/juno-B ]] || git -C ../juno worktree add "$AB/juno-B" 1d23eb9a   # detached: the branch is checked out in ../juno

[[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" == performance ]] || { echo "pin clocks first: governor"; exit 1; }
[[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" == 1 ]] || { echo "pin clocks first: turbo"; exit 1; }

# CPU lane of the standing gate: the four sweep models at a 128-token prompt (this host has no usable GPU).
CPU=cpu.throughput.tinyllama.128,cpu.throughput.qwen2.5-3b.128,cpu.throughput.phi-3.5-mini.128,cpu.throughput.mistral-7b.128

for i in 1 2 3; do
  for side in A B; do
    echo "== round $i, side $side"
    JUNO_ROOT=$(cd "$AB/juno-$side" && pwd) ./juno-kit.sh --probes "$CPU" --yes
  done
done
