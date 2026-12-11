#!/usr/bin/env bash
# kernel-ab.sh -- CPU kernel A/B for segment weights: the pre-tier jar (byte[] weights) against the candidate with its
# synthetic weights in a read-only native segment (-Djuno.microbench.nativeWeights=true, the form loaded weights take).
#
# Runs A B A B ... for ROUNDS rounds: CpuDecodeBatchMicrobench (the microbench's five shapes, then Q5_K and Q8_0, in
# that fixed order: the integer gemm's JIT profile depends on which format ran first), CpuPrefillKernelVariantMicrobench
# (both from the jar) and FloatPathBench.java (beside this script); --decode-only runs the first alone. Every JSON line
# goes to OUT/results.jsonl tagged with side and round; score-kernel-ab.py scores it. Clocks must be pinned
# (performance governor, turbo off) unless --unpinned, which makes the run a reading. --threads N (or JUNO_THREADS)
# sets the thread count (default: all). Each round's header line on stderr carries the clock state and load average.
#
# Usage: kernel-ab.sh --baseline JAR --candidate JAR --out DIR [--rounds 3] [--threads N] [--unpinned] [--decode-only]
set -euo pipefail
BASE="" CAND="" OUT="" ROUNDS=3 UNPINNED=0 DECODE_ONLY=0 THREADS="${JUNO_THREADS:-}"
SHAPES=12:2048:2048,12:5632:2048,14:2048:5632,12:11008:2048,14:2048:11008,13:2048:2048,8:2048:2048
while [[ $# -gt 0 ]]; do
	case "$1" in
	--baseline) BASE="$2"; shift 2 ;;
	--candidate) CAND="$2"; shift 2 ;;
	--out) OUT="$2"; shift 2 ;;
	--rounds) ROUNDS="$2"; shift 2 ;;
	--threads) THREADS="$2"; shift 2 ;;
	--unpinned) UNPINNED=1; shift ;;
	--decode-only) DECODE_ONLY=1; shift ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ -f "$BASE" && -f "$CAND" && -n "$OUT" ]] || { echo "usage: $0 --baseline JAR --candidate JAR --out DIR" >&2; exit 2; }
if (( ! UNPINNED )); then
	[[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" == performance ]] || { echo "pin clocks first: governor" >&2; exit 1; }
	[[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo 1)" == 1 ]] || { echo "pin clocks first: turbo" >&2; exit 1; }
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THREADS="${THREADS:-$(nproc)}"
[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "--threads wants a positive integer" >&2; exit 2; }
mkdir -p "$OUT"
: > "$OUT/results.jsonl"
JVM=(java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseG1GC -XX:+AlwaysPreTouch
	"-Djava.util.concurrent.ForkJoinPool.common.parallelism=$((THREADS - 1))" "-Djuno.threads=$THREADS")
tag() { # side round -> prefixes every JSON line with side and round
	sed -n "s/^{\(.*\)}\$/{\"side\":\"$1\",\"round\":$2,\1}/p" >> "$OUT/results.jsonl"
}
for r in $(seq 1 "$ROUNDS"); do
	for side in A B; do
		if [[ $side == A ]]; then jar="$BASE"; extra=(); fb=(); else jar="$CAND"; extra=(-Djuno.microbench.nativeWeights=true); fb=(native); fi
		echo "== round $r, side $side, $(date -u +%H:%M:%S), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null), no_turbo $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null), load $(cut -d' ' -f1 /proc/loadavg)" >&2
		"${JVM[@]}" -Xms2g -Xmx2g "${extra[@]}" -cp "$jar" cab.ml.juno.node.CpuDecodeBatchMicrobench --shapes "$SHAPES" \
			| sed 's/^{/{"bench":"decode-batch",/' | tag "$side" "$r"
		(( DECODE_ONLY )) && continue
		"${JVM[@]}" -Xms6g -Xmx6g "${extra[@]}" -cp "$jar" cab.ml.juno.node.CpuPrefillKernelVariantMicrobench \
			| sed 's/^{/{"bench":"prefill",/' | tag "$side" "$r"
		"${JVM[@]}" -Xmx2g -Djuno.threads=2 -cp "$jar" "$HERE/FloatPathBench.java" "${fb[@]}" | tag "$side" "$r"
	done
done
echo "pinned=$(( ! UNPINNED )) threads=$THREADS rounds=$ROUNDS decode_only=$DECODE_ONLY" > "$OUT/run.txt"
python3 "$HERE/score-kernel-ab.py" "$OUT/results.jsonl" | tee "$OUT/score.md"
