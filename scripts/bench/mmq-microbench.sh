#!/usr/bin/env bash
# mmq-microbench.sh: the packed-weight MMQ kernels (Q2_K, Q3_K, Q8_0, Q4_0, IQ4_NL) against the Q4_K kernel, scored.
#
# Runs REPS processes of PackedMmqMicrobench from a Juno jar. Each process times every type on the same shapes in
# four modes (gemv: decode, 1 row; rows8: the decode batch, 8 rows; gemm64 and gemm512: the tiled GEMM of prefill),
# in rounds whose order rotates by one type each round; process i starts its rotation at i * TYPES / REPS. Every JSON
# line goes to OUT/results.jsonl tagged with its process (rep); score-mmq-microbench.py scores each type's speed
# relative to Q4_K within each process, then the median over processes (PASS at >= THRESHOLD, NOISY when the
# processes spread more than 15% of their median). OUT/run.txt records the jar, the GPU, its clocks and the host's
# CPU state before each process; OUT/score.md is the score. Needs CUDA. Pinned CPU clocks are recorded, not required:
# the readings are device times.
#
# Usage: mmq-microbench.sh --jar JAR --out DIR [--reps 3] [--rounds 5] [--threshold 0.85] [--target-ms 30]
#                          [--shapes 4096x4096,14336x4096,4096x14336] [--types Q4_K,Q2_K,Q3_K,Q8_0,Q4_0,IQ4_NL]
#        mmq-microbench.sh --selftest      (the scorer's self-test; needs no GPU)
# Exit: 0 every kernel PASS, 1 a MISS or NOISY row, 2 setup error.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JAR="" OUT="" REPS=3 ROUNDS=5 THRESHOLD=0.85 TARGET_MS=30
SHAPES=4096x4096,14336x4096,4096x14336
TYPES=Q4_K,Q2_K,Q3_K,Q8_0,Q4_0,IQ4_NL
while [[ $# -gt 0 ]]; do
	case "$1" in
	--jar) JAR="$2"; shift 2 ;;
	--out) OUT="$2"; shift 2 ;;
	--reps) REPS="$2"; shift 2 ;;
	--rounds) ROUNDS="$2"; shift 2 ;;
	--threshold) THRESHOLD="$2"; shift 2 ;;
	--target-ms) TARGET_MS="$2"; shift 2 ;;
	--shapes) SHAPES="$2"; shift 2 ;;
	--types) TYPES="$2"; shift 2 ;;
	--selftest) exec python3 -I "$HERE/score-mmq-microbench.py" --selftest ;;
	-h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ -f "$JAR" && -n "$OUT" ]] || { echo "usage: $0 --jar JAR --out DIR (see --help)" >&2; exit 2; }
[[ "$REPS" =~ ^[1-9][0-9]*$ && "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || { echo "--reps and --rounds want positive integers" >&2; exit 2; }
[[ ",$TYPES," == *,Q4_K,* ]] || { echo "--types must include Q4_K, the reference" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: this bench needs CUDA" >&2; exit 2; }
NTYPES=$(tr ',' '\n' <<< "$TYPES" | wc -l)
mkdir -p "$OUT"
: > "$OUT/results.jsonl"
{
	echo "jar $JAR sha256 $(sha256sum "$JAR" | cut -c1-16)"
	echo "reps $REPS rounds $ROUNDS target_ms $TARGET_MS threshold $THRESHOLD"
	echo "shapes $SHAPES"
	echo "types $TYPES"
	echo "gpu $(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader)"
} > "$OUT/run.txt"
state() {
	echo "$(date -u +%H:%M:%S) $1: gpu $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,pstate --format=csv,noheader)," \
		"governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)," \
		"no_turbo $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo unknown)," \
		"load $(cut -d' ' -f1 /proc/loadavg)" | tee -a "$OUT/run.txt" >&2
}
for rep in $(seq 1 "$REPS"); do
	rotation=$(( (rep - 1) * NTYPES / REPS ))
	state "process $rep of $REPS, rotation $rotation"
	java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xms1g -Xmx1g -cp "$JAR" \
		cab.ml.juno.node.PackedMmqMicrobench --shapes "$SHAPES" --types "$TYPES" --rotation "$rotation" \
		--rounds "$ROUNDS" --target-ms "$TARGET_MS" 2> "$OUT/process-$rep.log" \
		| sed -n "s/^{\(.*\)}\$/{\"rep\":$rep,\1}/p" >> "$OUT/results.jsonl"
done
state "done"
set +e
python3 -I "$HERE/score-mmq-microbench.py" "$OUT/results.jsonl" --threshold "$THRESHOLD" > "$OUT/score.md"
rc=$?
set -e
cat "$OUT/score.md"
exit "$rc"
