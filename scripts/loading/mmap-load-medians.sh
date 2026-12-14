#!/usr/bin/env bash
# mmap-load-medians.sh -- read-and-copy against mapped weight loading, interleaved, N rounds.
#
# Each round runs, in this order: baseline cold, candidate mapped cold, baseline warm, candidate mapped warm with a
# second JVM on the same file (page-cache sharing). Rows go to OUT/results.tsv (mmap-load-bench.sh columns).
#
# Usage: mmap-load-medians.sh --baseline JAR --candidate JAR --model FILE --out DIR [--rounds 3] [--heap 32g]
set -euo pipefail
BASE="" CAND="" MODEL="" OUT="" ROUNDS=3 HEAP=32g
while [[ $# -gt 0 ]]; do
	case "$1" in
	--baseline) BASE="$2"; shift 2 ;;
	--candidate) CAND="$2"; shift 2 ;;
	--model) MODEL="$2"; shift 2 ;;
	--out) OUT="$2"; shift 2 ;;
	--rounds) ROUNDS="$2"; shift 2 ;;
	--heap) HEAP="$2"; shift 2 ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ -f "$BASE" && -f "$CAND" && -f "$MODEL" && -n "$OUT" ]] || { echo "usage: $0 --baseline JAR --candidate JAR --model FILE --out DIR" >&2; exit 2; }
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mmap-load-bench.sh"
for r in $(seq 1 "$ROUNDS"); do
	echo "round $r: $(date -u +%H:%M:%S)" >&2
	bash "$BENCH" --jar "$BASE" --model "$MODEL" --heap "$HEAP" --cold --label "copy-cold-r$r" --out "$OUT" > /dev/null
	bash "$BENCH" --jar "$CAND" --model "$MODEL" --heap "$HEAP" --cold --label "mapped-cold-r$r" --out "$OUT" \
		-- --mmap-weights on > /dev/null
	bash "$BENCH" --jar "$BASE" --model "$MODEL" --heap "$HEAP" --label "copy-warm-r$r" --out "$OUT" > /dev/null
	bash "$BENCH" --jar "$CAND" --model "$MODEL" --heap "$HEAP" --second --label "mapped-warm-r$r" --out "$OUT" \
		-- --mmap-weights on > /dev/null
done
echo "done: $(date -u +%H:%M:%S)" >&2
