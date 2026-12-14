#!/usr/bin/env bash
# mmap-load-bench.sh -- load time, time to first token and resident memory of one local-mode load.
#
# Starts `ConsoleMain local` on a model with the REST API on, waits until GET /v1/models answers
# (load done), sends one greedy completion of one token (first token), and samples the JVM's
# /proc/<pid>/status and smaps_rollup every 250 ms throughout. With --cold the model file is evicted
# from the page cache first (dd iflag=nocache; no root needed), so the load reads it from disk.
# With --second a second JVM is started on the same file while the first one still holds it, and
# both are measured (page-cache sharing: the pair's PSS against two independent loads).
#
# Usage:
#   mmap-load-bench.sh --jar JAR --model FILE [--heap 32g] [--cold] [--second] [--label NAME]
#                      [--out DIR] [-- extra ConsoleMain flags, e.g. --mmap-weights on]
#
# Output: one TSV row per JVM on stdout and appended to DIR/results.tsv:
#   label jvm cold load_s first_req_s ttft_s peak_rss_mib peak_anon_mib peak_file_mib
#   rss_ready_mib rss_first_mib pss_first_mib anon_first_mib file_first_mib
# Times are wall-clock seconds from the JVM's start; memory is MiB.
set -euo pipefail
shopt -s inherit_errexit

JAR="" MODEL="" HEAP="32g" COLD=0 SECOND=0 LABEL="run" OUT="" PORT_BASE=18431
EXTRA=()
while [[ $# -gt 0 ]]; do
	case "$1" in
	--jar) JAR="$2"; shift 2 ;;
	--model) MODEL="$2"; shift 2 ;;
	--heap) HEAP="$2"; shift 2 ;;
	--cold) COLD=1; shift ;;
	--second) SECOND=1; shift ;;
	--label) LABEL="$2"; shift 2 ;;
	--out) OUT="$2"; shift 2 ;;
	--) shift; EXTRA=("$@"); break ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ -f "$JAR" && -f "$MODEL" ]] || { echo "usage: $0 --jar JAR --model FILE [...]" >&2; exit 2; }
JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
WORK="$(mktemp -d)"
PID_A="" PID_B=""
cleanup() {
	touch "$WORK/A.peaks.stop" "$WORK/B.peaks.stop" 2>/dev/null || true
	for p in $PID_A $PID_B; do kill "$p" 2>/dev/null || true; done
	for p in $PID_A $PID_B; do wait "$p" 2>/dev/null || true; done
	rm -rf "$WORK"
}
trap cleanup EXIT

now() { date +%s.%N; }
# pid -> "rss anon file" MiB, or nothing when the process is gone
status_mib() {
	awk '$1 == "VmRSS:" { r = $2 } $1 == "RssAnon:" { a = $2 } $1 == "RssFile:" { f = $2 }
		END { if (r != "") printf "%.0f %.0f %.0f\n", r / 1024, a / 1024, f / 1024 }' "/proc/$1/status" 2>/dev/null || true
}

# Samples one pid until it exits or the stop file appears; keeps the peaks in $2.
sample() {
	local pid="$1" peaks="$2" rss anon file pr=0 pa=0 pf=0
	while kill -0 "$pid" 2>/dev/null && [[ ! -f "$peaks.stop" ]]; do
		read -r rss anon file <<< "$(status_mib "$pid")"
		[[ -n "$rss" ]] || break
		(( rss > pr )) && pr=$rss; (( anon > pa )) && pa=$anon; (( file > pf )) && pf=$file
		echo "$pr $pa $pf" > "$peaks"
		sleep 0.25
	done
}

snapshot() { # pid -> "rss anon file pss" MiB now
	local pid="$1"
	local pss mem
	mem=$(status_mib "$pid")
	[[ -n "$mem" ]] || { echo "JVM $pid is gone" >&2; return 1; }
	pss=$(awk '$1 == "Pss:" { printf "%.0f", $2 / 1024 }' "/proc/$pid/smaps_rollup" 2>/dev/null || true)
	echo "$mem ${pss:-0}"
}

start_jvm() { # name port -> sets PID_<name>, T0_<name>
	local name="$1" port="$2"
	mkfifo "$WORK/$name.in"
	local t0; t0=$(now)
	"$JAVA" --enable-preview --enable-native-access=ALL-UNNAMED \
		--add-opens java.base/java.lang=ALL-UNNAMED --add-opens java.base/java.nio=ALL-UNNAMED \
		--add-modules jdk.incubator.vector -XX:+UseG1GC -XX:+AlwaysPreTouch \
		-Xms512m "-Xmx$HEAP" -jar "$JAR" --local --cpu --model-path "$MODEL" \
		--temperature 0 --max-tokens 1 --api-port "$port" "${EXTRA[@]}" \
		< "$WORK/$name.in" > "$WORK/$name.log" 2>&1 &
	local pid=$!
	exec {fd}> "$WORK/$name.in" # keep the console's stdin open
	eval "PID_$name=$pid T0_$name=$t0 FD_$name=$fd"
	sample "$pid" "$WORK/$name.peaks" > /dev/null 2>&1 &
}

wait_ready() { # name port -> seconds from start
	local name="$1" port="$2" pid t0
	eval "pid=\$PID_$name t0=\$T0_$name"
	until curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null 2>&1; do
		kill -0 "$pid" 2>/dev/null || { echo "JVM $name exited during load:" >&2; tail -20 "$WORK/$name.log" >&2; exit 1; }
		sleep 0.1
	done
	awk -v a="$(now)" -v b="$t0" 'BEGIN { printf "%.2f", a - b }'
}

first_token() { # port -> request seconds
	local port="$1" t1 t2
	t1=$(now)
	curl -sf "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
		-d '{"messages":[{"role":"user","content":"Name the capital of France."}],"max_tokens":1,"temperature":0}' \
		> "$WORK/reply.json" \
		|| { echo "completion failed" >&2; exit 1; }
	t2=$(now)
	awk -v a="$t2" -v b="$t1" 'BEGIN { printf "%.2f", a - b }'
}

if (( COLD )); then
	dd if="$MODEL" iflag=nocache count=0 status=none
	echo "evicted $(basename "$MODEL") from the page cache" >&2
fi

measure() { # name port -> appends a row to $WORK/rows
	local name="$1" port="$2" load req ready first pid
	start_jvm "$name" "$port"
	eval "pid=\$PID_$name"
	load=$(wait_ready "$name" "$port")
	ready=$(snapshot "$pid")
	req=$(first_token "$port")
	first=$(snapshot "$pid")
	local ttft; ttft=$(awk -v a="$load" -v b="$req" 'BEGIN { printf "%.2f", a + b }')
	local peaks; peaks=$(cat "$WORK/$name.peaks")
	read -r pr pa pf <<< "$peaks"
	read -r rr _ _ _ <<< "$ready"
	read -r fr fa ff fp <<< "$first"
	printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$LABEL" "$name" "$COLD" "$load" "$req" \
		"$ttft" "$pr" "$pa" "$pf" "$rr" "$fr" "$fp" "$fa" "$ff" >> "$WORK/rows"
}

HEADER=$'label\tjvm\tcold\tload_s\tfirst_req_s\tttft_s\tpeak_rss_mib\tpeak_anon_mib\tpeak_file_mib\trss_ready_mib\trss_first_mib\tpss_first_mib\tanon_first_mib\tfile_first_mib'
measure A "$PORT_BASE"
if (( SECOND )); then
	measure B $((PORT_BASE + 1))
	# re-read A now that B shares the file: rss, pss, anon, file
	read -r ar aa af ap <<< "$(snapshot "$PID_A")"
	printf '%s\tA-after-B\t-\t-\t-\t-\t-\t-\t-\t-\t%s\t%s\t%s\t%s\n' "$LABEL" "$ar" "$ap" "$aa" "$af" >> "$WORK/rows"
fi
ROWS="$(cat "$WORK/rows")"
echo "$HEADER"
echo "$ROWS"
if [[ -n "$OUT" ]]; then
	mkdir -p "$OUT"
	[[ -f "$OUT/results.tsv" ]] || echo "$HEADER" > "$OUT/results.tsv"
	echo "$ROWS" >> "$OUT/results.tsv"
	cp "$WORK/A.log" "$OUT/$LABEL-A.log"
	if [[ -f "$WORK/B.log" ]]; then cp "$WORK/B.log" "$OUT/$LABEL-B.log"; fi
fi
