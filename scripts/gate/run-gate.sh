#!/usr/bin/env bash
# run-gate.sh: the standing throughput and allocation gate. A same-hour interleaved A/B of Juno builds through
# compare-llama-cpp.sh with pinned clocks on every invocation, scored on medians. Owner run: needs prompt-free sudo.
#
# Usage:
#   scripts/gate/run-gate.sh --side A=<jar> --side B=<jar> [--side C=<jar> ...] --out <dir> [options] [-- ARGS]
#   scripts/gate/run-gate.sh --score <dir>    score a finished run again; runs nothing
#   scripts/gate/run-gate.sh --selftest       the scoring checks on synthetic runs (no build, model, GPU or sudo)
#
# The first --side is the baseline (the jar from before the change); every other side is scored against it. The
# sides alternate in each round (A B A B A B for two sides and three rounds).
#
# Options:
#   --side LABEL=JAR          a build; repeat it; a label is letters, digits, - or _
#   --side-args LABEL=ARGS    extra compare-llama-cpp.sh flags for one side, for example
#                             --side-args B-on="--mmap-weights on": a flag-on against flag-off gate gives two
#                             sides the same jar and alternates the flag
#   --lanes gpu,cpu           the lanes, in this order (default gpu,cpu)
#   --rounds N                rounds per lane (default 3)
#   --models a,b,...          default: the four sweep models
#   --gpu-n-prompt N          default 512
#   --cpu-n-prompt N          default 128
#   --no-tree-check           skip the check that every scored side's jar is the Juno checkout's own shaded jar
#   -- ARGS                   passed to every compare-llama-cpp.sh invocation
#
# Gates, per lane, model and scored side, on the medians of the rounds:
#   prefill and generation t/s, side over baseline       >= 0.95
#   jfr.allocated_bytes_per_token_in_recording            <= 1.10x (a missing or zero baseline reading fails)
#   jfr.gc_pause_total_ms_in_token_span                   <= 1.25x, or <= 5 ms when the baseline is under 5 ms
#   every run recorded clock_pinned: true; a side whose t/s runs spread more than 15% of their median is NOISY:
#   re-run, not scored
# A reading the harness withheld (null) is left out of the median, never counted as 0.
# Reported, not gated: each side's ratio to the reference tool, greedy output against the baseline, and the top 10
# hot methods of run 1 (hot-methods-<lane>.txt).
#
# Writes <dir>/gate.env (the sides and settings), one compare run per invocation (<dir>/<lane>-<label>-<round>/ and
# its .log), and <dir>/score.txt. Exit: 0 gates met, 1 gates missed or a run failed, 2 usage or setup error.

set -uo pipefail

PERF_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PERF_SCRIPTS}/../lib/perf-paths.sh"

SWEEP=tinyllama-1.1b-chat-v1.0.Q4_K_M,qwen2.5-3b-instruct-q4_k_m,Phi-3.5-mini-instruct-Q4_K_M,mistral-7b-instruct-v0.1-q4_k_m
TPS_MIN=0.95
ALLOC_MAX=1.10
GC_MAX=1.25
GC_FLOOR_MS=5
SPREAD_MAX=0.15

LABELS=()
declare -A JAR=() SIDE_ARGS=() JAR_SHA=()
LANES=gpu,cpu
ROUNDS=3
MODELS=$SWEEP
GPU_NP=512
CPU_NP=128
OUT=""
TREE_CHECK=1
MODE=run
PASS=()
status=0

die() { echo "run-gate: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^set -uo/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; }
need() { [[ $# -ge 2 && -n $2 ]] || die "$1 needs a value"; }

# ── scoring ─────────────────────────────────────────────────────────────────────────────────────────────────────

median() { sort -g | awk '{ a[NR] = $1 } END { if (NR) print a[int((NR + 1) / 2)] }'; }
# readings LANE LABEL MODEL JQ-PATH [SUFFIX]: one value per round that has one.
readings() {
  local i f
  for i in $(seq 1 "$ROUNDS"); do
    f="$OUT/$1-$2-$i/$3-${5:-juno}.json"
    [[ -f $f ]] && jq -r ".$4 // empty" "$f"
  done
}
med() { local v; v=$(readings "$@" | median); echo "${v:-na}"; }
count() { readings "$@" | grep -c .; }
# spread LANE LABEL MODEL JQ-PATH: (max - min) / median over the rounds that have a reading.
spread() {
  readings "$@" | sort -g | awk '{ a[NR] = $1 } END {
    if (NR < 2) { print 0; exit } m = a[int((NR + 1) / 2)]; print (m > 0 ? (a[NR] - a[1]) / m : 0) }'
}
ratio() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.3f", (a > 0 ? b / a : 0) }'; }
holds() { awk -v x="$1" -v y="$3" -v op="$2" 'BEGIN {
  if (op == ">=") exit !(x >= y); if (op == "<=") exit !(x <= y); if (op == "<") exit !(x < y); exit 1 }'; }
fmt() { [[ $1 == na ]] && echo na || awk -v x="$1" -v d="$2" 'BEGIN { printf "%." d "f", x }'; }
fail() { echo "  FAIL: $*"; status=1; }

check_pinned() { # LANE
  local l i hj
  for l in "${LABELS[@]}"; do
    for i in $(seq 1 "$ROUNDS"); do
      hj="$OUT/$1-$l-$i/host.json"
      if [[ ! -f $hj ]]; then
        fail "$1-$l-$i has no host.json: not scorable"
      elif [[ $(jq -r '.clock_pinned' "$hj") != true ]]; then
        fail "$1-$l-$i ran without pinned clocks (clock_pinned is not true): not scorable"
      fi
    done
  done
}

check_spread() { # LANE LABEL MODEL
  local f x
  for f in prompt_eval_tps token_gen_tps; do
    x=$(spread "$1" "$2" "$3" "$f")
    holds "$x" "<=" "$SPREAD_MAX" ||
      fail "$3 $2 $f NOISY: the rounds spread $(fmt "$(awk -v x="$x" 'BEGIN { print x * 100 }')" 0)% of their median (over 15%): re-run, not scored"
  done
}

score_model() { # LANE BASE SIDE MODEL
  local lane=$1 a=$2 b=$3 m=$4
  local ppa ppb tga tgb aa ab ga gb ppr=na tgr=na ar=na
  ppa=$(med "$lane" "$a" "$m" prompt_eval_tps); ppb=$(med "$lane" "$b" "$m" prompt_eval_tps)
  tga=$(med "$lane" "$a" "$m" token_gen_tps);   tgb=$(med "$lane" "$b" "$m" token_gen_tps)
  aa=$(med "$lane" "$a" "$m" jfr.allocated_bytes_per_token_in_recording)
  ab=$(med "$lane" "$b" "$m" jfr.allocated_bytes_per_token_in_recording)
  ga=$(med "$lane" "$a" "$m" jfr.gc_pause_total_ms_in_token_span)
  gb=$(med "$lane" "$b" "$m" jfr.gc_pause_total_ms_in_token_span)
  [[ $ppa != na && $ppb != na ]] && ppr=$(ratio "$ppa" "$ppb")
  [[ $tga != na && $tgb != na ]] && tgr=$(ratio "$tga" "$tgb")
  [[ $aa != na && $ab != na ]] && ar=$(ratio "$aa" "$ab")
  printf '%-14s %9s %9s %6s  %8s %8s %6s  %11s %11s %6s  %6s %6s\n' "$m" "$(fmt "$ppa" 2)" "$(fmt "$ppb" 2)" "$ppr" \
    "$(fmt "$tga" 2)" "$(fmt "$tgb" 2)" "$tgr" "$(fmt "$aa" 0)" "$(fmt "$ab" 0)" "$ar" "$(fmt "$ga" 1)" "$(fmt "$gb" 1)"

  [[ $b == "${LABELS[1]}" ]] && check_spread "$lane" "$a" "$m"
  check_spread "$lane" "$b" "$m"
  local na nb
  na=$(count "$lane" "$a" "$m" token_gen_tps); nb=$(count "$lane" "$b" "$m" token_gen_tps)
  if [[ $tgr != na ]] && (( na < ROUNDS || nb < ROUNDS )); then
    echo "  note: $m generation median over $na ($a) and $nb ($b) of $ROUNDS rounds; the harness withheld the rest"
  fi

  if [[ $ppr == na ]]; then fail "$m $b prefill has no reading on one side: not scorable"
  else holds "$ppr" ">=" "$TPS_MIN" || fail "$m $b prefill below ${TPS_MIN}x ($ppr)"; fi
  if [[ $tgr == na ]]; then
    fail "$m $b generation withheld on every round of one side: not scorable (request-timed api_token_gen_tps" \
      "medians: $(med "$lane" "$a" "$m" api_token_gen_tps) -> $(med "$lane" "$b" "$m" api_token_gen_tps))"
  else holds "$tgr" ">=" "$TPS_MIN" || fail "$m $b generation below ${TPS_MIN}x ($tgr)"; fi
  if [[ $ar == na ]] || ! awk -v x="$aa" 'BEGIN { exit !(x > 0) }'; then
    fail "$m $b allocation per token not scorable (a side without a reading, or a baseline of 0)"
  else holds "$ar" "<=" "$ALLOC_MAX" || fail "$m $b allocation per token above ${ALLOC_MAX}x ($ar)"; fi
  [[ $ga == na ]] && ga=0
  [[ $gb == na ]] && gb=0
  if holds "$ga" "<" "$GC_FLOOR_MS"; then
    holds "$gb" "<=" "$GC_FLOOR_MS" || fail "$m $b GC pause in the token span above ${GC_FLOOR_MS} ms ($gb ms)"
  else
    holds "$(ratio "$ga" "$gb")" "<=" "$GC_MAX" || fail "$m $b GC pause in the token span above ${GC_MAX}x ($(ratio "$ga" "$gb"))"
  fi
}

report_reference() { # LANE SIDE MODEL...
  local lane=$1 s=$2 m pj pr tj tr
  shift 2
  echo "  $s against the reference tool, same runs (reported, not gated): model pp_x tg_x"
  for m in "$@"; do
    pj=$(med "$lane" "$s" "$m" prompt_eval_tps); pr=$(med "$lane" "$s" "$m" prompt_eval_tps llama-cpp)
    tj=$(med "$lane" "$s" "$m" token_gen_tps);   tr=$(med "$lane" "$s" "$m" token_gen_tps llama-cpp)
    if [[ $pj == na || $pr == na || $tj == na || $tr == na ]]; then
      echo "    $m: no reading ($pj $pr $tj $tr)"
    else
      echo "    $m $(ratio "$pr" "$pj") $(ratio "$tr" "$tj")"
    fi
  done
}

report_greedy() { # LANE SIDE MODEL...
  local lane=$1 s=$2 base=${LABELS[0]} m i fa fb same have
  shift 2
  echo "  $s greedy output against $base, round by round (reported, not gated):"
  for m in "$@"; do
    same=0; have=0
    for i in $(seq 1 "$ROUNDS"); do
      fa="$OUT/$lane-$base-$i/$m-generate-rep1-juno-response.json"
      fb="$OUT/$lane-$s-$i/$m-generate-rep1-juno-response.json"
      [[ -f $fa && -f $fb ]] || continue
      have=$((have + 1))
      [[ $(jq -r '.choices[0].message.content' "$fa") == "$(jq -r '.choices[0].message.content' "$fb")" ]] &&
        same=$((same + 1))
    done
    echo "    $m: equal in $same of $have rounds"
  done
}

write_hot_methods() { # LANE
  local lane=$1 m l field f
  IFS=',' read -r -a list <<<"$MODELS"
  {
    for field in top_methods top_native_methods; do
      [[ $field == top_native_methods && $lane != gpu ]] && continue
      echo "== $lane lane, $field, run 1 of each side, top 10 (samples, method)"
      for m in "${list[@]}"; do
        for l in "${LABELS[@]}"; do
          f="$OUT/$lane-$l-1/$m-juno.json"
          echo "--- $m $l"
          [[ -f $f ]] && jq -r --arg f "$field" '.jfr[$f][0:10][]? | "\(.samples)\t\(.method)"' "$f"
        done
      done
    done
  } >"$OUT/hot-methods-$lane.txt"
}

score_all() {
  local lane l
  status=0
  IFS=',' read -r -a lanes <<<"$LANES"
  IFS=',' read -r -a models <<<"$MODELS"
  echo "Gate: $OUT"
  for l in "${LABELS[@]}"; do
    echo "  side $l: ${JAR[$l]:-?} (sha256 ${JAR_SHA[$l]:-?})${SIDE_ARGS[$l]:+, flags: ${SIDE_ARGS[$l]}}"
  done
  for lane in "${lanes[@]}"; do
    echo
    echo "== $lane lane: medians of $ROUNDS rounds, baseline ${LABELS[0]}"
    check_pinned "$lane"
    for l in "${LABELS[@]:1}"; do
      echo "-- $l against ${LABELS[0]}"
      printf '%-14s %9s %9s %6s  %8s %8s %6s  %11s %11s %6s  %6s %6s\n' model pp_base pp_side x tg_base tg_side x \
        alloc_base alloc_side x gc_base gc_side
      local m
      for m in "${models[@]}"; do score_model "$lane" "${LABELS[0]}" "$l" "$m"; done
      report_reference "$lane" "$l" "${models[@]}"
      report_greedy "$lane" "$l" "${models[@]}"
    done
    write_hot_methods "$lane"
  done
  echo
  if [[ $status -eq 0 ]]; then echo "GATES MET"; else echo "GATES MISSED (see the FAIL lines)"; fi
  return "$status"
}

load_env() {
  [[ -f $OUT/gate.env ]] || die "$OUT has no gate.env: not a gate run"
  # shellcheck source=/dev/null
  source "$OUT/gate.env"
}

write_env() {
  local l
  {
    printf 'LABELS=(%s)\n' "$(printf '%q ' "${LABELS[@]}")"
    printf 'LANES=%q\nROUNDS=%q\nMODELS=%q\nGPU_NP=%q\nCPU_NP=%q\n' "$LANES" "$ROUNDS" "$MODELS" "$GPU_NP" "$CPU_NP"
    for l in "${LABELS[@]}"; do
      printf 'JAR[%q]=%q\nJAR_SHA[%q]=%q\nSIDE_ARGS[%q]=%q\n' "$l" "${JAR[$l]}" "$l" "${JAR_SHA[$l]}" \
        "$l" "${SIDE_ARGS[$l]:-}"
    done
  } >"$OUT/gate.env"
}

score_and_save() {
  score_all >"$OUT/score.txt"
  local rc=$?
  cat "$OUT/score.txt"
  return "$rc"
}

# ── running ─────────────────────────────────────────────────────────────────────────────────────────────────────

run_gate() {
  local l lane i rc dir np tree_jar
  [[ ${#LABELS[@]} -ge 2 ]] || die "give at least two --side (the first is the baseline)"
  [[ -n $OUT ]] || die "--out is required"
  [[ -e $OUT/gate.env ]] && die "$OUT already holds a gate run: give a new --out, or score it again with --score"
  [[ $ROUNDS =~ ^[1-9][0-9]*$ ]] || die "--rounds wants a positive number"
  IFS=',' read -r -a lanes <<<"$LANES"
  for lane in "${lanes[@]}"; do [[ $lane == gpu || $lane == cpu ]] || die "unknown lane $lane (gpu or cpu)"; done
  for l in "${!SIDE_ARGS[@]}"; do [[ -n ${JAR[$l]+x} ]] || die "--side-args names $l, which is no --side"; done
  for l in "${LABELS[@]}"; do [[ -f ${JAR[$l]} ]] || die "side $l: no jar at ${JAR[$l]}"; done
  command -v jq >/dev/null || die "jq is required"
  if ((TREE_CHECK)); then
    tree_jar=$(ls "$JUNO_ROOT"/juno-player/target/juno-player-*-shaded.jar 2>/dev/null | head -1)
    [[ -n $tree_jar ]] || die "no shaded jar in $JUNO_ROOT/juno-player/target: build it, or pass --no-tree-check"
    for l in "${LABELS[@]:1}"; do
      cmp -s "$tree_jar" "${JAR[$l]}" ||
        die "side $l (${JAR[$l]}) is not the checkout's jar $tree_jar: rebuild and copy it, or pass --no-tree-check"
    done
  fi
  mkdir -p "$OUT"
  for l in "${LABELS[@]}"; do JAR_SHA[$l]=$(sha256sum "${JAR[$l]}" | cut -c1-16); done
  write_env

  sudo -v || die "pinned clocks need prompt-free sudo: run sudo -v first"
  (while true; do sudo -n true; sleep 50; done) 2>/dev/null &
  local keepalive=$!
  trap 'kill '"$keepalive"' 2>/dev/null' EXIT

  for lane in "${lanes[@]}"; do
    [[ $lane == gpu ]] && np=$GPU_NP || np=$CPU_NP
    for i in $(seq 1 "$ROUNDS"); do
      for l in "${LABELS[@]}"; do
        dir="$OUT/$lane-$l-$i"
        local -a extra=()
        [[ -n ${SIDE_ARGS[$l]:-} ]] && read -r -a extra <<<"${SIDE_ARGS[$l]}"
        echo "=== $lane: $l, round $i of $ROUNDS ($(date +%H:%M:%S))"
        "$PERF_SCRIPTS/compare-llama-cpp.sh" "--$lane" --pin-clocks --models "$MODELS" --n-prompt "$np" \
          --juno-warmup 2 --juno-reps 1 --reps 1 --no-tuned-lane --no-publish \
          --juno-jar "${JAR[$l]}" --out "$dir" "${extra[@]}" "${PASS[@]}" >"$dir.log" 2>&1
        rc=$?
        echo "    exit=$rc (log: $dir.log)"
        [[ $rc -eq 0 ]] || { echo "run-gate: a run failed: see $dir.log" >&2; exit 1; }
      done
    done
  done
  score_and_save
}

# ── self-test ───────────────────────────────────────────────────────────────────────────────────────────────────

# st_side DIR LABEL "pp1 pp2 pp3" "tg1 tg2 tg3" "alloc1 .." "gc1 .." ["pinned1 .."]: three cpu rounds of model m1.
st_side() {
  local dir=$1 label=$2 i
  local -a pp tg al gc pin
  read -r -a pp <<<"$3"; read -r -a tg <<<"$4"; read -r -a al <<<"$5"; read -r -a gc <<<"$6"
  read -r -a pin <<<"${7:-true true true}"
  for i in 0 1 2; do
    local d="$dir/cpu-$label-$((i + 1))"
    mkdir -p "$d"
    printf '{"clock_pinned": %s}\n' "${pin[$i]}" >"$d/host.json"
    jq -n --argjson pp "${pp[$i]}" --argjson tg "${tg[$i]}" --argjson al "${al[$i]}" --argjson gc "${gc[$i]}" \
      '{prompt_eval_tps: $pp, token_gen_tps: $tg,
        jfr: {allocated_bytes_per_token_in_recording: $al, gc_pause_total_ms_in_token_span: $gc}}' >"$d/m1-juno.json"
  done
}

st_env() { # DIR LABEL...
  local dir=$1 l
  shift
  {
    printf 'LABELS=(%s)\nLANES=cpu\nROUNDS=3\nMODELS=m1\n' "$*"
    for l in "$@"; do printf 'JAR[%s]=%s.jar\nJAR_SHA[%s]=0\n' "$l" "$l" "$l"; done
  } >"$dir/gate.env"
}

ST_FAILS=0
# st_expect NAME DIR EXIT [PATTERN...]: score DIR; the exit and every pattern (grep -E) must match.
st_expect() {
  local name=$1 dir=$2 want=$3 out rc p ok=1
  shift 3
  out=$( (LABELS=(); JAR=(); JAR_SHA=(); SIDE_ARGS=(); OUT=$dir; load_env; score_all) 2>&1)
  rc=$?
  [[ $rc -eq $want ]] || ok=0
  for p in "$@"; do grep -q -E -- "$p" <<<"$out" || ok=0; done
  if ((ok)); then
    echo "  ok   $name"
  else
    echo "  FAIL $name (exit $rc, wanted $want; patterns: $*)"
    sed 's/^/       | /' <<<"$out"
    ST_FAILS=$((ST_FAILS + 1))
  fi
}

selftest() {
  command -v jq >/dev/null || die "jq is required"
  local t
  t=$(mktemp -d)
  trap "rm -rf '$t'" EXIT
  local base=("100 100 100" "10 10 10" "1000 1000 1000" "2 2 2")

  mkdir -p "$t/pass"; st_env "$t/pass" A B
  st_side "$t/pass" A "${base[@]}"; st_side "$t/pass" B "98 97 99" "9.8 9.7 9.9" "1050 1040 1060" "4 4 4"
  st_expect "every reading within its bar meets the gate" "$t/pass" 0 '^GATES MET'

  mkdir -p "$t/tg"; st_env "$t/tg" A B
  st_side "$t/tg" A "${base[@]}"; st_side "$t/tg" B "100 100 100" "9 9 9" "1000 1000 1000" "2 2 2"
  st_expect "generation at 0.90x misses" "$t/tg" 1 'FAIL: m1 B generation below 0.95x \(0.900\)' '^GATES MISSED'

  mkdir -p "$t/pp"; st_env "$t/pp" A B
  st_side "$t/pp" A "${base[@]}"; st_side "$t/pp" B "94 94 94" "10 10 10" "1000 1000 1000" "2 2 2"
  st_expect "prefill at 0.94x misses" "$t/pp" 1 'FAIL: m1 B prefill below 0.95x \(0.940\)'

  mkdir -p "$t/alloc"; st_env "$t/alloc" A B
  st_side "$t/alloc" A "${base[@]}"; st_side "$t/alloc" B "100 100 100" "10 10 10" "1200 1200 1200" "2 2 2"
  st_expect "allocation per token at 1.20x misses" "$t/alloc" 1 'allocation per token above 1.10x \(1.200\)'

  mkdir -p "$t/noalloc"; st_env "$t/noalloc" A B
  st_side "$t/noalloc" A "100 100 100" "10 10 10" "null null null" "2 2 2"
  st_side "$t/noalloc" B "100 100 100" "10 10 10" "1000 1000 1000" "2 2 2"
  st_expect "a baseline without an allocation reading misses" "$t/noalloc" 1 'allocation per token not scorable'

  mkdir -p "$t/zeroalloc"; st_env "$t/zeroalloc" A B
  st_side "$t/zeroalloc" A "100 100 100" "10 10 10" "0 0 0" "2 2 2"
  st_side "$t/zeroalloc" B "100 100 100" "10 10 10" "0 0 0" "2 2 2"
  st_expect "a baseline allocation of 0 misses" "$t/zeroalloc" 1 'allocation per token not scorable'

  mkdir -p "$t/gcfloor"; st_env "$t/gcfloor" A B
  st_side "$t/gcfloor" A "100 100 100" "10 10 10" "1000 1000 1000" "3 3 3"
  st_side "$t/gcfloor" B "100 100 100" "10 10 10" "1000 1000 1000" "4.9 4.9 4.9"
  st_expect "GC pause of 4.9 ms over a 3 ms baseline is under the 5 ms floor" "$t/gcfloor" 0 '^GATES MET'

  mkdir -p "$t/gcfloorx"; st_env "$t/gcfloorx" A B
  st_side "$t/gcfloorx" A "100 100 100" "10 10 10" "1000 1000 1000" "3 3 3"
  st_side "$t/gcfloorx" B "100 100 100" "10 10 10" "1000 1000 1000" "6 6 6"
  st_expect "GC pause of 6 ms over a 3 ms baseline misses the floor" "$t/gcfloorx" 1 'GC pause in the token span above 5 ms'

  mkdir -p "$t/gcratio"; st_env "$t/gcratio" A B C
  st_side "$t/gcratio" A "100 100 100" "10 10 10" "1000 1000 1000" "10 10 10"
  st_side "$t/gcratio" B "100 100 100" "10 10 10" "1000 1000 1000" "12 12 12"
  st_side "$t/gcratio" C "100 100 100" "10 10 10" "1000 1000 1000" "13 13 13"
  st_expect "over the floor, GC at 1.20x meets and at 1.30x misses, each side against the first" "$t/gcratio" 1 \
    'FAIL: m1 C GC pause in the token span above 1.25x \(1.300\)'
  if grep -q 'FAIL: m1 B' <<<"$( (LABELS=(); OUT=$t/gcratio; load_env; score_all) 2>&1)"; then
    echo "  FAIL side B is within its bar and must have no FAIL line"; ST_FAILS=$((ST_FAILS + 1))
  else
    echo "  ok   side B within its bar has no FAIL line"
  fi

  mkdir -p "$t/unpinned"; st_env "$t/unpinned" A B
  st_side "$t/unpinned" A "${base[@]}"
  st_side "$t/unpinned" B "100 100 100" "10 10 10" "1000 1000 1000" "2 2 2" "true false true"
  st_expect "a run without pinned clocks is not scorable" "$t/unpinned" 1 'cpu-B-2 ran without pinned clocks'

  mkdir -p "$t/noisy"; st_env "$t/noisy" A B
  st_side "$t/noisy" A "${base[@]}"; st_side "$t/noisy" B "100 100 100" "10 10 12.5" "1000 1000 1000" "2 2 2"
  st_expect "rounds spread 25% of their median are NOISY" "$t/noisy" 1 'm1 B token_gen_tps NOISY: the rounds spread 25%'

  mkdir -p "$t/withheld"; st_env "$t/withheld" A B
  st_side "$t/withheld" A "${base[@]}"; st_side "$t/withheld" B "100 100 100" "null 10 10" "1000 1000 1000" "2 2 2"
  st_expect "a withheld reading is left out of the median, never counted as 0" "$t/withheld" 0 \
    'median over 3 \(A\) and 2 \(B\) of 3 rounds' '^GATES MET'

  mkdir -p "$t/allwithheld"; st_env "$t/allwithheld" A B
  st_side "$t/allwithheld" A "${base[@]}"; st_side "$t/allwithheld" B "100 100 100" "null null null" "1000 1000 1000" "2 2 2"
  st_expect "generation withheld on every round of one side is not scorable" "$t/allwithheld" 1 \
    'm1 B generation withheld on every round of one side: not scorable'

  if ((ST_FAILS)); then echo "[run-gate] selftest: $ST_FAILS check(s) failed"; return 1; fi
  echo "[run-gate] selftest: all checks passed"
}

# ── arguments ───────────────────────────────────────────────────────────────────────────────────────────────────

while [[ $# -gt 0 ]]; do
  case "$1" in
    --side)
      need "$@"; [[ $2 == *=* ]] || die "--side wants LABEL=JAR"
      l=${2%%=*}
      [[ $l =~ ^[A-Za-z0-9_-]+$ ]] || die "--side label '$l': letters, digits, - or _ only"
      [[ -z ${JAR[$l]+x} ]] || die "side $l is given twice"
      LABELS+=("$l"); JAR[$l]=${2#*=}; shift 2 ;;
    --side-args) need "$@"; [[ $2 == *=* ]] || die "--side-args wants LABEL=ARGS"; SIDE_ARGS[${2%%=*}]=${2#*=}; shift 2 ;;
    --lanes) need "$@"; LANES=$2; shift 2 ;;
    --rounds) need "$@"; ROUNDS=$2; shift 2 ;;
    --models) need "$@"; MODELS=$2; shift 2 ;;
    --gpu-n-prompt) need "$@"; GPU_NP=$2; shift 2 ;;
    --cpu-n-prompt) need "$@"; CPU_NP=$2; shift 2 ;;
    --out) need "$@"; OUT=$2; shift 2 ;;
    --no-tree-check) TREE_CHECK=0; shift ;;
    --score) need "$@"; MODE=score; OUT=$2; shift 2 ;;
    --selftest) MODE=selftest; shift ;;
    -h | --help) usage; exit 0 ;;
    --) shift; PASS=("$@"); break ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done

case $MODE in
  selftest) selftest ;;
  score) load_env; score_and_save ;;
  run) run_gate ;;
esac
