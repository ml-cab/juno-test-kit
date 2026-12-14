#!/usr/bin/env bash
# wait-and-run.sh: holds the owner's sudo while a change is implemented, then runs its pinned gate and pinned steps
# unattended, as soon as the implementer has prepared them.
#
# The owner starts it when the work starts, in a terminal left open, as the owner (never as root: the runs would
# write root-owned files):
#   juno-test-kit/scripts/gate/wait-and-run.sh <dir>
# It asks for sudo once and keeps the timestamp alive while it waits. When <dir>/READY appears, it checks the
# request, waits until no Maven, test or Juno server process is running (nothing may share the machine with a
# pinned run), checks every jar's hash again, then runs:
#   1. the standing gate, when READY names sides: scripts/gate/run-gate.sh with READY's settings;
#   2. each step line, in READY's order, with the CPU pinned (performance governor, turbo off; restored after),
#      whatever the gate's outcome.
# READY is data, never code: only the kit's own run-gate.sh and scripts under scripts/bench/ or scripts/loading/
# run. A request that does not check out is renamed READY.rejected-<UTC> with the reason in the same name plus
# .reason, and the waiting goes on, so a fixed READY can follow. One request is run, then it exits.
# Ctrl-C stops it at any point; nothing is pinned until a run starts.
#
# The implementer writes READY last, after the tests passed and the jars are in place: write READY.tmp, check it
# with `wait-and-run.sh --check <dir>/READY.tmp`, then rename it to READY.
#
# READY, one directive per line; # starts a comment; words are split on spaces (no quoting, no spaces in a word):
#   side LABEL JAR SHA256       a gate side, JAR an absolute path, SHA256 the first 16 or more hex digits of its
#                               sha256sum; the first side is the baseline (run-gate.sh --side LABEL=JAR)
#   side-args LABEL ARGS...     run-gate.sh --side-args LABEL="ARGS"
#   lanes L | rounds N | models M | gpu-n-prompt N | cpu-n-prompt N | no-tree-check     as run-gate.sh
#   pass ARGS...                passed to every compare-llama-cpp.sh call (run-gate.sh -- ARGS)
#   jar PATH SHA256             another file a step reads, checked like a side's jar
#   step SCRIPT ARGS...         SCRIPT is scripts/bench/<name> or scripts/loading/<name> of this kit (.sh run with
#                               bash, .py with python3 -I), run from the kit's root
# In ARGS, @RUN@ stands for this run's directory, <dir>/run-<UTC>; the gate writes <dir>/run-<UTC>/gate.
#
# Writes <dir>/run-<UTC>/log and <dir>/RESULT (the gate's and each step's exit, the overall exit), and renames
# READY to READY.done-<UTC>. Exit: 0 everything met, 1 a gate missed or a step failed, 2 setup error.
#
# Other modes: --check FILE (check a request and print what it would run; no sudo, no waiting), --selftest.

set -uo pipefail

PERF_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PERF_SCRIPTS}/../lib/perf-paths.sh"

POLL_S=${WAIT_POLL_S:-30}
HEARTBEAT_S=1800
BUSY=${WAIT_BUSY:-'org.codehaus.plexus.classworlds|surefirebooter|surefire.booter|java .*-shaded\.jar'}

die() { echo "wait-and-run: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^set -uo/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; }
now() { date +%H:%M:%S; }
utc() { date -u +%Y%m%dT%H%M%SZ; }

# ── the request ─────────────────────────────────────────────────────────────────────────────────────────────────

SIDES=()
declare -A SIDE_SHA=() SIDE_ARGS=()
GATE_OPTS=()
PASS=()
JARS=()
STEPS=()
ERRORS=()

reset_request() {
  SIDES=(); SIDE_SHA=(); SIDE_ARGS=(); GATE_OPTS=(); PASS=(); JARS=(); STEPS=(); ERRORS=()
}

hash_ok() { # FILE WANT: WANT is 16 or more hex digits, a prefix of FILE's sha256
  local have
  have=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)
  [[ -n $have && $have == "$2"* ]]
}

check_file_hash() { # WHAT PATH SHA
  if [[ $2 != /* ]]; then ERRORS+=("$1 $2: not an absolute path")
  elif [[ ! -f $2 ]]; then ERRORS+=("$1 $2: no such file")
  elif ! [[ $3 =~ ^[0-9a-f]{16,64}$ ]]; then ERRORS+=("$1 $2: '$3' is not 16 to 64 lowercase hex digits")
  elif ! hash_ok "$2" "$3"; then ERRORS+=("$1 $2: sha256 $(sha256sum "$2" | cut -c1-16) does not start with $3")
  fi
}

# parse_request FILE: fills the arrays above; ERRORS lists what does not hold.
parse_request() {
  reset_request
  local line n=0 key l
  local -a w
  [[ -f $1 ]] || { ERRORS+=("no request file $1"); return; }
  while IFS= read -r line || [[ -n $line ]]; do
    n=$((n + 1))
    line=${line%%#*}
    read -r -a w <<<"$line"
    [[ ${#w[@]} -eq 0 ]] && continue
    key=${w[0]}
    case $key in
      side)
        if [[ ${#w[@]} -ne 4 ]]; then ERRORS+=("line $n: side wants LABEL JAR SHA256"); continue; fi
        l=${w[1]}
        if ! [[ $l =~ ^[A-Za-z0-9_-]+$ ]]; then ERRORS+=("line $n: side label '$l': letters, digits, - or _ only")
        elif [[ -n ${SIDE_SHA[$l]+x} ]]; then ERRORS+=("line $n: side $l is given twice")
        else
          SIDES+=("$l=${w[2]}"); SIDE_SHA[$l]=${w[3]}
          check_file_hash "line $n: side $l jar" "${w[2]}" "${w[3]}"
        fi ;;
      side-args)
        if [[ ${#w[@]} -lt 3 ]]; then ERRORS+=("line $n: side-args wants LABEL ARGS..."); continue; fi
        SIDE_ARGS[${w[1]}]="${w[*]:2}" ;;
      lanes)
        [[ ${#w[@]} -eq 2 && ${w[1]} =~ ^(gpu|cpu)(,(gpu|cpu))?$ ]] || { ERRORS+=("line $n: lanes wants gpu, cpu or both, comma-separated"); continue; }
        GATE_OPTS+=(--lanes "${w[1]}") ;;
      rounds | gpu-n-prompt | cpu-n-prompt)
        [[ ${#w[@]} -eq 2 && ${w[1]} =~ ^[1-9][0-9]*$ ]] || { ERRORS+=("line $n: $key wants a positive number"); continue; }
        GATE_OPTS+=("--$key" "${w[1]}") ;;
      models)
        [[ ${#w[@]} -eq 2 ]] || { ERRORS+=("line $n: models wants one comma-separated list"); continue; }
        GATE_OPTS+=(--models "${w[1]}") ;;
      no-tree-check)
        [[ ${#w[@]} -eq 1 ]] || { ERRORS+=("line $n: no-tree-check takes no value"); continue; }
        GATE_OPTS+=(--no-tree-check) ;;
      pass)
        [[ ${#w[@]} -ge 2 ]] || { ERRORS+=("line $n: pass wants ARGS"); continue; }
        PASS+=("${w[@]:1}") ;;
      jar)
        if [[ ${#w[@]} -ne 3 ]]; then ERRORS+=("line $n: jar wants PATH SHA256"); continue; fi
        JARS+=("${w[1]} ${w[2]}")
        check_file_hash "line $n: jar" "${w[1]}" "${w[2]}" ;;
      step)
        if [[ ${#w[@]} -lt 2 ]]; then ERRORS+=("line $n: step wants SCRIPT ARGS..."); continue; fi
        if ! [[ ${w[1]} =~ ^scripts/(bench|loading)/[A-Za-z0-9._-]+\.(sh|py)$ ]]; then
          ERRORS+=("line $n: step ${w[1]}: only scripts/bench/<name> or scripts/loading/<name> (.sh or .py) of the kit")
        elif [[ ! -f $KIT_ROOT/${w[1]} ]]; then
          ERRORS+=("line $n: step ${w[1]}: no such script in $KIT_ROOT")
        else
          STEPS+=("${w[*]:1}")
        fi ;;
      *) ERRORS+=("line $n: unknown directive '$key'") ;;
    esac
  done <"$1"
  for l in "${!SIDE_ARGS[@]}"; do
    [[ -n ${SIDE_SHA[$l]+x} ]] || ERRORS+=("side-args names $l, which is no side")
  done
  if [[ ${#SIDES[@]} -eq 1 ]]; then ERRORS+=("one side only: a gate needs a baseline and at least one scored side"); fi
  if [[ ${#SIDES[@]} -eq 0 && ${#GATE_OPTS[@]} -gt 0 ]]; then ERRORS+=("gate settings without sides"); fi
  if [[ ${#SIDES[@]} -eq 0 && ${#STEPS[@]} -eq 0 ]]; then ERRORS+=("nothing to run: no side and no step"); fi
}

hashes_still_hold() { # after the wait: every jar is still the one READY named
  local s l p sha bad=0
  for s in "${SIDES[@]}"; do
    l=${s%%=*}; p=${s#*=}
    hash_ok "$p" "${SIDE_SHA[$l]}" || { echo "side $l jar $p changed since READY was checked"; bad=1; }
  done
  for s in "${JARS[@]}"; do
    read -r p sha <<<"$s"
    hash_ok "$p" "$sha" || { echo "jar $p changed since READY was checked"; bad=1; }
  done
  return "$bad"
}

gate_command() { # RUN: the run-gate.sh command line, one word per line
  local s l
  printf '%s\n' "$PERF_SCRIPTS/run-gate.sh"
  for s in "${SIDES[@]}"; do printf '%s\n' --side "$s"; done
  for l in "${!SIDE_ARGS[@]}"; do printf '%s\n' --side-args "$l=${SIDE_ARGS[$l]//@RUN@/$1}"; done
  printf '%s\n' "${GATE_OPTS[@]}" --out "$1/gate"
  if [[ ${#PASS[@]} -gt 0 ]]; then printf '%s\n' -- "${PASS[@]//@RUN@/$1}"; fi
}

step_command() { # RUN STEP: the step's command line, one word per line
  local -a w
  read -r -a w <<<"$2"
  case ${w[0]} in
    *.sh) printf '%s\n' bash "$KIT_ROOT/${w[0]}" ;;
    *.py) printf '%s\n' python3 -I "$KIT_ROOT/${w[0]}" ;;
  esac
  if [[ ${#w[@]} -gt 1 ]]; then printf '%s\n' "${w[@]:1}" | sed "s#@RUN@#$1#g"; fi
}

print_plan() { # RUN
  local st
  if [[ ${#SIDES[@]} -gt 0 ]]; then echo "gate: $(gate_command "$1" | tr '\n' ' ')"; fi
  for st in "${STEPS[@]}"; do echo "step (CPU pinned): $(step_command "$1" "$st" | tr '\n' ' ')"; done
}

# ── pinning for the steps ───────────────────────────────────────────────────────────────────────────────────────

PINNED=0 PREV_GOV="" TURBO_FILE="" PREV_TURBO=""
pin_cpu() {
  local -a govs=(/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)
  [[ -e ${govs[0]} ]] || { echo "no cpufreq governor files: the CPU cannot be pinned"; return 1; }
  PREV_GOV=$(cat "${govs[0]}")
  printf 'performance\n' | sudo -n tee "${govs[@]}" >/dev/null || { echo "could not set the performance governor"; return 1; }
  PINNED=1
  local off
  if [[ -e /sys/devices/system/cpu/intel_pstate/no_turbo ]]; then TURBO_FILE=/sys/devices/system/cpu/intel_pstate/no_turbo; off=1
  elif [[ -e /sys/devices/system/cpu/cpufreq/boost ]]; then TURBO_FILE=/sys/devices/system/cpu/cpufreq/boost; off=0
  fi
  if [[ -n $TURBO_FILE ]]; then
    PREV_TURBO=$(cat "$TURBO_FILE")
    printf '%s\n' "$off" | sudo -n tee "$TURBO_FILE" >/dev/null || { echo "could not turn turbo off"; return 1; }
  fi
  echo "pinned: governor $(cat "${govs[0]}")${TURBO_FILE:+, $TURBO_FILE $(cat "$TURBO_FILE")}"
}
unpin_cpu() {
  ((PINNED)) || return 0
  printf '%s\n' "$PREV_GOV" | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null ||
    echo "warning: could not restore the governor ($PREV_GOV)"
  if [[ -n $TURBO_FILE ]]; then
    printf '%s\n' "$PREV_TURBO" | sudo -n tee "$TURBO_FILE" >/dev/null || echo "warning: could not restore $TURBO_FILE"
  fi
  PINNED=0
  echo "clocks restored (governor $PREV_GOV)"
}

# ── running ─────────────────────────────────────────────────────────────────────────────────────────────────────

run_request() { # DIR RUN: the gate, then the steps; prints the RESULT lines last, as "RESULT ..."
  local dir=$1 run=$2 rc gate_rc=none overall=0 st i=0
  local -a cmd
  if [[ ${#SIDES[@]} -gt 0 ]]; then
    mapfile -t cmd < <(gate_command "$run")
    echo "$(now) gate: ${cmd[*]}"
    "${cmd[@]}"
    gate_rc=$?
    echo "$(now) gate exit $gate_rc"
    [[ $gate_rc -eq 0 ]] || overall=1
    [[ $gate_rc -eq 2 ]] && overall=2
  fi
  echo "RESULT gate $gate_rc ${run}/gate/score.txt"
  if [[ ${#STEPS[@]} -gt 0 ]]; then
    trap 'unpin_cpu' EXIT
    trap 'exit 130' INT TERM
    if pin_cpu; then
      for st in "${STEPS[@]}"; do
        i=$((i + 1))
        mapfile -t cmd < <(step_command "$run" "$st")
        echo "$(now) step $i: ${cmd[*]}"
        (cd "$KIT_ROOT" && "${cmd[@]}")
        rc=$?
        echo "$(now) step $i exit $rc"
        echo "RESULT step $i $rc ${st%% *}"
        [[ $rc -eq 0 ]] || { [[ $overall -eq 0 ]] && overall=1; }
      done
    else
      echo "RESULT step all 2 the CPU could not be pinned; no step ran"
      overall=2
    fi
    unpin_cpu
    trap - EXIT INT TERM
  fi
  echo "RESULT exit $overall"
  return "$overall"
}

wait_until_quiet() { # no Maven, test or Juno process may share the machine with a pinned run
  local since last
  pgrep -f "$BUSY" >/dev/null || return 0
  since=$(date +%s); last=$since
  echo "$(now) waiting for these to finish (nothing may share the machine with a pinned run):"
  pgrep -af "$BUSY" | cut -c1-160 | sed 's/^/  /'
  while pgrep -f "$BUSY" >/dev/null; do
    if (($(date +%s) - last >= HEARTBEAT_S)); then
      last=$(date +%s)
      echo "$(now) still waiting for them ($(((last - since) / 60)) min):"
      pgrep -af "$BUSY" | cut -c1-160 | sed 's/^/  /'
    fi
    sleep "$POLL_S"
  done
  echo "$(now) the machine is quiet"
}

reject() { # DIR REASON-LINES...
  local dir=$1 stamp
  shift
  stamp=$(utc)
  mv "$dir/READY" "$dir/READY.rejected-$stamp"
  printf '%s\n' "$@" >"$dir/READY.rejected-$stamp.reason"
  echo "$(now) READY rejected (READY.rejected-$stamp.reason):"
  printf '  %s\n' "$@"
  echo "$(now) waiting for a new $dir/READY ..."
}

wait_and_run() { # DIR
  local dir=$1 run start rc
  [[ $EUID -ne 0 ]] || die "run this as yourself, not as root: it asks for sudo itself, and runs as root would write root-owned files"
  [[ -d $dir ]] || die "no directory $dir (create it; the implementer writes READY there)"
  dir=$(cd "$dir" && pwd)
  [[ -e $dir/READY ]] && echo "$(now) a READY is already there; it is checked now"
  sudo -v || die "sudo failed"
  (while true; do sudo -n true; sleep 50; done) 2>/dev/null &
  local keepalive=$!
  trap 'kill '"$keepalive"' 2>/dev/null; unpin_cpu' EXIT
  trap 'exit 130' INT TERM

  start=$(date +%s)
  echo "$(now) holding sudo; waiting for $dir/READY (Ctrl-C stops)"
  local last=$start
  while true; do
    if [[ -f $dir/READY ]]; then
      parse_request "$dir/READY"
      if [[ ${#ERRORS[@]} -gt 0 ]]; then reject "$dir" "${ERRORS[@]}"; continue; fi
      echo "$(now) READY found:"
      sed 's/^/  /' "$dir/READY"
      wait_until_quiet
      local changed
      if ! changed=$(hashes_still_hold); then reject "$dir" "$changed"; continue; fi
      run="$dir/run-$(utc)"
      mkdir -p "$run"
      echo "$(now) running; log: $run/log"
      run_request "$dir" "$run" 2>&1 | tee "$run/log"
      rc=${PIPESTATUS[0]}
      mv "$dir/READY" "$dir/READY.done-${run##*/run-}"
      { echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "request READY.done-${run##*/run-}"; echo "log $run/log"
        sed -n 's/^RESULT //p' "$run/log"; } >"$dir/RESULT"
      echo "$(now) done, exit $rc; summary: $dir/RESULT"
      exit "$rc"
    fi
    if (($(date +%s) - last >= HEARTBEAT_S)); then
      last=$(date +%s)
      echo "$(now) still waiting ($(((last - start) / 60)) min), sudo held"
    fi
    sleep "$POLL_S"
  done
}

# ── self-test ───────────────────────────────────────────────────────────────────────────────────────────────────

ST_FAILS=0
st_ok() { if eval "$2"; then echo "  ok   $1"; else echo "  FAIL $1"; ST_FAILS=$((ST_FAILS + 1)); fi; }
st_errors() { parse_request "$1"; printf '%s\n' "${ERRORS[@]}"; }

selftest() {
  local t a b ha hb out
  t=$(mktemp -d)
  trap "rm -rf '$t'" EXIT
  printf 'baseline' >"$t/a.jar"; printf 'candidate' >"$t/b.jar"
  ha=$(sha256sum "$t/a.jar" | cut -c1-16); hb=$(sha256sum "$t/b.jar" | cut -c1-64)
  a="$t/a.jar"; b="$t/b.jar"

  cat >"$t/good" <<EOF
# the close gate and a pinned kernel A/B
side A $a $ha
side B-off $b $hb
side B-on $b $hb   # the same jar, the flag alternated
side-args B-off --mmap-weights off
side-args B-on --mmap-weights on
lanes gpu,cpu
rounds 3
pass --threads 6
jar $b $hb
step scripts/bench/gather-tax-microbench.sh @RUN@/gather-tax
EOF
  out=$(st_errors "$t/good")
  st_ok "a well-formed request has no errors" '[[ -z $out ]]'
  parse_request "$t/good"
  out=$(print_plan /R)
  st_ok "the gate runs the kit's run-gate.sh with every side, in order" \
    'grep -q -- "run-gate.sh --side A=$a --side B-off=$b --side B-on=$b " <<<"$out"'
  st_ok "side flags pass through whole" 'grep -q -- "--side-args B-on=--mmap-weights on" <<<"$out"'
  st_ok "settings, the output folder and the compare flags pass through" \
    'grep -q -- "--lanes gpu,cpu --rounds 3 --out /R/gate -- --threads 6" <<<"$out"'
  st_ok "@RUN@ becomes the run folder in a step" \
    'grep -q -- "step (CPU pinned): bash $KIT_ROOT/scripts/bench/gather-tax-microbench.sh /R/gather-tax" <<<"$out"'

  printf 'side A %s %s\nside B %s 0000000000000000\n' "$a" "$ha" "$b" >"$t/badhash"
  st_ok "a jar whose hash differs is refused" 'st_errors "$t/badhash" | grep -q "does not start with 0000000000000000"'
  printf 'side A %s %s\nside B b.jar %s\n' "$a" "$ha" "$hb" >"$t/relative"
  st_ok "a relative jar path is refused" 'st_errors "$t/relative" | grep -q "not an absolute path"'
  printf 'side A %s %s\nside B %s abc\n' "$a" "$ha" "$b" >"$t/shorthash"
  st_ok "a hash shorter than 16 hex digits is refused" 'st_errors "$t/shorthash" | grep -q "not 16 to 64"'
  printf 'step scripts/gate/run-gate.sh --selftest\nstep scripts/bench/../../juno-kit.sh\nstep /bin/sh -c id\n' >"$t/badstep"
  out=$(st_errors "$t/badstep")
  st_ok "only scripts/bench and scripts/loading run as steps" \
    '[[ $(grep -c "only scripts/bench/<name> or scripts/loading/<name>" <<<"$out") -eq 3 ]]'
  printf 'step scripts/bench/no-such-script.sh\n' >"$t/nostep"
  st_ok "a step script that does not exist is refused" 'st_errors "$t/nostep" | grep -q "no such script"'
  printf 'side A %s %s\nside B %s %s\nrun rm -rf /\n' "$a" "$ha" "$b" "$hb" >"$t/unknown"
  st_ok "an unknown directive is refused" 'st_errors "$t/unknown" | grep -q "unknown directive .run."'
  printf 'side A %s %s\n' "$a" "$ha" >"$t/oneside"
  st_ok "one side is not a gate" 'st_errors "$t/oneside" | grep -q "one side only"'
  printf 'side A %s %s\nside B %s %s\nside-args C --x\n' "$a" "$ha" "$b" "$hb" >"$t/strayargs"
  st_ok "side-args for a side that is not there is refused" 'st_errors "$t/strayargs" | grep -q "names C, which is no side"'
  printf '# nothing\n' >"$t/empty"
  st_ok "a request that runs nothing is refused" 'st_errors "$t/empty" | grep -q "nothing to run"'
  printf 'side A %s %s\nside A %s %s\n' "$a" "$ha" "$b" "$hb" >"$t/twice"
  st_ok "a label given twice is refused" 'st_errors "$t/twice" | grep -q "side A is given twice"'
  printf 'lanes gpu,tpu\nrounds 0\nstep scripts/bench/gather-tax-microbench.sh\n' >"$t/values"
  out=$(st_errors "$t/values")
  st_ok "bad lane and round values are refused" 'grep -q "lanes wants" <<<"$out" && grep -q "rounds wants" <<<"$out"'

  parse_request "$t/good"
  printf 'changed' >"$t/b.jar"
  st_ok "a jar changed after the check is caught before the run" '! hashes_still_hold >/dev/null'

  mkdir -p "$t/req"; printf 'x\n' >"$t/req/READY"
  reject "$t/req" "line 1: unknown directive 'x'" >/dev/null
  st_ok "a rejected request is moved aside with its reason, so a new READY can follow" \
    '[[ ! -e $t/req/READY ]] && grep -q "unknown directive" "$t"/req/READY.rejected-*.reason'

  if ((ST_FAILS)); then echo "[wait-and-run] selftest: $ST_FAILS check(s) failed"; return 1; fi
  echo "[wait-and-run] selftest: all checks passed"
}

# ── arguments ───────────────────────────────────────────────────────────────────────────────────────────────────

case "${1:-}" in
  -h | --help) usage ;;
  --selftest) selftest ;;
  --check)
    [[ $# -eq 2 ]] || die "--check wants one request file"
    parse_request "$2"
    if [[ ${#ERRORS[@]} -gt 0 ]]; then printf 'refused: %s\n' "${ERRORS[@]}"; exit 1; fi
    echo "request ok; it would run (in <dir>/run-<UTC>):"
    print_plan "<dir>/run-<UTC>"
    ;;
  "" | -*) usage >&2; exit 2 ;;
  *) [[ $# -eq 1 ]] || die "one directory, please (see --help)"; wait_and_run "$1" ;;
esac
