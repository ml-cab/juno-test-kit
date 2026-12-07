#!/usr/bin/env bash
# check-plan-thresholds.sh — enforce the planning tree's numeric-threshold rule.
#
# Execution rule 7 of the gap-closure program says every tier with a performance
# gate states a concrete pass/fail number, and that the rule is machine-checked.
# This is that check. It reads only the planning tree (juno-planning/tiers/, a
# private checkout beside this one): no model, no GPU, no build, and it runs in
# well under a second.
#
# Layout read: one directory per tier, tiers/<number>-<name>/, holding README.md
# (its first "Status" line is the tier's status), exit-criteria.md, tests.md,
# scope.md, step files NN-<name>.md and record.md. "A tier file" below means all
# of a tier directory's .md files except agent prompts (*.prompt.md), read
# together. The program files (milestone and end-of-plan tables, rules) are in
# tiers/0000-gap-closure-program/. The infra series (*-infra-*) and its roadmap
# (0000-infra-roadmap) predate these rules and are not checked.
#
# Checks, each a failure (exit 1), never a warning:
#   1. Every TIER-*.md that mentions a perf gate (any capitalization) carries at
#      least one **Threshold block holding a numeral and a comparison operator
#      (>=, <=, >, <, or their Unicode forms). A tier that has no gate says so with
#      an explicit **No perf gate** declaration instead, which exempts it.
#   2. No exit criterion (a "- [ ]" or "- [x]" line) says "no unexplained
#      regression", the phrasing rule 7 replaced with numbers.
#   3. Every row of the program's intermediate-milestone table (target.md) is well formed, and
#      an active milestone asks for more than its reference reading — a milestone
#      already met before its tier starts measures nothing. A retired row must show
#      a reference that really does meet it.
#   4. Every ticked exit criterion ("- [x]", read with its indented notes) that
#      states a threshold (it contains Threshold, perf gate, >=, <=, or their
#      Unicode forms) cites a juno-test-kit/perf-compare/<dir> (or the older
#      docs/perf-compare/<dir> or ../perf-compare/<dir>)
#      that exists on disk, or carries an explicit **Evidence (not published):**
#      marker naming the evidence it was scored on. Checks 1 to 3 prove a number
#      was written down; this one proves something was scored against it.
#   5. A tier whose Status line does not say "complete" names this script in its
#      own file, and, if it has a perf gate, names the README's "Standing
#      throughput and allocation gate" (any capitalization). A rule stated only
#      in the program files is a rule
#      the executor of a tier does not read.
#   6. No perf-compare/ path carrying a tier number (-tier04b-...) that does not
#      exist on disk: that is a prescription for a new tier-numbered directory,
#      and perf-compare/ is linked from a shipped doc.
#   7. The program's end-of-plan target table (target.md) obeys check 3's rules: well formed,
#      and no active target already met by its reference reading.
#   8. No exit criterion of an open tier (read with its indented notes) lets a
#      threshold close as "reported missed" ("met or reported missed", "reported
#      as missed", "the miss reported plainly", "documents precisely why not")
#      unless it cites an **Owner decision. A threshold a tier may
#      close on by writing its miss down is a report, not a gate.
#   9. Every paragraph of the program files or of an open tier file that says
#      "no tier owns" or "unowned" links a tier file (](<...>.md)): the tier that owns
#      the work, or the tier record where the owner decided to leave it unowned.
#      An unowned carry-forward with no link is work nobody reads again.
#  10. A tier whose Status line does not say "complete" has a "## Kit probes"
#      section with at least one list item: the hardware validation kit's probes
#      that cover its change and the ones it adds (execution rule 10). A kit that
#      no tier is told to extend falls behind the code it measures.
#
# The documentation-hardening tier (0014-docs-hardening) is excluded from checks
# 1 and the standing-gate half of 5: it names the strings to describe them.
#
# Usage:
#   scripts/performance-tests/check-plan-thresholds.sh              # check ../juno-planning/tiers
#   scripts/performance-tests/check-plan-thresholds.sh --tiers DIR  # check another copy
#   ... --perf-compare DIR   # resolve checks 4 and 6 here (default perf-compare)
# JUNO_PLANNING_ROOT names the planning checkout when it is not beside this one.

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/perf-paths.sh"
TIERS_DIR="${PLANNING_ROOT}/tiers"
PERF_DIR="${PERF_COMPARE}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tiers|--plan) TIERS_DIR="$2"; shift 2 ;;
    --perf-compare) PERF_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,69p' "$0" | sed 's/^# \?//'; exit 0 ;;
    *) printf 'check-plan-thresholds: unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

[[ -d "$TIERS_DIR" ]] || { printf 'check-plan-thresholds: no tiers directory: %s (set JUNO_PLANNING_ROOT or --tiers)\n' "$TIERS_DIR" >&2; exit 2; }
PROGRAM_DIR="${TIERS_DIR}/0000-gap-closure-program"
[[ -d "$PROGRAM_DIR" ]] || { printf 'check-plan-thresholds: no program directory: %s\n' "$PROGRAM_DIR" >&2; exit 2; }

failures=0
fail() {
  printf 'FAIL  %s\n' "$*"
  failures=$((failures + 1))
}

# A **Threshold block runs from its line to the next top-level list item, heading
# or end of file, so a threshold stated as a lead-in line plus indented bullets is
# read as one block.
threshold_blocks_ok() {
  awk '
    /\*\*Threshold/ { inblk = 1; blk = ""; }
    inblk && (/^- / || /^#/) && !/\*\*Threshold/ { inblk = 0; if (ok(blk)) found = 1; }
    inblk { blk = blk " " $0 }
    END { if (inblk && ok(blk)) found = 1; exit(found ? 0 : 1) }
    function ok(b) { return (b ~ /[0-9]/) && (b ~ />=|<=|≥|≤|[ *][<>] ?[0-9]/) }
  ' "$1"
}

# Check 4. Prints one line per ticked criterion that states a threshold:
# "<line number>\t<first 70 chars>\t<space-separated cited perf-compare dirs>",
# or "<line number>\tEVIDENCE" when it carries the not-published marker. A criterion
# runs from its "- [x]" line through the indented or blank lines below it.
ticked_threshold_criteria() {
  awk '
    function flush() {
      if (!open) return
      open = 0
      if (crit !~ /Threshold|[Pp]erf gate|>=|<=|≥|≤/) return
      if (crit ~ /\*\*Evidence \(not published\):\*\*/) { printf "%d\tEVIDENCE\n", start; return }
      dirs = ""; rest = crit
      while (match(rest, /(test-kit\/|docs\/|\.\.\/)perf-compare\/[A-Za-z0-9._-]+/)) {
        d = substr(rest, RSTART, RLENGTH); sub(/.*perf-compare\//, "", d)
        dirs = dirs " " d
        rest = substr(rest, RSTART + RLENGTH)
      }
      printf "%d\t%s\t%s\n", start, substr(head, 1, 70), dirs
    }
    /^- \[x\]/ { flush(); open = 1; start = NR; head = $0; crit = $0; next }
    open && (/^[ \t]/ || /^$/) { crit = crit " " $0; next }
    { flush() }
    END { flush() }
  ' "$1"
}

# Check 8. Prints "<line number>\t<first 70 chars>" for each exit criterion
# ("- [ ]" or "- [x]", with its indented notes) that accepts a reported miss in
# place of meeting its threshold and cites no **Owner decision.
missed_escape_criteria() {
  awk '
    function flush() {
      if (!open) return
      open = 0
      if (crit !~ /reported (as )?missed|met or (explicitly )?reported|miss(ed)? (is )?reported|documents? (precisely )?why not/) return
      if (crit ~ /\*\*Owner decision/) return
      printf "%d\t%s\n", start, substr(head, 1, 70)
    }
    /^- \[[ x]\]/ { flush(); open = 1; start = NR; head = $0; crit = $0; next }
    open && /^[ \t]/ { crit = crit " " $0; next }
    { flush() }
    END { flush() }
  ' "$1"
}

# Check 10. Succeeds when the file has a "## Kit probes" heading followed, before
# the next heading, by at least one list item.
kit_probes_section_ok() {
  awk '
    /^## Kit probes[[:space:]]*$/ { insec = 1; next }
    insec && /^#/ { insec = 0 }
    insec && /^- / { found = 1 }
    END { exit(found ? 0 : 1) }
  ' "$1"
}

# Check 9. Prints "<line number>\t<first 70 chars>" for each paragraph (blank-line
# separated) that says "no tier owns" or "unowned" without linking a tier file.
unlinked_unowned_paragraphs() {
  awk '
    function flush() {
      if (para != "" && para ~ /[Nn]o tier owns|[Uu]nowned/ && para !~ /\]\([^)]*\.md/)
        printf "%d\t%s\n", start, substr(first, 1, 70)
      para = ""
    }
    /^[ \t]*$/ { flush(); next }
    { if (para == "") { start = NR; first = $0 } para = para " " $0 }
    END { flush() }
  ' "$1"
}

# The .md files of a tier directory, agent prompts left out, one per line.
tier_files() {
  local f
  for f in "$1"/*.md; do
    [[ -f "$f" && "$f" != *.prompt.md ]] && printf '%s\n' "$f"
  done
}

# Succeeds when the tier's README.md has a first Status line saying complete.
tier_complete() {
  grep -m1 -E '^\**Status' "$1/README.md" 2>/dev/null | grep -qi 'complete'
}

# The tier directories these rules govern: the gap-closure tiers and every tier
# created since, not the program directories and not the infra series.
governed_tiers() {
  local d
  for d in "$TIERS_DIR"/*/; do
    d="${d%/}"
    case "$(basename "$d")" in
      0000-gap-closure-program|0000-infra-roadmap|backlog|*-infra-*) continue ;;
    esac
    [[ -f "$d/README.md" ]] && printf '%s\n' "$d"
  done
}

tier_count=0
while IFS= read -r dir; do
  tier_count=$((tier_count + 1))
  tier="$(basename "$dir")"
  mapfile -t files < <(tier_files "$dir")
  open=1
  tier_complete "$dir" && open=0

  for f in "${files[@]}"; do
    name="${tier}/$(basename "$f")"

    if grep -qE '^- \[[ x]\].*[Nn]o unexplained regression' "$f"; then
      fail "${name}: an exit criterion says 'no unexplained regression' instead of stating its number"
    fi

    while IFS=$'\t' read -r line head dirs; do
      [[ -n "$line" ]] || continue
      [[ "$head" == EVIDENCE ]] && continue
      for d in $dirs; do
        [[ -d "${PERF_DIR}/${d}" ]] \
          || fail "${name}:${line}: ticked threshold criterion cites perf-compare/${d}, which does not exist"
      done
      if [[ -z "${dirs// /}" ]]; then
        fail "${name}:${line}: ticked threshold criterion cites no perf-compare/<dir> and has no **Evidence (not published):** marker: ${head}"
      fi
    done < <(ticked_threshold_criteria "$f")

    # Check 8: an open tier's exit criterion may not close a threshold as "reported missed".
    if (( open )); then
      while IFS=$'\t' read -r line head; do
        [[ -n "$line" ]] || continue
        fail "${name}:${line}: exit criterion lets a threshold close as reported missed without an **Owner decision: ${head}"
      done < <(missed_escape_criteria "$f")
    fi
  done

  # Check 5: an open tier carries the program's per-tier obligations in its own files.
  has_gate=0
  if grep -qi 'perf gate' "${files[@]}" && ! grep -q '\*\*No perf gate' "${files[@]}"; then
    has_gate=1
  fi
  if (( open )); then
    grep -q 'check-plan-thresholds\.sh' "${files[@]}" \
      || fail "${tier}: open tier never names check-plan-thresholds.sh (execution rule 7: it is each tier's first test)"
    if (( has_gate )) && [[ "$tier" != 0014-docs-hardening ]] \
        && ! grep -qi 'Standing throughput and allocation gate' "${files[@]}"; then
      fail "${tier}: open tier with a perf gate never names the Standing throughput and allocation gate (perf-gate skill)"
    fi
    # Check 10: an open tier names the kit probes for its change.
    kit_ok=0
    for f in "${files[@]}"; do
      kit_probes_section_ok "$f" && { kit_ok=1; break; }
    done
    (( kit_ok )) || fail "${tier}: open tier has no '## Kit probes' section listing its kit probes (execution rule 10)"
  fi

  [[ "$tier" == 0014-docs-hardening ]] && continue
  (( has_gate )) || continue
  if ! grep -q '\*\*Threshold' "${files[@]}"; then
    fail "${tier}: mentions a perf gate but has no **Threshold block (or an explicit **No perf gate declaration)"
  else
    blocks_ok=0
    for f in "${files[@]}"; do
      threshold_blocks_ok "$f" && { blocks_ok=1; break; }
    done
    (( blocks_ok )) || fail "${tier}: has a **Threshold block, but none carries both a numeral and a comparison operator"
  fi
done < <(governed_tiers)

(( tier_count > 0 )) || fail "no tier directories under ${TIERS_DIR}"

# The files checks 6 and 9 read: the program files and every file of an open tier.
open_files() {
  local dir
  tier_files "$PROGRAM_DIR"
  while IFS= read -r dir; do
    tier_complete "$dir" || tier_files "$dir"
  done < <(governed_tiers)
}
mapfile -t scanned < <(open_files)

# Check 6: a tier-numbered perf-compare directory that does not exist is a
# prescription for one. Citing an existing directory stays allowed. A closed
# tier's record is history, not a prescription.
while IFS= read -r hit; do
  [[ -n "$hit" ]] || continue
  src="${hit%%:*}"; path="${hit#*:}"
  dir="${path#*perf-compare/}"; dir="${dir%%/*}"
  [[ -d "${PERF_DIR}/${dir}" ]] \
    || fail "${src#"${TIERS_DIR}"/}: prescribes a tier-numbered perf-compare directory '${dir}'; name it for what it measures"
done < <(grep -oE 'perf-compare/[A-Za-z0-9<>._-]*-[Tt]ier[0-9][A-Za-z0-9<>._-]*' "${scanned[@]}" 2>/dev/null | sort -u)

# Check 9: an unowned carry-forward links the tier that owns it or decided it.
for f in "${scanned[@]}"; do
  while IFS=$'\t' read -r line head; do
    [[ -n "$line" ]] || continue
    fail "${f#"${TIERS_DIR}"/}:${line}: says 'no tier owns'/'unowned' but links no tier file owning or deciding it: ${head}"
  done < <(unlinked_unowned_paragraphs "$f")
done

# Checks 3 and 7: a threshold table in the program's target.md, read from the rows after its
# marker to the end of that table. Columns: <kind> | Metric | Scope | Threshold |
# Reference | Status. $1 is the marker regex, $2 the label used in messages.
check_threshold_table() {
  local marker="$1" what="$2" rows row after metric scope threshold reference status thr ref label
  rows="$(awk -v m="$marker" '
    $0 ~ m { armed = 1; next }
    armed && /^\|/ { intable = 1; print; next }
    intable && !/^\|/ { exit }
  ' "$readme" | tail -n +3)"
  if [[ -z "$rows" ]]; then
    fail "target.md: no ${what} table found after its marker"
    return
  fi
  while IFS= read -r row; do
    IFS='|' read -r _ after metric scope threshold reference status _ <<<"$row"
    after="$(xargs <<<"$after")"; status="$(xargs <<<"$status")"
    thr="$(grep -oE '[0-9]+(\.[0-9]+)?' <<<"$threshold" | head -1 || true)"
    ref="$(grep -oE '[0-9]+(\.[0-9]+)?' <<<"$reference" | head -1 || true)"
    label="${what} row (${after}): $(xargs <<<"$metric") ($(xargs <<<"$scope"))"
    if [[ -z "$thr" ]] || ! grep -qE '>=|≥' <<<"$threshold"; then
      fail "${label}: threshold '$(xargs <<<"$threshold")' is not of the form '>= number'"
      continue
    fi
    case "$status" in
      active)
        if grep -qi 'unmeasured' <<<"$reference"; then
          continue
        fi
        if [[ -z "$ref" ]]; then
          fail "${label}: reference reading '$(xargs <<<"$reference")' is neither a number nor 'unmeasured'"
        elif awk -v t="$thr" -v r="$ref" 'BEGIN { exit !(r >= t) }'; then
          fail "${label}: already met by its reference reading (reference ${ref} >= threshold ${thr}); retire it or raise it"
        fi
        ;;
      retired*)
        if [[ -z "$ref" ]] || ! awk -v t="$thr" -v r="$ref" 'BEGIN { exit !(r >= t) }'; then
          fail "${label}: marked retired but the reference reading does not meet it"
        fi
        ;;
      *)
        fail "${label}: status '${status}' is neither 'active' nor 'retired'"
        ;;
    esac
  done <<<"$rows"
}

readme="${PROGRAM_DIR}/target.md"
if [[ ! -f "$readme" ]]; then
  fail "target.md missing under ${PROGRAM_DIR}"
else
  check_threshold_table '\\*\\*Intermediate milestones\\*\\*' "milestone"
  check_threshold_table '^\\*\\*End-of-plan targets, machine-read' "end-of-plan target"
fi

if (( failures > 0 )); then
  printf 'check-plan-thresholds: %d failure(s)\n' "$failures"
  exit 1
fi
printf 'check-plan-thresholds: ok (%d tiers, milestone and end-of-plan tables checked)\n' "$tier_count"
