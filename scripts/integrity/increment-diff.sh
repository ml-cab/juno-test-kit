#!/usr/bin/env bash
# increment-diff.sh - compare linecounter.sh reports between two git refs
#
# Lives at juno-test-kit/scripts/integrity/; runs linecounter.sh on each
# ref of the juno repository and prints a unified, grouped diff of what
# changed, then the Production .java growth in percent. Read-only: refs are
# exported with `git archive`, the repository is never checked out or stashed.
#
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${JUNO_ROOT:-$SCRIPT_DIR/../../../juno}" 2>/dev/null && pwd)" \
  || { echo "ERROR: juno repository not found; set JUNO_ROOT" >&2; exit 1; }
LINECOUNTER="$SCRIPT_DIR/linecounter.sh"

die() { echo "ERROR: $*" >&2; exit 1; }

usage() {
  cat <<EOF
Usage: [JUNO_ROOT=<juno checkout>] $(basename "$0") <ref1> <ref2>

Compares line-count statistics between two git sources of the juno
repository (default: ../juno beside juno-test-kit).
Each <ref> can be a branch, tag, or commit; WORKTREE means the current
working tree, uncommitted and untracked files included.

Examples:
  $(basename "$0") \$(git -C ../juno merge-base origin/main HEAD) WORKTREE
  $(basename "$0") v0.1.0 v0.1.1
  $(basename "$0") HEAD~10 HEAD
EOF
}

[[ $# -eq 2 ]] || { usage; exit 1; }
REF1="$1"; REF2="$2"

[[ -d "$PROJECT_ROOT/.git" ]] || die "not a git repo: $PROJECT_ROOT (set JUNO_ROOT)"
[[ -x "$LINECOUNTER" ]]       || die "linecounter.sh missing/not executable: $LINECOUNTER"

cd "$PROJECT_ROOT" || die "cannot cd to $PROJECT_ROOT"

# ---- resolve refs to fixed hashes (robust against HEAD moving) ------
resolve() {
  [[ "$1" == "WORKTREE" ]] && { echo WORKTREE; return 0; }
  git rev-parse --verify "$1^{commit}" 2>/dev/null
}
HASH1=$(resolve "$REF1") || die "unknown ref: $REF1"
HASH2=$(resolve "$REF2") || die "unknown ref: $REF2"

# ---- temp files + cleanup ------------------------------------------
# Refs are exported with `git archive` into temp dirs: the repository's
# HEAD, index and working tree are never touched (no checkout, no stash).
TMPROOT=$(mktemp -d -t lc-diff-XXXXXX) || die "mktemp failed"
TMP1="$TMPROOT/ref1.txt"; TMP2="$TMPROOT/ref2.txt"
trap 'rm -rf "$TMPROOT"' EXIT INT TERM

# ---- run linecounter for one ref -----------------------------------
run_for_ref() {
  local label="$1" hash="$2" outfile="$3" dir
  if [[ "$hash" == "WORKTREE" ]]; then
    echo "→ Counting: working tree of $PROJECT_ROOT (uncommitted changes included)" >&2
    dir="$PROJECT_ROOT"
  else
    echo "→ Exporting: $label ($hash)" >&2
    dir="$outfile.tree"
    mkdir -p "$dir"
    if ! git archive --format=tar "$hash" | tar -x -C "$dir"; then
      echo "ERROR: git archive failed for $label ($hash)" >&2
      return 1
    fi
  fi
  if ! "$LINECOUNTER" "$dir" > "$outfile" 2>/dev/null; then
    echo "ERROR: linecounter.sh failed on $label ($hash)" >&2
    return 1
  fi
  [[ -s "$outfile" ]] || { echo "ERROR: empty linecounter output for $label" >&2; return 1; }
}

run_for_ref "$REF1" "$HASH1" "$TMP1" || exit 1
run_for_ref "$REF2" "$HASH2" "$TMP2" || exit 1

# ---- parse linecounter output into (section, path, value) ----------
parse_linecounter() {
  awk -v OFS='\t' '
    BEGIN { sec = "" }
    /^=== .* ===$/ {
      s = $0; sub(/^=== /, "", s); sub(/ ===$/, "", s); sec = s; next
    }
    sec == "" || sec == "Line-count report" { next }
    /^(Script|Project):/ { next }
    sec == "Line-count summary" {
      idx = index($0, " : ")
      if (idx > 0) {
        k = substr($0, 1, idx-1); v = substr($0, idx+3)
        gsub(/^ +| +$/, "", k); gsub(/^ +| +$/, "", v)
        print sec, k, v
      }
      next
    }
    /^  / {
      line = substr($0, 3)
      idx = index(line, " ")
      if (idx > 0) {
        p = substr(line, 1, idx-1); v = substr(line, idx)
        gsub(/^ +| +$/, "", v)
        print sec, p, v
      }
      next
    }
  ' "$1"
}

KV1=$(mktemp -t kv1-XXXXXX); KV2=$(mktemp -t kv2-XXXXXX)
parse_linecounter "$TMP1" > "$KV1"
parse_linecounter "$TMP2" > "$KV2"

# ---- compare and render --------------------------------------------
[[ -t 1 ]] && COLOR=1 || COLOR=0

echo
echo "═══════════════════════════════════════════════════════════════════════"
echo " Line-count diff:  $REF1  →  $REF2"
echo "═══════════════════════════════════════════════════════════════════════"
echo

awk -F'\t' -v color="$COLOR" '
  function paint(c, s) {
    return color ? "\033[" c "m" s "\033[0m" : s
  }
  FNR==NR {
    k = $1 "\t" $2; v1[k] = $3
    if (!($1 in sec_ord)) { sec_ord[$1] = ++sec_count; sec_names[sec_count] = $1 }
    seen[k] = 1; all_keys[++nk] = k
    next
  }
  {
    k = $1 "\t" $2; v2[k] = $3
    if (!($1 in sec_ord)) { sec_ord[$1] = ++sec_count; sec_names[sec_count] = $1 }
    if (!(k in seen)) { seen[k] = 1; all_keys[++nk] = k }
  }
  END {
    for (i = 1; i <= nk; i++) {
      k = all_keys[i]; split(k, p, "\t")
      grouped[sec_ord[p[1]], ++cnt[sec_ord[p[1]]]] = k
    }
    total = 0
    for (s = 1; s <= sec_count; s++) {
      header_shown = 0
      for (i = 1; i <= cnt[s]; i++) {
        k = grouped[s, i]; split(k, p, "\t"); path = p[2]
        a = (k in v1) ? v1[k] : ""
        b = (k in v2) ? v2[k] : ""
        if (a == b) continue
        if (!header_shown) {
          if (total > 0) print ""
          print "  " paint("1;36", "▸ " sec_names[s])
          header_shown = 1
        }
        if (a == "") {
          printf "    %s  %-52s  %s\n", paint("32", "+ ADDED  "), path, b
        } else if (b == "") {
          printf "    %s  %-52s  %s\n", paint("31", "- REMOVED"), path, a
        } else {
          printf "    %s  %-52s  %s → %s\n", paint("33", "~ CHANGED"), path, a, b
        }
        total++
      }
    }
    if (total == 0) print "  (no differences)"
    else { print ""; print "  Total tracked: " total " change(s)" }
  }
' "$KV1" "$KV2"

# ---- production .java growth (the increment-integrity figure) -------
prod_lines() {
  awk -F'\t' '$1 == "Line-count summary" && $2 == "Production .java" { v = $3; sub(/ lines.*/, "", v); gsub(/[^0-9]/, "", v); print v }' "$1"
}
P1=$(prod_lines "$KV1"); P2=$(prod_lines "$KV2")
rm -f "$KV1" "$KV2"
if [[ -n "$P1" && -n "$P2" && "$P1" -gt 0 ]]; then
  echo
  LC_ALL=C awk -v a="$P1" -v b="$P2" 'BEGIN { printf "Production .java growth: %d -> %d lines (%+.1f%%)\n", a, b, (b - a) * 100.0 / a }'
fi

echo
echo "═══════════════════════════════════════════════════════════════════════"
echo " Git-level summary (comparable to GitHub UI)"
echo "═══════════════════════════════════════════════════════════════════════"
G1="$HASH1"; G2="$HASH2"
if [[ "$G1" == "WORKTREE" ]]; then G1="$G2"; G2=""; fi
if [[ "$G2" == "WORKTREE" ]]; then G2=""; fi
# shellcheck disable=SC2086
git diff --shortstat "$G1" $G2
# shellcheck disable=SC2086
echo "  (files changed: $(git diff --name-only "$G1" $G2 | wc -l); untracked files not included)"
echo
echo "Done."
