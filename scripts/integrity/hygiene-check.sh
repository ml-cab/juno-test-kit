#!/usr/bin/env bash
# hygiene-check.sh -- no Python and no personal information in the workspace repositories
#
# Scans the tracked and the untracked-but-not-ignored files (what a commit would add) of the public juno,
# juno-test-kit and juno-cookbook, and of the private cab-web (no Python anywhere; its static/ pages are
# published) for:
#   python    a .py file, or a python / python3 command in any file
#   personal  a home path (/home/<name>/, /Users/<name>/, C:\Users\<name>), a session scratch path
#             (/tmp/claude-<n>), or this machine's own user name or host name
# A host is described by its hardware and OS only. Allowed: OS packages named python3-* that a deploy script
# installs, a ```python client example in the book, the AWS image's default user (/home/ubuntu), and the
# placeholder names of the kit's scrubbing tests (files under src/test/). This script is not scanned.
#
# Usage: hygiene-check.sh [repo ...]   (default: juno, juno-test-kit, juno-cookbook, cab-web beside this kit)
# Exit status: 0 clean, 1 findings (each printed as repo:file:line:text).
set -uo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS="$(dirname "${KIT}")"
REPOS=("$@")
[[ ${#REPOS[@]} -gt 0 ]] || REPOS=(juno juno-test-kit juno-cookbook cab-web)
SELF=':!:scripts/integrity/hygiene-check.sh'

me="$(id -un 2>/dev/null || echo "${USER:-}")"
host="$(hostname -s 2>/dev/null || hostname 2>/dev/null || true)"
found=0

# prints matches as repo:file:line:text; sets found when there is any
scan() { # repo label grep-args...
  local repo="$1" label="$2"; shift 2
  local out
  out="$(git -C "${WS}/${repo}" grep --untracked -I -n "$@" 2>/dev/null)"
  [[ -n "${out}" ]] || return 0
  found=1
  while IFS= read -r l; do printf '%s:%s [%s]\n' "${repo}" "${l:0:200}" "${label}"; done <<<"${out}"
}

for repo in "${REPOS[@]}"; do
  [[ -d "${WS}/${repo}/.git" ]] || { echo "skip ${repo}: no checkout at ${WS}/${repo}" >&2; continue; }
  py="$(git -C "${WS}/${repo}" ls-files --cached --others --exclude-standard -- '*.py')"
  if [[ -n "${py}" ]]; then
    while IFS= read -r f; do   # a file deleted but not yet staged is still listed; only present files count
      [[ -f "${WS}/${repo}/${f}" ]] || continue
      printf '%s:%s [python file]\n' "${repo}" "${f}"
      found=1
    done <<<"${py}"
  fi
  scan "${repo}" "python command" -E '(^|[^A-Za-z0-9_./-])python3?([[:space:]]|$)' -- . "${SELF}" \
    ':!*.md' ':!*.html'
  scan "${repo}" "personal path" -E '/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[Cc]:\\Users\\[A-Za-z0-9._-]+|/tmp/claude-[0-9]+' \
    -- . "${SELF}" ':!*/src/test/*' ':!src/test/*' ':!scripts/aws/*'
  for name in "${me}" "${host}"; do
    [[ -n "${name}" && ${#name} -ge 3 ]] || continue
    scan "${repo}" "this machine's name" -w -F "${name}" -- . "${SELF}" ':!*/src/test/*' ':!src/test/*'
  done
done
if (( found )); then
  echo "hygiene: findings above (no Python, no personal information; see CLAUDE.md conventions)" >&2
  exit 1
fi
echo "hygiene: clean (${REPOS[*]})"
