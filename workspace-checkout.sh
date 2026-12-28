#!/usr/bin/env bash
# workspace-checkout.sh -- bring every repository of the Juno dev workspace to one branch
# (workspace-checkout.bat on Windows; the two behave the same).
#
# Usage:
#   ./workspace-checkout.sh [BRANCH]
#
# The workspace repositories move forward on the same branch names. For each repository below,
# the script clones it if it is missing, fetches, checks out BRANCH and fast-forwards it to the
# remote. Without BRANCH, each repository is brought to its own default branch (the remote's HEAD).
#
# When BRANCH does not exist on a repository's remote, a local BRANCH is created from that
# repository's default branch, so all repositories stay on one name; it is not pushed.
# A repository that cannot be brought to BRANCH (uncommitted changes in the way, a local branch
# that has diverged from the remote) is reported and left as it is; the others still proceed,
# and the script exits 1.
#
# Workspace root: JUNO_WORKSPACE if set; otherwise the parent of this script's directory when the
# script lives inside the juno-test-kit checkout; otherwise the current directory.
#
# Once juno-planning is in place, the workspace root is wired for Claude Code, which is started in
# the workspace root and reads its guidance from juno-planning through three relative symlinks:
#   CLAUDE.md      -> juno-planning/CLAUDE.md   (the one guidance file for all repositories)
#   .claude/rules  -> ../juno-planning/areas    (area briefs, loaded by their paths: frontmatter)
#   .claude/skills -> ../juno-planning/skills   (skills)
# A missing link is created and a link pointing elsewhere is repointed. A real file or directory at
# one of those paths is reported and left as it is, and the script exits 1.

set -u

REPOS=(juno juno-test-kit juno-planning juno-cookbook cab-web)
ORG_URL="${JUNO_GIT_BASE:-git@github.com:ml-cab}"
BRANCH="${1:-}"

if [[ $# -gt 1 ]]; then
	echo "usage: $0 [BRANCH]" >&2
	exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${JUNO_WORKSPACE:-}" ]]; then
	ROOT="$JUNO_WORKSPACE"
elif [[ "$(basename "$script_dir")" == "juno-test-kit" && -d "$script_dir/.git" ]]; then
	ROOT="$(dirname "$script_dir")"
else
	ROOT="$(pwd)"
fi
mkdir -p "$ROOT" || exit 2

failed=()

log() { printf '[%s] %s\n' "$1" "$2"; }

# Prints the remote's default branch name, or nothing when it cannot be determined.
default_branch() {
	local dir="$1" ref
	ref="$(git -C "$dir" ls-remote --symref origin HEAD 2>/dev/null | awk '/^ref:/ {print $2; exit}')"
	if [[ -n "$ref" ]]; then
		echo "${ref#refs/heads/}"
		return
	fi
	ref="$(git -C "$dir" symbolic-ref --quiet refs/remotes/origin/HEAD 2>/dev/null)"
	echo "${ref#refs/remotes/origin/}"
}

sync_repo() {
	local name="$1" dir="$ROOT/$1" target base

	if [[ ! -d "$dir/.git" ]]; then
		if [[ -e "$dir" ]]; then
			log "$name" "ERROR: $dir exists and is not a git repository"
			return 1
		fi
		log "$name" "cloning $ORG_URL/$name.git"
		git clone --quiet "$ORG_URL/$name.git" "$dir" || { log "$name" "ERROR: clone failed"; return 1; }
	fi

	log "$name" "fetching"
	git -C "$dir" fetch --quiet --prune origin || { log "$name" "ERROR: fetch failed"; return 1; }

	base="$(default_branch "$dir")"
	if [[ -z "$base" ]]; then
		log "$name" "ERROR: cannot determine the remote's default branch"
		return 1
	fi
	target="${BRANCH:-$base}"

	if [[ "$(git -C "$dir" branch --show-current)" != "$target" ]]; then
		if git -C "$dir" show-ref --verify --quiet "refs/heads/$target"; then
			git -C "$dir" checkout --quiet "$target" \
				|| { log "$name" "ERROR: cannot check out $target (uncommitted changes in the way?)"; return 1; }
		elif git -C "$dir" show-ref --verify --quiet "refs/remotes/origin/$target"; then
			git -C "$dir" checkout --quiet --track "origin/$target" \
				|| { log "$name" "ERROR: cannot check out $target (uncommitted changes in the way?)"; return 1; }
		else
			git -C "$dir" checkout --quiet -b "$target" "origin/$base" \
				|| { log "$name" "ERROR: cannot create $target from origin/$base"; return 1; }
			log "$name" "created local branch $target from origin/$base (not on the remote; not pushed)"
			return 0
		fi
	fi

	if git -C "$dir" show-ref --verify --quiet "refs/remotes/origin/$target"; then
		if ! git -C "$dir" rev-parse --abbrev-ref --symbolic-full-name '@{u}' >/dev/null 2>&1; then
			git -C "$dir" branch --quiet --set-upstream-to="origin/$target" "$target"
		fi
		git -C "$dir" merge --quiet --ff-only "origin/$target" \
			|| { log "$name" "ERROR: $target has diverged from origin/$target (or local changes block the update); left as is"; return 1; }
	fi

	local dirty=""
	[[ -n "$(git -C "$dir" status --porcelain)" ]] && dirty=" (uncommitted changes present)"
	log "$name" "on $target at $(git -C "$dir" rev-parse --short HEAD)$dirty"
}

# link PATH TARGET: makes $ROOT/PATH a symlink to TARGET (relative to PATH's directory).
link() {
	local path="$ROOT/$1" target="$2"
	# Before the target check: a "../" target resolves only once the link's directory exists.
	mkdir -p "$(dirname "$path")" || { log "links" "ERROR: cannot create the directory of $1"; return 1; }
	if [[ ! -e "$(dirname "$path")/$target" ]]; then
		log "links" "ERROR: $1 -> $target: target does not exist"
		return 1
	fi
	if [[ -L "$path" ]]; then
		[[ "$(readlink "$path")" == "$target" ]] && { log "links" "$1 -> $target"; return 0; }
		rm -f "$path" || { log "links" "ERROR: cannot replace $1"; return 1; }
	elif [[ -e "$path" ]]; then
		log "links" "ERROR: $1 exists and is not a symlink; left as is"
		return 1
	fi
	ln -s "$target" "$path" \
		|| { log "links" "ERROR: cannot create $1 -> $target"; return 1; }
	log "links" "$1 -> $target (created)"
}

# Wires the workspace root's Claude Code guidance to juno-planning (see the header).
link_guidance() {
	local rc=0
	link "CLAUDE.md" "juno-planning/CLAUDE.md" || rc=1
	link ".claude/rules" "../juno-planning/areas" || rc=1
	link ".claude/skills" "../juno-planning/skills" || rc=1
	return $rc
}

for repo in "${REPOS[@]}"; do
	sync_repo "$repo" || failed+=("$repo")
done

if [[ -d "$ROOT/juno-planning/.git" ]]; then
	link_guidance || failed+=("links")
else
	log "links" "ERROR: juno-planning is not checked out; guidance links not made"
	failed+=("links")
fi

wanted="the default branch of each repository"
[[ -n "$BRANCH" ]] && wanted="$BRANCH"
if [[ ${#failed[@]} -gt 0 ]]; then
	echo "Not brought to $wanted: ${failed[*]}" >&2
	exit 1
fi
echo "Workspace ready at $ROOT on $wanted."
