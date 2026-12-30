#!/usr/bin/env bash
#
# linecounter.sh – line and size statistics for a multi-module Maven project
#
set -uo pipefail

# Usage: linecounter.sh [project-dir]
# project-dir defaults to $JUNO_ROOT, else ../juno beside juno-test-kit.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${1:-${JUNO_ROOT:-$SCRIPT_DIR/../../../juno}}" 2>/dev/null && pwd)" \
  || { echo "ERROR: project directory not found: ${1:-${JUNO_ROOT:-$SCRIPT_DIR/../../../juno}}" >&2; exit 1; }

if [[ ! -f "$PROJECT_ROOT/pom.xml" ]]; then
  echo "ERROR: could not find pom.xml at $PROJECT_ROOT (pass the juno checkout or set JUNO_ROOT)" >&2
  exit 1
fi

cd "$PROJECT_ROOT"

echo "=== Line-count report ==="
echo "Script:  ${BASH_SOURCE[0]}"
echo "Project: $PROJECT_ROOT"
echo

# ---- build/output exclusions ---------------------------------------
EXCL=(
  -not -path '*/.git/*'
  -not -path '*/target/*'
  -not -path '*/build/*'
  -not -path '*/_build/*'
  -not -path '*/out/*'
  -not -path '*/dist/*'
  -not -path '*/.gradle/*'
  -not -path '*/node_modules/*'
  -not -path '*/.idea/*'
  -not -path '*/.vscode/*'
)

# ---- helpers -------------------------------------------------------

fmt() { printf "%'d\n" "${1:-0}" 2>/dev/null || echo "${1:-0}"; }

is_text_mime() {
  case "$1" in
    text/*) return 0 ;;
    application/json|application/xml|application/xhtml+xml \
    |application/yaml|application/x-yaml|application/toml \
    |application/javascript|application/x-sh) return 0 ;;
    *) return 1 ;;
  esac
}

# Walk every module's <subdir> and emit .java paths, sorted.
list_java_in_modules() {
  local subdir="$1"
  while IFS= read -r m; do
    [[ -d "$m/$subdir" ]] || continue
    find "$m/$subdir" -type f -name '*.java' "${EXCL[@]}" 2>/dev/null
  done < <(find . -type f -name pom.xml "${EXCL[@]}" -exec dirname {} \; | sort -u) | sort
}

# ---- 1: Production .java files ------------------------------------

echo "=== Production .java files (src/main) ==="
prod_java_lines=0; prod_java_count=0
while IFS= read -r f; do
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  printf "  %-58s %s lines\n" "$f" "$(fmt "$lines")"
  prod_java_lines=$(( prod_java_lines + lines ))
  prod_java_count=$(( prod_java_count + 1 ))
done < <(list_java_in_modules src/main)
(( prod_java_count == 0 )) && echo "  (none)"

# ---- 2: Test .java files ------------------------------------------

echo
echo "=== Test .java files (src/test) ==="
test_java_lines=0; test_java_count=0
while IFS= read -r f; do
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  printf "  %-58s %s lines\n" "$f" "$(fmt "$lines")"
  test_java_lines=$(( test_java_lines + lines ))
  test_java_count=$(( test_java_count + 1 ))
done < <(list_java_in_modules src/test)
(( test_java_count == 0 )) && echo "  (none)"

# ---- 3: Markdown files --------------------------------------------

echo
echo "=== Markdown files (.md) ==="
md_lines=0; md_listed_count=0
while IFS= read -r f; do
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  printf "  %-58s %s lines\n" "$f" "$(fmt "$lines")"
  md_lines=$(( md_lines + lines ))
  md_listed_count=$(( md_listed_count + 1 ))
done < <(find . -type f -name '*.md' "${EXCL[@]}" | sort)
(( md_listed_count == 0 )) && echo "  (none)"

# ---- 4: pom.xml files ---------------------------------------------

echo
echo "=== Maven project configuration (pom.xml) ==="
pom_lines=0; pom_count=0
while IFS= read -r f; do
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  printf "  %-58s %s lines\n" "$f" "$(fmt "$lines")"
  pom_lines=$(( pom_lines + lines ))
  pom_count=$(( pom_count + 1 ))
done < <(find . -type f -name 'pom.xml' "${EXCL[@]}" | sort)
(( pom_count == 0 )) && echo "  (none)"

# ---- 5: Shell scripts ---------------------------------------------

echo
echo "=== Shell scripts (.sh, .awk, .bat) ==="
shell_lines=0; shell_count=0
while IFS= read -r f; do
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  printf "  %-58s %s lines\n" "$f" "$(fmt "$lines")"
  shell_lines=$(( shell_lines + lines ))
  shell_count=$(( shell_count + 1 ))
done < <(find . -type f \( -name '*.sh' -o -name '*.awk' -o -name '*.bat' \) "${EXCL[@]}" | sort)
(( shell_count == 0 )) && echo "  (none)"

# ---- 6: other textual content -------------------------------------

echo
echo "=== Other textual content (excl. .java, .md, pom.xml, .sh/.awk/.bat) ==="
other_text_lines=0; other_text_count=0
while IFS= read -r f; do
  case "$f" in
    *.java|*.md|*.sh|*.awk|*.bat) continue ;;
  esac
  [[ "$(basename -- "$f")" == "pom.xml" ]] && continue
  mime=$(file -b --mime-type -- "$f" 2>/dev/null || echo '?')
  is_text_mime "$mime" || continue
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  printf "  %-58s %s lines\n" "$f" "$(fmt "$lines")"
  other_text_lines=$(( other_text_lines + lines ))
  other_text_count=$(( other_text_count + 1 ))
done < <(find . -type f "${EXCL[@]}")
(( other_text_count == 0 )) && echo "  (none)"

# ---- 7: non-textual content ---------------------------------------

echo
echo "=== Non-textual (binary) files ==="
nontext_count=0
while IFS= read -r f; do
  case "$f" in
    *.java|*.md|*.sh|*.awk|*.bat) continue ;;
  esac
  [[ "$(basename -- "$f")" == "pom.xml" ]] && continue
  mime=$(file -b --mime-type -- "$f" 2>/dev/null || echo 'application/octet-stream')
  is_text_mime "$mime" && continue
  size=$(du -h -- "$f" 2>/dev/null | cut -f1)
  printf "  %-58s %s\n" "$f" "$size"
  nontext_count=$(( nontext_count + 1 ))
done < <(find . -type f "${EXCL[@]}")
(( nontext_count == 0 )) && echo "  (none)"

# ---- juno-documentation sub-count (informational row) -------------
doc_md_lines=0; doc_md_count=0
while IFS= read -r f; do
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  doc_md_lines=$(( doc_md_lines + lines ))
  doc_md_count=$(( doc_md_count + 1 ))
done < <(find juno-documentation -type f -name '*.md' "${EXCL[@]}" 2>/dev/null)

# ---- summary ------------------------------------------------------

all_text_lines=$(( prod_java_lines + test_java_lines + md_lines \
                 + pom_lines + shell_lines + other_text_lines ))
all_text_count=$(( prod_java_count + test_java_count + md_listed_count \
                 + pom_count + shell_count + other_text_count ))

echo
echo "=== Line-count summary ==="
printf "All textual lines      : %s lines (%s files)\n" "$(fmt "$all_text_lines")"    "$(fmt "$all_text_count")"
printf "Production .java       : %s lines (%s files)\n" "$(fmt "$prod_java_lines")"   "$(fmt "$prod_java_count")"
printf "Test .java             : %s lines (%s files)\n" "$(fmt "$test_java_lines")"   "$(fmt "$test_java_count")"
printf "All .md files          : %s lines (%s files)\n" "$(fmt "$md_lines")"          "$(fmt "$md_listed_count")"
printf "juno-documentation .md : %s lines (%s files)\n" "$(fmt "$doc_md_lines")"      "$(fmt "$doc_md_count")"
printf "pom.xml files          : %s lines (%s files)\n" "$(fmt "$pom_lines")"         "$(fmt "$pom_count")"
printf "Shell scripts          : %s lines (%s files)\n" "$(fmt "$shell_lines")"       "$(fmt "$shell_count")"
printf "Other textual content  : %s lines (%s files)\n" "$(fmt "$other_text_lines")"  "$(fmt "$other_text_count")"
printf "Non-textual files      : %s files\n"            "$(fmt "$nontext_count")"
