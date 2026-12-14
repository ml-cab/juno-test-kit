#!/usr/bin/env bash
# perf-paths.sh: where the gate, benchmark and AWS scripts find things (sourced, never run)
#
# Sets:
#   PERF_LIB      this directory (juno-test-kit/scripts/lib): perf-lib.sh and the JFR settings juno-perf.jfc,
#                 juno-perf-spans.jfc
#   PERF_SCRIPTS  the calling script's own directory (scripts/gate, scripts/bench or scripts/aws), unless the caller
#                 set it first
#   KIT_ROOT      the juno-test-kit checkout: perf-compare/, fixtures/, and target/ for run outputs
#   PERF_COMPARE  the published runs: $KIT_ROOT/perf-compare
#   JUNO_ROOT     the Juno checkout the scripts build and run: $JUNO_ROOT, else ../juno beside the kit
#   ROOT          same as JUNO_ROOT (the launcher, scripts/, module target/ folders, JFR target/metrics/)
#   MODELS_DIR    model files: $JUNO_MODELS_DIR, else $JUNO_ROOT/models when present, else ../models beside
#                 the kit (the dev workspace layout)
#   PLANNING_ROOT the private planning checkout, when present: $JUNO_PLANNING_ROOT, else ../juno-planning

PERF_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PERF_SCRIPTS="${PERF_SCRIPTS:-$(cd "$(dirname "$0")" && pwd)}"
KIT_ROOT="$(cd "${PERF_LIB}/../.." && pwd)"
if [[ -n "${JUNO_ROOT:-}" ]]; then
  JUNO_ROOT="$(cd "${JUNO_ROOT}" && pwd)" || { echo "JUNO_ROOT=${JUNO_ROOT} does not exist" >&2; exit 2; }
elif [[ -d "${KIT_ROOT}/../juno" ]]; then
  JUNO_ROOT="$(cd "${KIT_ROOT}/../juno" && pwd)"
else
  echo "no Juno checkout: clone it beside juno-test-kit (../juno) or set JUNO_ROOT" >&2
  exit 2
fi
ROOT="${JUNO_ROOT}"
if [[ -n "${JUNO_MODELS_DIR:-}" ]]; then
  MODELS_DIR="${JUNO_MODELS_DIR}"
elif [[ -d "${JUNO_ROOT}/models" ]]; then
  MODELS_DIR="${JUNO_ROOT}/models"
else
  MODELS_DIR="$(cd "${KIT_ROOT}/.." && pwd)/models"
fi
PLANNING_ROOT="${JUNO_PLANNING_ROOT:-$(cd "${KIT_ROOT}/.." && pwd)/juno-planning}"
PERF_COMPARE="${KIT_ROOT}/perf-compare"
export JUNO_ROOT MODELS_DIR
