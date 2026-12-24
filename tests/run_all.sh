#!/usr/bin/env bash
# tests/run_all.sh - run Almond's Python unit tests in parallel with a concise OK/FAIL summary.
#   ./almond test [serve|cli|tools]
set -euo pipefail

R="$(cd "$(dirname "$0")/.." && pwd)"
PY="${ALMOND_PY:-$R/.venv/bin/python}"
[ -x "$PY" ] || PY=python3
JOBS="${ALMOND_TEST_JOBS:-16}"
SUB="${1:-all}"

cd "$R"
case "$SUB" in
    all)   FILES=(tests/serve/test_*.py tests/cli/test_*.py tests/tools/test_*.py) ;;
    serve) FILES=(tests/serve/test_*.py) ;;
    cli)   FILES=(tests/cli/test_*.py) ;;
    tools) FILES=(tests/tools/test_*.py) ;;
    *) echo "usage: $0 [all|serve|cli|tools]" >&2; exit 2 ;;
esac

TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

printf '%s\n' "${FILES[@]}" | xargs -P "$JOBS" -I{} sh -c '
    m=$(echo "{}" | sed "s|/|.|g; s|\.py$||")
    if "'"$PY"'" -m unittest "$m" >/dev/null 2>&1; then
        echo "OK   $m"
    else
        echo "FAIL $m"
    fi
' | sort | tee "$TMP"

TOTAL="$(wc -l < "$TMP" | tr -d ' ')"
FAILED="$(grep -c '^FAIL ' "$TMP" || true)"
PASSED=$((TOTAL - FAILED))
echo ""
echo "Summary: $PASSED/$TOTAL passed"
[ "$FAILED" -eq 0 ]
