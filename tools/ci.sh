#!/usr/bin/env bash
# The CI steps, so they can run by hand before a tag while no runner exists.
#   1. the tests
#   2. the scrub check (set SCRUB_FLAGS=--neutral for neutral repos)
#   3. the vendor check
#   4. a build of the package, installed in a clean venv and imported
#
# Usage: tools/ci.sh            (from any folder; it moves to the repo root)
# Env:   IMPORT_NAME  Python import name (default: the project name with "-" written as "_")
#        SCRUB_FLAGS  flags for tools/scrub_check.sh
#        PYTHON       Python for the clean venv (default: python3)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

step() { printf '\n== %s\n' "$*"; }

step "tests"
uv run --quiet pytest -q

step "scrub check"
# shellcheck disable=SC2086
bash tools/scrub_check.sh ${SCRUB_FLAGS:-}

step "vendor check"
python3 tools/vendor_check.py

step "build and clean install"
name="$(sed -n 's/^name *= *"\([^"]*\)".*/\1/p' pyproject.toml | head -1)"
import_name="${IMPORT_NAME:-${name//-/_}}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
uv build --quiet --wheel --out-dir "$out/dist"
"${PYTHON:-python3}" -m venv "$out/venv"
if [ -n "${CI_PREINSTALL:-}" ]; then "$out/venv/bin/pip" install --quiet $CI_PREINSTALL; fi   # dependencies that are not on PyPI yet
"$out/venv/bin/pip" install --quiet "$out"/dist/*.whl
"$out/venv/bin/python" -I -c "import ${import_name}; print('imported', '${import_name}', 'from', ${import_name}.__file__)"

step "all steps passed"
