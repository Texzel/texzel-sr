#!/usr/bin/env bash
# Scrub check: fails when a tracked file holds a secret, a home path, the box address, the private host,
# the old product name or personal data (an email address).
#
# Usage: tools/scrub_check.sh [--neutral] [repo-dir]
#   --neutral  also fail on the names of personal workloads (comfy, telegram, strata, coder).
#              Use it for neutral repos that may go public with no exceptions file.
#
# Exit 0 when clean, 1 when a hit is found, 2 on a usage error.
# This script and its test hold the patterns, so they are not scanned.
set -u

neutral=0
dir="."
for arg in "$@"; do
  case "$arg" in
    --neutral) neutral=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) dir="$arg" ;;
  esac
done

cd "$dir" || { echo "no such folder: $dir" >&2; exit 2; }
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "not a git repo: $dir" >&2; exit 2; }

skip=(':(exclude)tools/scrub_check.sh' ':(exclude)tests/test_scrub_check.py')
fail=0

report() {  # report <label> <hits>
  echo "SCRUB FAIL ($1):"
  echo "$2" | sed 's/^/  /'
  fail=1
}

# check <label> <extended regex> [extra git grep flags]
check() {
  local label="$1" re="$2" out
  shift 2
  out="$(git grep -nIE "$@" -e "$re" -- . "${skip[@]}" 2>/dev/null)"
  [ -n "$out" ] && report "$label" "$out"
}

check "box address or LAN range" '192\.168\.'
check "home path or user name" '/home/|razr93|crxssrazr93|~/projects/texzel|~/Desktop/Tools' -i
check "private host" 'git\.rzrxr\.co' -i
check "secret" '(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|BEGIN [A-Z ]*PRIVATE KEY)'
if [ "$neutral" = 1 ]; then
  check "personal workload name" 'comfy(ui)?|telegram|strata|coder' -i -w
fi

# Email addresses are personal data, except the documentation ones.
mail="$(git grep -nIEi -e '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' -- . "${skip[@]}" 2>/dev/null \
        | grep -viE '@example\.(com|org|net)|noreply' || true)"
[ -n "$mail" ] && report "email address, personal data" "$mail"

# The old product name, written here only as bytes. Contents and file names.
old="$(printf '\x6d\x65\x6d\x72\x69\x69')"
hit="$(git grep -nIil -e "$old" -- . "${skip[@]}" 2>/dev/null)"
name_hit="$(git ls-files | grep -i -e "$old" || true)"
[ -n "$hit$name_hit" ] && report "old product name, file list" "$(printf '%s\n%s' "$hit" "$name_hit" | sed '/^$/d')"

# gitleaks, when installed, scans a copy of the tracked files only.
if command -v gitleaks >/dev/null 2>&1; then
  tmp="$(mktemp -d)"
  git ls-files -z -- . "${skip[@]}" | tar --null -T - -cf - 2>/dev/null | tar -x -C "$tmp"
  if ! gitleaks detect --no-git --no-banner --redact -s "$tmp" >/dev/null 2>&1; then
    report "gitleaks" "gitleaks found a secret. Run: gitleaks detect --no-git --redact on the tracked files"
  fi
  rm -rf "$tmp"
fi

if [ "$fail" = 0 ]; then
  echo "scrub check: clean"
fi
exit "$fail"
