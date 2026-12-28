#!/usr/bin/env bash
set -euo pipefail
# Pillow 13.0.0 has no published fix. Neither project calls ImageMath.
# https://github.com/advisories/GHSA-rr9w-vmjp-9cg9
audit_args=()
if [[ $(date -u +%F) < 2027-01-10 ]] &&
   grep -q '^pillow==13\.0\.0 ' requirements-lock.txt &&
   [[ $(python -c 'from importlib.metadata import version; print(version("Pillow"))') == 13.0.0 ]]; then
  audit_args+=(--ignore-vuln CVE-2026-137940)
fi
if [[ $# == 1 ]]; then
  # Only pip-audit's documented finding status is eligible for remediation.
  pip-audit -r requirements-lock.txt "${audit_args[@]}" -f json -o "$1" || [[ $? == 1 ]]
  exit 0
fi
pip-audit -r requirements-lock.txt "${audit_args[@]}"
pip-audit "${audit_args[@]}"
