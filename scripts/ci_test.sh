#!/usr/bin/env bash
# Single-command CI-parity pytest runner (works locally, in git worktrees, and in GitHub Actions).
# Usage:
#   ./scripts/ci_test.sh                    # full CI baseline suite (with tests/baseline_deselects.txt)
#   ./scripts/ci_test.sh tests/unit/foo.py  # targeted pytest args using the shared repo .venv
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESELECT_FILE="${REPO_ROOT}/tests/baseline_deselects.txt"

resolve_python() {
  if [ -n "${PA_AGENT_PYTHON:-}" ] && [ -x "${PA_AGENT_PYTHON}" ]; then
    printf '%s\n' "${PA_AGENT_PYTHON}"
    return
  fi

  # Prefer the main repo's .venv even when invoked from a git worktree.
  local git_common_dir=""
  if command -v git >/dev/null 2>&1; then
    git_common_dir="$(git -C "${REPO_ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
  fi

  local candidates=()
  if [ -n "${git_common_dir}" ]; then
    local common_root
    common_root="$(cd "${REPO_ROOT}" && cd "${git_common_dir}/.." && pwd)"
    candidates+=(
      "${common_root}/.venv/bin/python"
      "${common_root}/.venv/Scripts/python.exe"
    )
  fi
  candidates+=(
    "${REPO_ROOT}/.venv/bin/python"
    "${REPO_ROOT}/.venv/Scripts/python.exe"
  )

  for cand in "${candidates[@]}"; do
    if [ -x "${cand}" ]; then
      printf '%s\n' "${cand}"
      return
    fi
  done

  if command -v python >/dev/null 2>&1; then
    command -v python
  else
    command -v python3
  fi
}

PYTHON_BIN="$(resolve_python)"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"

DESELECT_ARGS=()
if [ "$#" -eq 0 ] && [ -f "${DESELECT_FILE}" ]; then
  while IFS= read -r raw_line || [ -n "${raw_line}" ]; do
    line="${raw_line%$'\r'}"
    case "${line}" in
      ""|\#*) continue ;;
    esac
    DESELECT_ARGS+=("--deselect=${line}")
  done < "${DESELECT_FILE}"
fi

cd "${REPO_ROOT}"
if [ "${#DESELECT_ARGS[@]}" -gt 0 ]; then
  exec "${PYTHON_BIN}" -m pytest -p no:cacheprovider "${DESELECT_ARGS[@]}" "$@"
else
  exec "${PYTHON_BIN}" -m pytest -p no:cacheprovider "$@"
fi
