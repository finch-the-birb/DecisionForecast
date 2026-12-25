#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: bash scripts/pod_run.sh <session> <timeout_sec> <cmd...>"
  exit 0
fi

if [[ $# -lt 3 ]]; then
  echo "ERROR: Usage: bash scripts/pod_run.sh <session> <timeout_sec> <cmd...>" >&2
  exit 1
fi

SESSION="$1"
TIMEOUT_SEC="$2"
shift 2

if [[ ! "${SESSION}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ERROR: Invalid tmux session name '${SESSION}'." >&2
  exit 1
fi

if [[ ! "${TIMEOUT_SEC}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: timeout_sec must be a positive integer, got '${TIMEOUT_SEC}'." >&2
  exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-/workspace/project}"
BACKUP_DIR="${BACKUP_DIR:-}"
LOG_DIR="${PROJECT_DIR}/artifacts/runs/${SESSION}/logs"
LOG_FILE="${LOG_DIR}/train.log"
EXIT_FILE="${LOG_DIR}/.exit_code"
RUNNER_FILE="${LOG_DIR}/.run.sh"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"
rm -f "${EXIT_FILE}"

{
  printf '#!/usr/bin/env bash\n'
  printf 'set -u\n'
  printf 'export PYTHONUNBUFFERED=1\n'
  printf 'cd %q || exit 1\n' "${PROJECT_DIR}"
  printf 'timeout --signal=TERM --kill-after=30 %q ' "${TIMEOUT_SEC}"
  printf '%q ' "$@"
  printf '> %q 2>&1\n' "${LOG_FILE}"
  printf 'rc=$?\n'
  if [[ -n "${BACKUP_DIR}" ]]; then
    printf 'if [[ -d %q ]]; then\n' "${BACKUP_DIR}"
    printf '  mkdir -p %q\n' "${BACKUP_DIR}/${SESSION}"
    printf '  for f in summary.json oos_report.json stage2_report.json; do\n'
    printf '    [[ -f %q/"$f" ]] && cp -f %q/"$f" %q/"$f"\n' "${PROJECT_DIR}/artifacts/runs/${SESSION}" "${PROJECT_DIR}/artifacts/runs/${SESSION}" "${BACKUP_DIR}/${SESSION}"
    printf '  done\n'
    printf 'fi\n'
  fi
  printf 'printf "%%s\\n" "$rc" > %q\n' "${EXIT_FILE}"
  printf 'exit "$rc"\n'
} > "${RUNNER_FILE}"
chmod +x "${RUNNER_FILE}"

tmux new-session -d -s "${SESSION}" "bash $(printf '%q' "${RUNNER_FILE}")"

echo "OK: Launched tmux '${SESSION}' (timeout=${TIMEOUT_SEC}s, log=${LOG_FILE})"
