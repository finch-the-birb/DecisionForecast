#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/pod_wait.sh <session> [options]

Wait in background for a remote tmux GPU job on Runpod without burning LLM tokens.

Options:
  --log <remote_log>       Remote log path (default: <project-dir>/artifacts/runs/<session>/logs/train.log)
  --poll <sec>             Poll interval in seconds (default: 180)
  --stall-checks <N>       Consecutive zero-compute + zero-progress checks before aborting (default: 3)
  --max-wait <sec>         Hard wall-clock timeout in seconds (default: 28800 = 480 min)
  --cpu-job                Treat as CPU-bound job (do not require GPU util > 0%)
  --alias <ssh_alias>      SSH alias (default: runpod-active)
  --project-dir <path>     Remote repo path (default: /workspace/project)
  -h, --help               Show this help message
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

SESSION="$1"
shift

if [[ ! "${SESSION}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ERROR: Invalid tmux session name '${SESSION}'." >&2
  exit 1
fi

ALIAS="runpod-active"
PROJECT_DIR="/workspace/project"
REMOTE_LOG=""
POLL_SEC=180
STALL_CHECKS=3
MAX_WAIT=28800
CPU_JOB=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --log) REMOTE_LOG="${2:?Missing value for --log}"; shift 2 ;;
    --poll) POLL_SEC="${2:?Missing value for --poll}"; shift 2 ;;
    --stall-checks) STALL_CHECKS="${2:?Missing value for --stall-checks}"; shift 2 ;;
    --max-wait) MAX_WAIT="${2:?Missing value for --max-wait}"; shift 2 ;;
    --cpu-job) CPU_JOB=1; shift ;;
    --alias) ALIAS="${2:?Missing value for --alias}"; shift 2 ;;
    --project-dir) PROJECT_DIR="${2:?Missing value for --project-dir}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown option '$1'" >&2; usage >&2; exit 1 ;;
  esac
done

for num_var in "${POLL_SEC}" "${STALL_CHECKS}" "${MAX_WAIT}"; do
  if [[ ! "${num_var}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: Numeric options must be positive integers (got '${num_var}')." >&2
    exit 1
  fi
done

if [[ -z "${REMOTE_LOG}" ]]; then
  REMOTE_LOG="${PROJECT_DIR}/artifacts/runs/${SESSION}/logs/train.log"
fi
EXIT_FILE="${PROJECT_DIR}/artifacts/runs/${SESSION}/logs/.exit_code"

START_TS="$(date +%s)"
SSH_FAILS=0
STALL_COUNT=0
PREV_LOG_BYTES="-1"
PREV_SUMMARIES="-1"

probe_remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=15 "${ALIAS}" bash -s -- \
    "${SESSION}" "${PROJECT_DIR}" "${REMOTE_LOG}" "${EXIT_FILE}" <<'REMOTE_EOF'
SESSION="$1"
PROJECT_DIR="$2"
REMOTE_LOG="$3"
EXIT_FILE="$4"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  TMUX_STATE="RUNNING"
else
  TMUX_STATE="DONE"
fi

if [[ -f "$EXIT_FILE" ]]; then
  RC="$(tr -d '[:space:]' < "$EXIT_FILE")"
else
  RC=""
fi

GPU_UTIL="na"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_UTIL="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo "na")"
fi

if [[ -f "$REMOTE_LOG" ]]; then
  LOG_BYTES="$(wc -c < "$REMOTE_LOG" 2>/dev/null | tr -d '[:space:]' || echo "0")"
else
  LOG_BYTES="0"
fi

if [[ -d "${PROJECT_DIR}/artifacts/runs" ]]; then
  SUMMARIES="$(find "${PROJECT_DIR}/artifacts/runs" -maxdepth 2 -name 'summary.json' 2>/dev/null | wc -l | tr -d '[:space:]')"
else
  SUMMARIES="0"
fi

CPU_PCT="$(ps -eo pcpu= 2>/dev/null | awk '{s+=$1} END {printf "%d", s+0}' || echo "0")"

printf '%s|%s|%s|%s|%s|%s\n' "$TMUX_STATE" "$RC" "$GPU_UTIL" "$LOG_BYTES" "$SUMMARIES" "$CPU_PCT"
REMOTE_EOF
}

print_remote_tail() {
  local n_lines="$1"
  ssh -o BatchMode=yes -o ConnectTimeout=15 "${ALIAS}" \
    "test -f $(printf '%q' "${REMOTE_LOG}") && tail -n ${n_lines} $(printf '%q' "${REMOTE_LOG}") || echo '(no log file)'" \
    2>/dev/null || true
}

while true; do
  NOW_TS="$(date +%s)"
  ELAPSED="$((NOW_TS - START_TS))"

  if SNAPSHOT="$(probe_remote 2>/dev/null)"; then
    SSH_FAILS=0
  else
    SSH_FAILS="$((SSH_FAILS + 1))"
    if (( SSH_FAILS >= 3 )); then
      echo "ERROR: Lost SSH connectivity to '${ALIAS}' after ${SSH_FAILS} attempts." >&2
      exit 2
    fi
    sleep "${POLL_SEC}"
    continue
  fi

  IFS='|' read -r TMUX_STATE RC GPU_UTIL LOG_BYTES SUMMARIES CPU_PCT <<< "${SNAPSHOT}"

  if [[ -n "${RC}" || "${TMUX_STATE}" == "DONE" ]]; then
    FINAL_RC="${RC:-0}"
    echo "DONE: session='${SESSION}' exit_code=${FINAL_RC} elapsed=${ELAPSED}s summaries=${SUMMARIES}"
    print_remote_tail 10
    exit "${FINAL_RC}"
  fi

  if (( ELAPSED >= MAX_WAIT )); then
    echo "TIMEOUT: session='${SESSION}' exceeded max-wait=${MAX_WAIT}s." >&2
    print_remote_tail 20
    exit 124
  fi

  CPU_IDLE=0
  if [[ "${CPU_PCT:-0}" =~ ^[0-9]+$ ]] && (( CPU_PCT < 5 )); then
    CPU_IDLE=1
  fi

  COMPUTE_IDLE=0
  if (( CPU_JOB == 1 )); then
    COMPUTE_IDLE="${CPU_IDLE}"
  elif [[ "${GPU_UTIL}" == "0" ]] && (( CPU_IDLE == 1 )); then
    COMPUTE_IDLE=1
  fi

  if (( COMPUTE_IDLE == 1 )) && [[ "${LOG_BYTES}" == "${PREV_LOG_BYTES}" && "${SUMMARIES}" == "${PREV_SUMMARIES}" ]]; then
    STALL_COUNT="$((STALL_COUNT + 1))"
  else
    STALL_COUNT=0
  fi

  PREV_LOG_BYTES="${LOG_BYTES}"
  PREV_SUMMARIES="${SUMMARIES}"

  if (( STALL_COUNT >= STALL_CHECKS )); then
    echo "STALLED: session='${SESSION}' had GPU=${GPU_UTIL}%, CPU=${CPU_PCT}%, and zero log/summary progress for ${STALL_COUNT} checks." >&2
    print_remote_tail 20
    exit 3
  fi

  REMAINING="$((MAX_WAIT - ELAPSED))"
  SLEEP_FOR="${POLL_SEC}"
  if (( REMAINING < SLEEP_FOR )); then
    SLEEP_FOR="${REMAINING}"
  fi
  sleep "${SLEEP_FOR}"
done
