#!/usr/bin/env bash
set -euo pipefail

SESSION="${1:-}"
LOG_PATH="${2:-}"
PROJECT_DIR="${PROJECT_DIR:-/workspace/project}"

if [[ -n "${SESSION}" ]]; then
  if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "TMUX (${SESSION}): RUNNING"
  else
    echo "TMUX (${SESSION}): DONE"
  fi
else
  echo "TMUX: $(tmux list-sessions -F '#{session_name}' 2>/dev/null | tr '\n' ' ' || echo 'none')"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  [[ -n "${GPU_LINE}" ]] && echo "GPU: ${GPU_LINE}"
fi

if [[ -d "${PROJECT_DIR}/artifacts/runs" ]]; then
  SUMMARY_COUNT="$(find "${PROJECT_DIR}/artifacts/runs" -maxdepth 2 -name 'summary.json' 2>/dev/null | wc -l | tr -d ' ')"
  echo "SUMMARIES: ${SUMMARY_COUNT}"
  find "${PROJECT_DIR}/artifacts/runs" -maxdepth 2 -name 'summary.json' -printf '%T@ %P\n' 2>/dev/null \
    | sort -rn | head -n 3 | awk '{print "  recent: " $2}' || true
fi

if [[ -n "${LOG_PATH}" && -f "${LOG_PATH}" ]]; then
  echo "--- tail -n 10 (${LOG_PATH}) ---"
  tail -n 10 "${LOG_PATH}"
fi
