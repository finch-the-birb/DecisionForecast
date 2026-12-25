#!/usr/bin/env bash
set -euo pipefail

# Bootstrap an ephemeral Google Colab runtime for DecisionForecast experiments.
# Run remotely via:
#   ssh colab-active "bash -s -- <branch>" < scripts/colab_bootstrap.sh
# or directly inside the Colab repo:
#   bash /content/project/scripts/colab_bootstrap.sh [branch]

BRANCH="${1:-}"
PROJECT_DIR="${PROJECT_DIR:-/content/project}"
DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/DecisionForecast/data}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-${PROJECT_DIR}/Data}"
BUNDLE_PATH="${BUNDLE_PATH:-/content/sync.bundle}"
SKIP_UV_SYNC="${SKIP_UV_SYNC:-0}"

for cmd in git tmux uv; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "WARN: '${cmd}' not found on PATH; attempting install..." >&2
    if [[ "${cmd}" == "tmux" ]] && command -v apt-get >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y -qq tmux >/dev/null
    elif [[ "${cmd}" == "uv" ]]; then
      curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
      export PATH="${HOME}/.local/bin:${PATH}"
    else
      echo "ERROR: Required tool '${cmd}' is missing." >&2
      exit 1
    fi
  fi
done

mkdir -p "${PROJECT_DIR}"

if [[ -f "${BUNDLE_PATH}" ]]; then
  if [[ -z "${BRANCH}" ]]; then
    echo "ERROR: BUNDLE_PATH=${BUNDLE_PATH} is present but no branch argument was passed." >&2
    exit 1
  fi
  if [[ ! -d "${PROJECT_DIR}/.git" ]]; then
    git clone "${BUNDLE_PATH}" "${PROJECT_DIR}" >/dev/null 2>&1
  fi
  cd "${PROJECT_DIR}"
  git fetch "${BUNDLE_PATH}" "${BRANCH}:refs/remotes/bundle/${BRANCH}"
  git checkout -B "${BRANCH}" "refs/remotes/bundle/${BRANCH}"
  rm -f "${BUNDLE_PATH}"
fi

if [[ -d "${DRIVE_DATA_DIR}" ]]; then
  mkdir -p "${LOCAL_DATA_DIR}"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --ignore-existing "${DRIVE_DATA_DIR}/" "${LOCAL_DATA_DIR}/"
  else
    cp -an "${DRIVE_DATA_DIR}/." "${LOCAL_DATA_DIR}/"
  fi
  # Extract any pre-packed .tar.zst archives once into LOCAL_DATA_DIR
  shopt -s nullglob
  for archive in "${LOCAL_DATA_DIR}"/*.tar.zst; do
    marker="${archive}.extracted"
    if [[ ! -f "${marker}" ]]; then
      tar --zstd -xf "${archive}" -C "${LOCAL_DATA_DIR}"
      touch "${marker}"
    fi
  done
  shopt -u nullglob
  echo "OK: Synced data caches from ${DRIVE_DATA_DIR} -> ${LOCAL_DATA_DIR}"
fi

if [[ "${SKIP_UV_SYNC}" != "1" && -f "${PROJECT_DIR}/pyproject.toml" ]]; then
  cd "${PROJECT_DIR}"
  if [[ -f "uv.lock" ]]; then
    uv sync --frozen --no-dev
  else
    uv sync --no-dev
  fi
fi

GPU_LINE="none"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || echo "none")"
fi
DISK_LINE="$(df -h /content | tail -n 1 | awk '{print $4 " free / " $2 " total"}')"
HEAD_SHA="no-git"
if [[ -d "${PROJECT_DIR}/.git" ]]; then
  HEAD_SHA="$(git -C "${PROJECT_DIR}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
fi

echo "OK: Colab runtime ready | dir=${PROJECT_DIR} | head=${HEAD_SHA} | gpu=${GPU_LINE} | disk=${DISK_LINE}"
