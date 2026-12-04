#!/usr/bin/env bash
set -euo pipefail

SECRETS_SSH_DIR="${SECRETS_SSH_DIR:-/workspace/.secrets/ssh}"
TARGET_SSH_DIR="${TARGET_SSH_DIR:-/root/.ssh}"
DEPLOY_KEY_NAME="${DEPLOY_KEY_NAME:-id_ed25519_deploy}"

SOURCE_KEY="${SECRETS_SSH_DIR}/${DEPLOY_KEY_NAME}"
SOURCE_PUB="${SOURCE_KEY}.pub"
SOURCE_CONFIG="${SECRETS_SSH_DIR}/config"
KNOWN_HOSTS="${TARGET_SSH_DIR}/known_hosts"

if [[ ! -f "${SOURCE_KEY}" ]]; then
  echo "ERROR: Missing deploy key at ${SOURCE_KEY}" >&2
  exit 1
fi

mkdir -p "${TARGET_SSH_DIR}"
chmod 700 "${TARGET_SSH_DIR}"

cp "${SOURCE_KEY}" "${TARGET_SSH_DIR}/${DEPLOY_KEY_NAME}"
chmod 600 "${TARGET_SSH_DIR}/${DEPLOY_KEY_NAME}"

if [[ -f "${SOURCE_PUB}" ]]; then
  cp "${SOURCE_PUB}" "${TARGET_SSH_DIR}/${DEPLOY_KEY_NAME}.pub"
  chmod 644 "${TARGET_SSH_DIR}/${DEPLOY_KEY_NAME}.pub"
fi

if [[ -f "${SOURCE_CONFIG}" ]]; then
  cp "${SOURCE_CONFIG}" "${TARGET_SSH_DIR}/config"
  chmod 600 "${TARGET_SSH_DIR}/config"
fi

touch "${KNOWN_HOSTS}"
chmod 644 "${KNOWN_HOSTS}"

if ! ssh-keygen -F github.com -f "${KNOWN_HOSTS}" >/dev/null 2>&1; then
  ssh-keyscan -t ed25519,rsa github.com >> "${KNOWN_HOSTS}" 2>/dev/null
fi

echo "OK: Pod SSH deploy key and github.com known_hosts initialized."
