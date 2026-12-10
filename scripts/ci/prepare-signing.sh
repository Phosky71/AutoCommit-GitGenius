#!/usr/bin/env bash
#
# Conditional code-signing setup for CI.
#
# The script is deliberately all-or-nothing: it only exports signing material
# when a complete secret set is present. Otherwise it exports nothing and the
# build continues unsigned, exactly as before signing was wired.
#
# It never prints secret values.
#
# Usage: bash scripts/ci/prepare-signing.sh [macos|windows]
#        (defaults to $RUNNER_OS)

set -euo pipefail

log() {
  printf '[signing] %s\n' "$*"
}

require_github_env() {
  if [[ -z "${GITHUB_ENV:-}" ]]; then
    log "GITHUB_ENV is not set; this script must run inside GitHub Actions."
    exit 2
  fi
}

is_set() {
  local value="${1:-}"
  [[ -n "${value//[[:space:]]/}" ]]
}

write_env() {
  local key="$1"
  local value="$2"
  printf '%s=%s\n' "$key" "$value" >> "$GITHUB_ENV"
}

write_env_multiline() {
  local key="$1"
  local value="$2"
  local delimiter="EOF_SIGNING_${RANDOM}_${RANDOM}"
  {
    printf '%s<<%s\n' "$key" "$delimiter"
    printf '%s\n' "$value"
    printf '%s\n' "$delimiter"
  } >> "$GITHUB_ENV"
}

signing_config_path() {
  printf '%s/src-tauri/tauri.signing.conf.json' "${GITHUB_WORKSPACE:-$PWD}"
}

write_azure_signing_config() {
  local endpoint="$1"
  local account="$2"
  local profile="$3"
  local config_path
  config_path="$(signing_config_path)"
  mkdir -p "$(dirname "$config_path")"

  AZURE_ENDPOINT="$endpoint" \
    AZURE_ACCOUNT="$account" \
    AZURE_PROFILE="$profile" \
    node - "$config_path" <<'NODE'
const fs = require('node:fs');

const target = process.argv[2];
const config = {
  bundle: {
    windows: {
      signCommand: {
        cmd: 'artifact-signing-cli',
        args: [
          '-e', process.env.AZURE_ENDPOINT,
          '-a', process.env.AZURE_ACCOUNT,
          '-c', process.env.AZURE_PROFILE,
          '-d', 'AutoCommit',
          '%1',
        ],
      },
    },
  },
};

fs.writeFileSync(target, `${JSON.stringify(config, null, 2)}\n`);
NODE

  write_env TAURI_BUILD_ARGS "--config src-tauri/tauri.signing.conf.json"
  log "Windows signing config written (Azure Artifact Signing)"
}

prepare_macos() {
  local certificate="${APPLE_CERTIFICATE:-}"
  local certificate_password="${APPLE_CERTIFICATE_PASSWORD:-}"
  local apple_id="${APPLE_ID:-}"
  local apple_password="${APPLE_PASSWORD:-}"
  local team_id="${APPLE_TEAM_ID:-}"
  local api_issuer="${APPLE_API_ISSUER:-}"
  local api_key="${APPLE_API_KEY:-}"
  local api_key_p8="${APPLE_API_KEY_P8:-}"

  local has_certificate=false
  local has_apple_id=false
  local has_api_key=false

  if is_set "$certificate" && is_set "$certificate_password"; then
    has_certificate=true
  fi
  if is_set "$apple_id" && is_set "$apple_password" && is_set "$team_id"; then
    has_apple_id=true
  fi
  if is_set "$api_issuer" && is_set "$api_key" && is_set "$api_key_p8"; then
    has_api_key=true
  fi

  if [[ "$has_certificate" != true || ( "$has_apple_id" != true && "$has_api_key" != true ) ]]; then
    log "macOS signing disabled: incomplete set (certificate=$has_certificate apple_id=$has_apple_id api_key=$has_api_key)"
    return 0
  fi

  if [[ "$has_api_key" == true && ! "$api_key" =~ ^[A-Za-z0-9]+$ ]]; then
    log "macOS signing error: APPLE_API_KEY must be alphanumeric (got an invalid key id)."
    return 1
  fi

  write_env_multiline APPLE_CERTIFICATE "$certificate"
  write_env_multiline APPLE_CERTIFICATE_PASSWORD "$certificate_password"

  if is_set "${APPLE_SIGNING_IDENTITY:-}"; then
    write_env_multiline APPLE_SIGNING_IDENTITY "$APPLE_SIGNING_IDENTITY"
  fi

  if [[ "$has_api_key" == true ]]; then
    local key_path="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/AuthKey_${api_key}.p8"
    umask 077
    printf '%s' "$api_key_p8" > "$key_path"
    write_env_multiline APPLE_API_ISSUER "$api_issuer"
    write_env_multiline APPLE_API_KEY "$api_key"
    write_env APPLE_API_KEY_PATH "$key_path"
    log "macOS signing enabled: Developer ID certificate + App Store Connect API key"
  else
    write_env_multiline APPLE_ID "$apple_id"
    write_env_multiline APPLE_PASSWORD "$apple_password"
    write_env_multiline APPLE_TEAM_ID "$team_id"
    log "macOS signing enabled: Developer ID certificate + Apple ID"
  fi
}

prepare_windows() {
  local pfx="${WINDOWS_CERTIFICATE:-}"
  local pfx_password="${WINDOWS_CERTIFICATE_PASSWORD:-}"
  local azure_client_id="${AZURE_CLIENT_ID:-}"
  local azure_client_secret="${AZURE_CLIENT_SECRET:-}"
  local azure_tenant_id="${AZURE_TENANT_ID:-}"
  local azure_endpoint="${AZURE_ARTIFACT_SIGNING_ENDPOINT:-}"
  local azure_account="${AZURE_ARTIFACT_SIGNING_ACCOUNT:-}"
  local azure_profile="${AZURE_ARTIFACT_SIGNING_PROFILE:-}"

  local has_pfx=false
  local has_azure=false

  if is_set "$pfx" && is_set "$pfx_password"; then
    has_pfx=true
  fi
  if is_set "$azure_client_id" && is_set "$azure_client_secret" && is_set "$azure_tenant_id" \
     && is_set "$azure_endpoint" && is_set "$azure_account" && is_set "$azure_profile"; then
    has_azure=true
  fi

  # Azure Artifact Signing takes precedence when both sets are complete.
  if [[ "$has_azure" == true ]]; then
    write_env WINDOWS_SIGNING_MODE azure
    write_env_multiline AZURE_CLIENT_ID "$azure_client_id"
    write_env_multiline AZURE_CLIENT_SECRET "$azure_client_secret"
    write_env_multiline AZURE_TENANT_ID "$azure_tenant_id"
    write_env_multiline AZURE_ARTIFACT_SIGNING_ENDPOINT "$azure_endpoint"
    write_env_multiline AZURE_ARTIFACT_SIGNING_ACCOUNT "$azure_account"
    write_env_multiline AZURE_ARTIFACT_SIGNING_PROFILE "$azure_profile"
    write_azure_signing_config "$azure_endpoint" "$azure_account" "$azure_profile"
    return 0
  fi

  if [[ "$has_pfx" == true ]]; then
    write_env WINDOWS_SIGNING_MODE pfx
    log "Windows signing enabled: legacy PFX (pre-2023-06-01 certificate)"
    return 0
  fi

  log "Windows signing disabled: incomplete set (pfx=$has_pfx azure=$has_azure)"
}

require_github_env

target="${1:-${RUNNER_OS:-}}"
case "$target" in
  macos | macOS | darwin)
    prepare_macos
    ;;
  windows | Windows)
    prepare_windows
    ;;
  *)
    log "No code-signing preparation for platform '$target'"
    ;;
esac
