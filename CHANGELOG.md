# Changelog

All notable changes to AutoCommit GitGenius are documented here.
This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

## [1.2.0] - 2026-10-26

### Added
- Best-effort secret guard before off-device LLM calls, including common credential formats and JWT-style values.
- Configurable max_tokens (64-4096, default 512) and bounded HTTP 429 handling.
- Dry run support for repositories without HEAD, including untracked files.
- Support for worktrees and bare repositories in path validation.
- Local tag creation even when HEAD differs from the configured push branch.
- **OS keyring storage for API key and git token (Windows Credential Manager / macOS Keychain / secret-service) with automatic migration and file fallback (AUD-024).**

### Changed
- Off-device sending is decided by endpoint and API key, not only by provider enum.
- CSV export uses the same newest-first order as the history UI.
- Remote branch listing hides only the symbolic <remote>/HEAD line.
- Documentation and version files updated for the pending 1.1.3 release.
- **Git pipeline fully async via tokio::process (AUD-007 fase 2 complete); open_url migrated to tokio::process.**
- **Gitea runner smoke test restricted to manual dispatch (workflow_dispatch only) (AUD-037).**
- **Frontend uses system font stack (no external CDN).**
- **package-lock.json added; CI uses npm ci; PR workflow added (cargo check/clippy/fmt + validate-versions).**

### Fixed
- Redacted and truncated Git stderr is included in commit and push errors.
- Push and tag push are skipped when HEAD does not match the configured push branch.
- Removed unused API key and timer commands while preserving legacy config compatibility.
- Empty-state button, branch labels and missing Tauri bridge handled more robustly.
- Empty-state add button uses event delegation (no duplicate listeners).
- Branch name display no longer double-escaped.

### Security
- Diff secret guard covers assignments, known prefixes, PEM blocks, .env files, JWTs and URLs with embedded credentials.
- Git token is passed through GIT_CONFIG_* and never appears in argv or logs.
- CSP without unsafe-eval; open_url accepts only http(s) URLs.
- **API key and git_token stored in OS keyring; config.json contains only placeholders; automatic migration on load.**

### Known limitations
- The secret scanner is best-effort and does not detect bare 40-character hex strings or headerless base64 because they collide with Git hashes.
- Keyring unavailable on some platforms → falls back to encrypted file (config.json placeholders).
- **Binarios de la 1.2.0 (NSIS + MSI) compilados en local en `dist-local/v1.2.0/`; publicación en Gitea/GitHub pendiente.**