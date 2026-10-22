# TODO List


- [x] **Migrar comandos a Tokio (Async):** Completado (fase 1+2, AUD-007). git.rs y commands.rs usan run_git (tokio::process, timeouts, kill_on_drop); config persistence en spawn_blocking. Operaciones largas (git push) ya no bloquean la UI. (Quedan justificados: dialog en spawn_blocking, open_url fire-and-forget, fs de índice temporal en timer.rs.)

- [x] **Actualizar README.MD** — hecho (2026-10-19): release v1.1.2, modos de disparo, estructura actual del frontend y issues conocidos.

## v1.1.3 — cierre de auditoría (rama `release/1.1.3`, versión en código; publicación pendiente)

- [x] **AUD-018** — `stderr` redactado en errores de push/commit; fallback al código de salida si está vacío.
- [x] **AUD-022/AUD-039** — guarda best-effort de secretos antes de enviar diffs fuera del equipo (API key o endpoint remoto, incluido Custom); mensaje heurístico, aviso `ai-secret-guard` en smart trigger y aviso en Settings cuando el envío es off-device.
- [x] **AUD-021** — `max_tokens` configurable (64–4096, default 512) y HTTP 429 con `Retry-After` acotado sin reintentos.
- [x] **AUD-035** — el commit y el tag local se crean siempre; solo se omite el push de rama y de tag si `HEAD` no coincide con la branch configurada.
- [x] **AUD-017** — dry run sin `HEAD` incluye untracked mediante índice temporal.
- [x] **AUD-027/028/029** — robustez del estado vacío, escape de branch y aviso visible si falta el bridge de Tauri.
- [x] **AUD-030/033** — validación de worktrees, `.git` archivo y bare repos; filtro preciso de `<remoto>/HEAD`.
- [x] **AUD-031** — mismo orden de historial en UI y CSV.
- [x] **AUD-026** — eliminados `get_masked_api_key`, `mask_api_key` y `stop_auto_commit` sin uso; campos legacy de `AppConfig` conservados.
- [ ] **Publicar v1.1.3** — push/PR de `fix/v1.1.3` (confirmación explícita), revisión, merge, bump a `1.1.3` en `package.json` + `src-tauri/tauri.conf.json`, tag `v1.1.3` y verificación del release.
- [ ] **v1.2.0 / AUD-024** — almacenar API keys y `git_token` en el keyring del sistema; hasta entonces siguen en texto plano.
