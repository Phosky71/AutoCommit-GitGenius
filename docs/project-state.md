# Estado del proyecto — AutoCommit GitGenius

> Última actualización: 2026-10-23

## Qué es

Aplicación de escritorio (Tauri v2 + Rust + frontend HTML/CSS/JS) que automatiza commits de Git: monitoriza repositorios locales, analiza diffs, genera mensajes de commit con un LLM (local o cloud) y opcionalmente hace push a un remote. Publicado como open source (MIT) por Operia Systems.

- Repositorio público: `https://github.com/Phosky71/AutoCommit-GitGenius`
- Licencia: MIT (Copyright © 2026 Operia Systems)

## Estado actual

- **Cierre:** proyecto dado por finalizado en la versión **1.1.3**. `master` está en `74675500a7231e80f1e72de9466c49473f540b2e` (último merge: PR #2).
- **Versión en código:** `1.1.3` en `package.json`, `package-lock.json`, `src-tauri/tauri.conf.json`, `src-tauri/Cargo.toml` y `Cargo.lock`. `scripts/validate-versions.cjs` confirma la coherencia.
- **Tag:** `v1.1.3` anotado y presente en el remoto, sobre `d4e573fd31ca2129ec31676e74d84848bcfba762` (merge del PR #4). Ese commit **no** contenía `CHANGELOG.md`; el changelog llegó después, en `5465c6e5252bf26a50bceffd66b64992c0993f73` (merge del PR #5).
- **Última release PUBLICADA:** **v1.1.2** en GitHub Releases, con binarios para Windows (NSIS + MSI), macOS (dmg + app.tar.gz, Apple Silicon) y Linux (AppImage, deb, rpm).
- **Release 1.1.3:** **NO publicada**. Aplazada hasta configurar el entorno de Gitea. Los binarios 1.1.3 se generan en local con `npm run build` y no se versionan; `dist-local/` está excluido de Git.
- **Gitea:** existe el tag `v1.1.3`, pero no hay release ni binarios publicados. El borrador de workflow de release se conserva como documentación inactiva en `docs/ci/gitea-release-wip.patch`.
- **Tests:** 117 tests Rust (`cargo test --locked`).
- **Rama de trabajo v1.2.0:** `release/1.2.0` en `a880b63` (2 commits sobre `master`): keyring para secretos (AUD-024) y `open_url` async (AUD-007).

## Cierre de auditoría (37 hallazgos)

El informe original contiene 37 hallazgos (AUD-001 a AUD-037): **todos 37 están hechos**. El estado siguiente se comprobó contra el código de `release/1.2.0` (rama de trabajo).

### Hecho

- **Flujo de commit, HITL y UI (AUD-002, 003, 004, 005, 008, 009, 010, 015, 016, 017, 027, 028, 029, 031, 033, 035):** propagación del repo correcto en aprobaciones, preservación de `timer_enabled`/`pinned`, modo `ai` sin stage huérfano, tag fallido que no aborta commit/push/historial, exclusión mutua por repo, guardas de HITL, `save_config` sin sobrescribir estado del timer, estadísticas reales, `sanitize_timestamp`, dry run con untracked, estado vacío y escape de branch, aviso de bridge ausente, orden de CSV, filtro de `<remoto>/HEAD` y push solo contra la branch configurada.
- **LLM y robustez (AUD-001, 020, 021, 022, 034):** truncado UTF-8 seguro, errores HTTP acotados y redactados, `max_tokens` configurable con 429 acotado, guarda de secretos antes de envío off-device y parseo estricto de `YES`/`NO`. La guarda de AUD-022 se amplió después con AUD-039 (formatos comunes y JWT), fuera del informe original.
- **Seguridad (AUD-006, 011, 012, 013, 014, 018, 019, 023, 024, 032):** token fuera de argv mediante `GIT_CONFIG_*`, CSP mínima sin `unsafe-eval`, devtools solo en debug, separador `--` y validación de refs, proveedores LocalAI/Together, `stderr` redactado, CSV con quoting y neutralización de fórmulas, `open_url` limitado a `http(s)` y sin fuente externa en `index.html`, **keyring para API keys y git_token (AUD-024)**.
- **Rendimiento (AUD-007):** pipeline Git migrado a `tokio::process::Command` con timeouts y `kill_on_drop`; persistencia de config en `spawn_blocking`; `open_url` async (AUD-007 fase 2).
- **CI, build, validación y deuda (AUD-025, 026, 030, 036, 037):** `package-lock.json`, actions fijadas por SHA (pendiente verificar con red), validación de versiones en CI, limpieza de comandos muertos, validación de worktrees/bare, dependencias Tauri con actualizaciones de patch y smoke test de Gitea solo manual.

### Decisiones asumidas

- **Claves en texto plano:** decisión documentada para una app local-first. No copiar `config.json` a issues, logs ni repositorios.
- **Escáner de secretos best-effort:** detecta asignaciones, prefijos conocidos, PEM, `.env`, JWT y URLs con credenciales, pero no cadenas hexadecimales de 40 caracteres ni base64 sin cabecera porque chocan con hashes de Git. No sustituye la revisión manual.
- **Push y tag:** el commit y el tag local se crean siempre; el push de rama y de tag se omite si `HEAD` no coincide con `push_branch`.
- **Token en el entorno:** el token no aparece en argv ni en `.git/config`, pero sigue en el entorno del proceso `git` y puede ser leído por sus hooks. Un remoto con token embebido en `.git/config` se sigue usando; se recomienda limpiar la URL y revocar el token antiguo.

## Restricciones y puntos delicados

- **Compatibilidad de `config.json`:** los campos nuevos usan `#[serde(default)]` o defaults explícitos; mantener esa pauta para configuraciones antiguas.
- **Persistencia atómica:** `persist_config` escribe `config.tmp` y luego hace `rename`; no cambiar a escritura directa.
- **Validación vs. flujo:** se aceptan worktrees y bare repos en la validación, pero un bare repo no es un destino de commits.
- **AUD-021:** `max_tokens` solo es válido en 64–4096 (default 512).
- **Historial:** `commit_history` se trunca a 1000 entradas.
- **Smart trigger:** `smart` y `ai` gastan tokens del proveedor configurado; `ask_llm_if_ready` trunca el diff de entrada deliberadamente.

## Pendientes opcionales (solo externos al repo)

1. Configurar el entorno de Gitea (runner, secreto `RELEASE_TOKEN`, etiquetas verificadas) y publicar 1.1.3 manualmente subiendo instaladores y `SHA256SUMS.txt`.
2. Probar macOS y Linux y la primera pasada de `ci.yml`; después valorar publicar 1.1.3 en GitHub Releases con el workflow conservado.
3. Acciones de GitHub fijadas por SHA (verificar con red).
4. Firmar binarios, añadir capturas de pantalla, probar directamente la persistencia atómica de `persist_config` y ejecutar `cargo audit`/`npm audit` en local.

## Dónde mirar

| Necesitas | Sitio |
|---|---|
| Comandos Tauri expuestos al frontend | `src-tauri/src/commands.rs` |
| Estructura de config y tipos públicos | `src-tauri/src/config.rs` |
| Ejecución de Git, diff, mensajes heurísticos | `src-tauri/src/git.rs` |
| Llamadas LLM y prompt del sistema | `src-tauri/src/llm.rs` |
| Bucle de automatización en background | `src-tauri/src/timer.rs` |
| Módulos de UI | `frontend/js/` |
| Issues/roadmap viva | `TODOLIST.MD` (raíz del repo) |
| Borrador de release en Gitea (inactivo) | `docs/ci/gitea-release-wip.patch` |
