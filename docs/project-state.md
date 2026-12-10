# Estado del proyecto — AutoCommit GitGenius

> Última actualización: 2026-10-26

## Qué es

Aplicación de escritorio (Tauri v2 + Rust + frontend HTML/CSS/JS) que automatiza commits de Git: monitoriza repositorios locales, analiza diffs, genera mensajes de commit con un LLM (local o cloud) y opcionalmente hace push a un remote. Publicado como open source (MIT) por Operia Systems.

- Repositorio público: `https://github.com/Phosky71/AutoCommit-GitGenius`
- Licencia: MIT (Copyright © 2026 Operia Systems)

## Estado actual

- **Proyecto cerrado en v1.2.0 a nivel de código.** `master` está en `fa41618a7b8458bbd603026a6bf7307868a01563` (merge del PR #7) y `release/1.2.0` en `ecc228cf58b130c943a6d7f0ecae6e84c296f178`.
- **Versión en código:** `1.2.0` en `package.json`, `package-lock.json`, `src-tauri/tauri.conf.json`, `src-tauri/Cargo.toml` y `Cargo.lock`. `scripts/validate-versions.cjs` confirma la coherencia.
- **Tests:** 117 tests Rust (`cargo test`) en verde; `cargo check`, `cargo clippy` y `node --check` (7/7) pasan. `git diff --check` limpio.
- **Keyring (AUD-024):** implementado con fallback a archivo; `config.json` guarda solo placeholders cuando el llavero está disponible.
- **Releases publicadas (2026-12-04):** `v1.2.0` y `v1.1.3` publicadas en GitHub.
  - **v1.2.0** es la release **Latest** y adjunta los dos instaladores de Windows x64
    (`AutoCommit_1.2.0_x64-setup.exe`, `AutoCommit_1.2.0_x64_en-US.msi`), con SHA-256
    verificado por GitHub y coincidente con los locales.
  - **v1.1.3** publicada como release **solo de código** (sin binarios), con notas
    generadas de los 100 commits de `v1.1.2..v1.1.3`.
  - `master` se publicó por fast-forward (`80ed3b4..e7e3cfe`, 118 commits).
- **Paridad de plataformas v1.2.0 (HECHO el 2026-12-05; macOS Intel el 2026-12-10):** la release *Latest* `v1.2.0`
  incluye **9 assets** de tres plataformas y dos arquitecturas de macOS:
  - Windows x64: `.exe` (NSIS) y `.msi`
  - Linux x64: `.AppImage`, `.deb` y `.rpm`
  - macOS arm64: `AutoCommit_1.2.0_aarch64.dmg` y `AutoCommit_aarch64.app.tar.gz`
  - macOS Intel (x64): `AutoCommit_1.2.0_x64.dmg` y `AutoCommit_x64.app.tar.gz`

  Los Linux, macOS y el target Intel se añadieron con `workflow_dispatch` y **no recrearon la release**:
  conserva su fecha original y los assets previos quedaron intactos byte a byte.
- **`release.yml` probado en real (HECHO el 2026-12-05):** los runs de Linux y macOS
  terminaron en verde. Se corrigieron dos defectos que impedían el dispatch:
  `matrix` no es válido en el `if` de un job (resuelto con un job `setup` que publica la
  matrix como output, `9f95bb2`) y `--locked` es un flag de cargo, no de `tauri build`
  (`8ef283d`).
- **macOS Intel (HECHO el 2026-12-10):** `release.yml` incorpora el runner **`macos-15-intel`**
  (los runners Intel vigentes; `macos-13` ya no existe). Dispatch de `v1.2.0` con
  `platforms=macos-intel` (run `48552574893`), en verde en ~8m21s. Añadió
  `AutoCommit_1.2.0_x64.dmg` (10,1 MB) y `AutoCommit_x64.app.tar.gz` (9,1 MB) a la misma
  release, sin recrearla.
- **Réplica en Gitea (HECHO el 2026-12-10):** release #14 publicada en Gitea con los **mismos
  9 assets** que GitHub y **SHA-256 9/9 verificado** por re-descarga. Creada con
  `scripts/mirror-release-to-gitea.mjs --tag v1.2.0`, idempotente para futuros releases.
- **Token de Gitea validado (2026-12-10):** el `GITEA_TOKEN` de usuario responde **200** en
  `/api/v1/user` y en el repo. Re-ejecución idempotente: release #14 reutilizado,
  **0 assets subidos · 9 ya presentes · 9/9 SHA-256 OK**. Scopes exactos:
  `read:repository`, `write:repository`, `read:user` (ver `scripts/README.md`).
- **Pendiente FUERA del repo:** verificar el pinning por SHA de las acciones con red.
  `RELEASE_TOKEN` **no** hace falta: el workflow usa `GITHUB_TOKEN`.

## Cierre de auditoría (37 hallazgos)

El informe original contiene 37 hallazgos (AUD-001 a AUD-037): **todos 37 están hechos**. El estado siguiente se comprobó contra el código de `release/1.2.0` (rama de trabajo).

### Hecho

- **Flujo de commit, HITL y UI (AUD-002, 003, 004, 005, 008, 009, 010, 015, 016, 017, 027, 028, 029, 031, 033, 035):** propagación del repo correcto en aprobaciones, preservación de `timer_enabled`/`pinned`, modo `ai` sin stage huérfano, tag fallido que no aborta commit/push/historial, exclusión mutua por repo, guardas de HITL, `save_config` sin sobrescribir estado del timer, estadísticas reales, `sanitize_timestamp`, dry run con untracked, estado vacío y escape de branch, aviso de bridge ausente, orden de CSV, filtro de `<remoto>/HEAD` y push solo contra la branch configurada.
- **LLM y robustez (AUD-001, 020, 021, 022, 034):** truncado UTF-8 seguro, errores HTTP acotados y redactados, `max_tokens` configurable con 429 acotado, guarda de secretos antes de envío off-device y parseo estricto de `YES`/`NO`. La guarda de AUD-022 se amplió después con AUD-039 (formatos comunes y JWT), fuera del informe original.
- **Seguridad (AUD-006, 011, 012, 013, 014, 018, 019, 023, 024, 032):** token fuera de argv mediante `GIT_CONFIG_*`, CSP mínima sin `unsafe-eval`, devtools solo en debug, separador `--` y validación de refs, proveedores LocalAI/Together, `stderr` redactado, CSV con quoting y neutralización de fórmulas, `open_url` limitado a `http(s)` y sin fuente externa en `index.html`, **keyring para API keys y git_token (AUD-024)**.
- **Rendimiento (AUD-007):** pipeline Git migrado a `tokio::process::Command` con timeouts y `kill_on_drop`; persistencia de config en `spawn_blocking`; `open_url` async (AUD-007 fase 2).
- **CI, build, validación y deuda (AUD-025, 026, 030, 036, 037):** `package-lock.json`, actions fijadas por SHA (pendiente verificar con red), validación de versiones en CI, limpieza de comandos muertos, validación de worktrees/bare, dependencias Tauri con actualizaciones de patch y smoke test de Gitea solo manual.

### Decisiones asumidas

- **Almacenamiento de secretos:** API keys y `git_token` se guardan en el keyring del SO (AUD-024) con fallback a archivo (placeholders en `config.json`) cuando el llavero no está disponible. No copiar `config.json` a issues, logs ni repositorios.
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

1. ~~Publicar las releases 1.1.3 y 1.2.0 (instaladores + `SHA256SUMS.txt`) en Gitea/GitHub
   y configurar el entorno (runner, secreto `RELEASE_TOKEN`, etiquetas verificadas).~~
   **HECHO el 2026-12-04 en GitHub.** v1.2.0 es la release *Latest* con los dos
   instaladores de Windows x64; v1.1.3 se publicó solo con código.
   **Gitea (2026-12-10):** repo y tag `v1.2.0` sincronizados; release replicado con los
   9 assets y SHA-256 9/9 (`scripts/mirror-release-to-gitea.mjs`).
   `RELEASE_TOKEN` no es necesario: el workflow usa `GITHUB_TOKEN`.
2. ~~**Paridad macOS/Linux de v1.2.0:** lanzar `release.yml` por `workflow_dispatch` o
   compilar en esas plataformas. Las releases 1.1.1 y 1.1.2 sí incluían `.dmg`,
   `.AppImage` y `.deb`; la 1.2.0 solo tiene Windows x64.~~
   **HECHO el 2026-12-05.** La release `v1.2.0` tiene **9 assets**: Windows x64 (`.exe`,
   `.msi`), Linux x64 (`.AppImage`, `.deb`, `.rpm`), macOS arm64 (`.dmg`,
   `.app.tar.gz`) y macOS Intel x64 (`.dmg`, `.app.tar.gz`). Linux, macOS arm64 e Intel
   se añadieron por `workflow_dispatch`; release no recreada y assets previos intactos.
3. ~~Probar macOS y Linux y la primera pasada de `ci.yml`/`release.yml` en real; después
   valorar publicar con el workflow conservado.~~
   **HECHO el 2026-12-05.** Runs de Linux (6m32s) y macOS (6m21s) en verde. Dos defectos
   corregidos por el camino: `matrix` en el `if` del job (`9f95bb2`) y `--locked`
   pasado a `tauri build`, que es flag de cargo (`8ef283d`).
4. ~~**macOS Intel (opcional):** añadir una entrada extra a la matrix con
   `--target x86_64-apple-darwin` para generar `.dmg` de Mac Intel. El runner
   `macos-latest` es arm64, así que hoy solo se publica Apple Silicon.~~
   **HECHO el 2026-12-10.** Entrada `macos-intel` en `platforms` y runner
   `macos-15-intel` en la matrix (`macos-13` ya no existe). Dispatch de `v1.2.0`:
   `.dmg` y `.app.tar.gz` x64 añadidos a la release.
5. Acciones de GitHub fijadas por SHA (verificar con red).
6. Firmar binarios, añadir capturas de pantalla, probar directamente la persistencia atómica de `persist_config` y ejecutar `cargo audit`/`npm audit` en local.

## Build local v1.2.0

- **Fecha:** 2026-10-26.
- **Ruta:** `dist-local/v1.2.0/` (ignorada por Git).
- **Artefactos:**
  - `AutoCommit_1.2.0_x64-setup.exe` — 8,358,112 bytes (7.97 MiB)
  - `AutoCommit_1.2.0_x64_en-US.msi` — 12,730,368 bytes (12.14 MiB)
  - `SHA256SUMS.txt` — hashes SHA-256 de los dos instaladores.
- **Estado:** publicado en GitHub el 2026-12-04 como release `v1.2.0` (*Latest*).
  El build local solo contiene los dos instaladores de Windows; los de Linux, macOS arm64 e
  macOS Intel se compilaron en GitHub Actions (2026-12-05 y 2026-12-10) y se adjuntaron a
  la misma release, que reúne **9 assets** de tres plataformas.
  **Gitea:** release `v1.2.0` con los mismos 9 assets; SHA-256 9/9 verificado.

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
