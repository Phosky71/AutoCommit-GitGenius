# Estado del proyecto — AutoCommit GitGenius

> Última actualización: 2026-10-22

## Qué es

Aplicación de escritorio (Tauri v2 + Rust + frontend HTML/CSS/JS) que automatiza commits de Git: monitoriza repositorios locales, analiza diffs, genera mensajes de commit con un LLM (local o cloud) y opcionalmente hace push a un remote. Publicado como open source (MIT) por Operia Systems.

- Repositorio público: `https://github.com/Phosky71/AutoCommit-GitGenius`
- Licencia: MIT (Copyright © 2026 Operia Systems)

## Estado actual

- **Versión publicada: v1.1.2** (último release en GitHub Releases, build multiplataforma vía `tauri-apps/tauri-action`).
- Plataformas con binarios en v1.1.2: Windows (instalador NSIS + MSI), macOS (dmg + app.tar.gz, Apple Silicon) y Linux (AppImage, deb, rpm) — Linux es nuevo a partir de v1.1.2.
- Versión en código: `1.1.3` en la rama `release/1.1.3` (coincide en `package.json`, `package-lock.json`, `src-tauri/tauri.conf.json`, `src-tauri/Cargo.toml` y `Cargo.lock`). La **última versión publicada sigue siendo v1.1.2**; no se ha creado tag ni release para 1.1.3.
- El PR #3 (`fix/v1.1.3`) está fusionado en `master` (`30430ac`). Los cierres de auditoría ocupan 21 commits de código más los commits de documentación.

## Cambios recientes

### Cierre de auditoría en `fix/v1.1.3` (pendiente de publicar)

- **AUD-018**: los errores de `git push` y `git commit` incluyen `stderr` redactado y truncado; si `stderr` está vacío se muestra el código de salida. La aserción del test de push sin credenciales se ajustó para no depender del texto exacto de Git.
- **AUD-022/AUD-039**: guarda de secretos antes de enviar diffs fuera del equipo (API key o endpoint remoto, incluido Custom). Si detecta un patrón probable, no llama al proveedor y usa el mensaje heurístico; el flujo de smart trigger emite además `ai-secret-guard`, y Settings avisa cuando el envío es off-device. Nunca registra ni transmite el valor detectado.
- **AUD-021**: `max_tokens` configurable con validación 64–4096 (default 512). Las respuestas HTTP 429 respetan `Retry-After` acotado a 3600 s y no se reintentan en bucle.
- **AUD-035**: el commit y el tag local se crean siempre; solo se omite el push de rama y de tag si `HEAD` no coincide con `push_branch`, informando en el resultado y el historial.
- **AUD-017**: el dry run de un repositorio sin `HEAD` incluye archivos untracked mediante un índice temporal.
- **AUD-027/028/029**: botón del estado vacío por delegación, branch sin doble escape y banner visible si falta el bridge de Tauri (en vez de promesas que resolvían `null`).
- **AUD-030/033**: `validate_repo_path` acepta `.git` directorio, `.git` archivo (worktree/submódulo) y bare repos; `list_remote_branches` oculta únicamente la línea simbólica `<remoto>/HEAD`, no ramas que contengan `HEAD`.
- **AUD-031**: UI y CSV comparten el mismo helper de orden (timestamp descendente).
- **AUD-026**: eliminados `get_masked_api_key`, `mask_api_key` y `stop_auto_commit` (0 usos); los campos legacy serializados de `AppConfig` se conservan documentados para no romper configs antiguos.
- **AUD-024**: almacenamiento en keyring diferido a v1.2.0; hasta entonces API keys y `git_token` siguen en texto plano.

### Base v1.1.2

- **Modos de disparo por repositorio (`trigger_mode`)**: cada repo puede usar `interval` (por tiempo) o `ai` (smart trigger: el LLM evalúa el diff y decide si el trabajo está "listo" para commitear; se guarda un hash del diff para no reevaluar el mismo diff y ahorrar tokens). Ver `src-tauri/src/timer.rs` y `src-tauri/src/llm.rs::ask_llm_if_ready`.
- **Git token para push silencioso** (`git_token` en `AppConfig`): si el push está habilitado y no hay token configurado, la ejecución del commit se corta antes de intentar el push. El token se pasa al proceso Git mediante `GIT_CONFIG_*` (`http.<host>.extraHeader`); el push usa el NOMBRE del remoto y la URL resuelta solo se sanea para calcular el ámbito del header. La app no pone credenciales en argv ni en logs, pero un remoto con un token embebido en `.git/config` sigue usándolo al hacer push; se recomienda `git remote set-url <nombre> https://host/ruta.git` y revocar el token antiguo. Ver `commands.rs` y `git.rs`.
- **Reordenación de repositorios** en la UI con drag & drop, botones de orden y "pinning" (`pinned` en `RepoEntry`).
- **Frontend modularizado**: la lógica de UI se dividió de un único `main.js` monolítico en módulos (`api.js`, `dom.js`, `main.js`, `modals.js`, `repos.js`, `settings.js`, `history.js`).
- Icono de aplicación añadido (pack completo en `src-tauri/icons/`, incluidos iOS/Android generados por Tauri).
- Workflow de prueba del runner de Gitea Actions (`.gitea/workflows/runner-test.yml`) — solo smoke test del runner, no sustituye al workflow de release de GitHub Actions.

## Problemas conocidos (ver `TODOLIST.MD`)

- **Hecho: migración a tokio::process::Command completada (AUD-007, fase 1+2).** `run_git` con timeouts/`kill_on_drop`; persistencia en `spawn_blocking`. No quedan llamadas bloqueantes en el pipeline Git; `open_url` es fire-and-forget. Las operaciones largas (git push) ya no bloquean la UI.
- **Pendiente de publicación:** los cierres AUD-017/018/021/022/026/027/028/029/030/031/033/035/039 están en `master` (`30430ac`). La versión en código es 1.1.3; la publicación y el tag siguen pendientes. La suite tiene 117 tests.
- **AUD-024 (v1.2.0):** no hay integración con el keyring del sistema; API keys y `git_token` se guardan en texto plano en `config.json`. La guarda de secretos cloud es best-effort y no sustituye la protección del archivo ni la revisión manual.
- **Validación vs. flujo:** la validación reconoce bare repos y worktrees, pero el flujo normal de commit sigue necesitando un working tree con cambios (`git add`/`git commit`); un bare repo no es un destino de commits.

## Restricciones y puntos delicados

- **Compatibilidad hacia atrás del `config.json`**: los campos nuevos (`git_token`, `trigger_mode`, `pinned`, `timer_enabled`, `theme`) llevan `#[serde(default)]` o default functions; si añades campos nuevos a `AppConfig`/`RepoEntry`, sigue la misma pauta para que config antiguos sigan cargando.
- **Persistencia atómica**: `persist_config` escribe primero a `config.tmp` (extensión `.tmp` sobre `config.json`) y luego hace `rename` — no cambiar a escritura directa.
- **API keys y `git_token` en texto plano** en `%APPDATA%\auto-commit-app\config.json`. Es una decisión asumida y documentada en el README; no copiar el contenido del config a ningún sitio. El keyring se abordará en v1.2.0 (AUD-024).
- **Guarda de secretos best-effort (AUD-022/AUD-039):** se aplica cuando el diff puede salir del equipo (API key o host no loopback, incluido Custom). Detecta asignaciones, prefijos conocidos, PEM, `.env`, JWT y URLs con credenciales, entre otros, pero no cadenas hexadecimales de 40 caracteres ni base64 sin cabecera (chocan con hashes de Git). No es un análisis exhaustivo.
- **Push seguro (AUD-035):** si `HEAD` no coincide con `push_branch`, no se hace push de rama ni de tag, pero el commit y el tag local sí se crean. No relajar esta comprobación sin revisar el flujo de confirmación.
- **`max_tokens` (AUD-021):** válido solo en 64–4096; default 512. El límite se valida también al cargar/guardar ajustes.
- El historial (`commit_history`) se trunca a 1000 entradas en `apply_history_entry`.
- `smart` y `ai` gastan tokens del proveedor configurado; `ask_llm_if_ready` trunca el diff de entrada deliberadamente.

## Próximos pasos naturales

1. (Completado) Migración Git a Tokio (AUD-007, fase 1+2).
2. Revisión final de `fix/v1.1.3` y PR contra `master`; el push requiere confirmación explícita.
3. Tras el merge, hacer el bump a `1.1.3` en `package.json` y `src-tauri/tauri.conf.json`, verificar `scripts/validate-versions.cjs`, crear el tag `v1.1.3` y dejar que GitHub Actions genere los binarios (ver `docs/development.md`).
4. v1.2.0: integrar keyring para API keys y `git_token` (AUD-024).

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
