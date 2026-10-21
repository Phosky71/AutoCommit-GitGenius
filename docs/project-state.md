# Estado del proyecto — AutoCommit GitGenius

> Última actualización: 2026-10-19

## Qué es

Aplicación de escritorio (Tauri v2 + Rust + frontend HTML/CSS/JS) que automatiza commits de Git: monitoriza repositorios locales, analiza diffs, genera mensajes de commit con un LLM (local o cloud) y opcionalmente hace push a un remote. Publicado como open source (MIT) por Operia Systems.

- Repositorio público: `https://github.com/Phosky71/AutoCommit-GitGenius`
- Licencia: MIT (Copyright © 2026 Operia Systems)

## Estado actual

- **Versión publicada: v1.1.2** (último release en GitHub Releases, build multiplataforma vía `tauri-apps/tauri-action`).
- Plataformas con binarios en v1.1.2: Windows (instalador NSIS + MSI), macOS (dmg + app.tar.gz, Apple Silicon) y Linux (AppImage, deb, rpm) — Linux es nuevo a partir de v1.1.2.
- Versión en código: `1.1.2` (coincide en `package.json` y `src-tauri/tauri.conf.json`). En v1.1.2 los nombres de binarios y la versión del manifest ya coinciden (el desfase de v1.0.7 quedó corregido).
- La rama de trabajo es `master` y va emparejada con `origin/master`.

## Cambios recientes

- **Modos de disparo por repositorio (`trigger_mode`)**: cada repo puede usar `interval` (por tiempo) o `ai` (smart trigger: el LLM evalúa el diff y decide si el trabajo está "listo" para commitear; se guarda un hash del diff para no reevaluar el mismo diff y ahorrar tokens). Ver `src-tauri/src/timer.rs` y `src-tauri/src/llm.rs::ask_llm_if_ready`.
- **Git token para push silencioso** (`git_token` en `AppConfig`): si el push está habilitado y no hay token configurado, la ejecución del commit se corta antes de intentar el push. El token se pasa al proceso Git mediante `GIT_CONFIG_*` (`http.<host>.extraHeader`); el push usa el NOMBRE del remoto y la URL resuelta solo se sanea para calcular el ámbito del header. La app no pone credenciales en argv ni en logs, pero un remoto con un token embebido en `.git/config` sigue usándolo al hacer push; se recomienda `git remote set-url <nombre> https://host/ruta.git` y revocar el token antiguo. Ver `commands.rs` y `git.rs`.
- **Reordenación de repositorios** en la UI con drag & drop, botones de orden y "pinning" (`pinned` en `RepoEntry`).
- **Frontend modularizado**: la lógica de UI se dividió de un único `main.js` monolítico en módulos (`api.js`, `dom.js`, `main.js`, `modals.js`, `repos.js`, `settings.js`, `history.js`).
- Icono de aplicación añadido (pack completo en `src-tauri/icons/`, incluidos iOS/Android generados por Tauri).
- Workflow de prueba del runner de Gitea Actions (`.gitea/workflows/runner-test.yml`) — solo smoke test del runner, no sustituye al workflow de release de GitHub Actions.

## Problemas conocidos (ver `TODOLIST.MD`)

- **Hecho: migración a tokio::process::Command completada (AUD-007, fase 1+2).** `run_git` con timeouts/kill_on_drop; persistencia en `spawn_blocking`. No quedan llamadas bloqueantes en el pipeline Git; `open_url` es fire-and-forget. Las operaciones largas (git push) ya no bloquean la UI.
- **Hecho en esta sesión**: actualización del README (estaba desfasado en la lista de tareas).

## Restricciones y puntos delicados

- **Compatibilidad hacia atrás del `config.json`**: los campos nuevos (`git_token`, `trigger_mode`, `pinned`, `timer_enabled`, `theme`) llevan `#[serde(default)]` o default functions; si añades campos nuevos a `AppConfig`/`RepoEntry`, sigue la misma pauta para que config antiguos sigan cargando.
- **Persistencia atómica**: `persist_config` escribe primero a `config.tmp` (extensión `.tmp` sobre `config.json`) y luego hace `rename` — no cambiar a escritura directa.
- **API keys y `git_token` en texto plano** en `%APPDATA%\auto-commit-app\config.json`. Es una decisión asumida y documentada en el README; no copiar el contenido del config a ningún sitio.
- El historial (`commit_history`) se trunca a 1000 entradas en `apply_history_entry`.
- `smart` y `ai` gastan tokens del proveedor configurado; `ask_llm_if_ready` trunca el diff de entrada deliberadamente.

## Próximos pasos naturales

1. (Completado) Migración Git a Tokio (AUD-007, fase 1+2).
2. Siguiente release: al pushear un tag `v1.1.3`, GitHub Actions genera los binarios automáticamente (ver `docs/development.md`).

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
