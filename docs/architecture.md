# Arquitectura — AutoCommit GitGenius

## Visión general

Aplicación de escritorio Tauri v2 con backend en Rust y frontend web (HTML/CSS/JS sin framework de build). El frontend corre en el WebView embebido de Tauri y se comunica con el backend Rust por IPC mediante comandos `#[tauri::command]`. Las operaciones externas (Git, LLM) se ejecutan como procesos/HTTP desde Rust.

```text
┌───────────────────────────────────────────────┐
│ WebView (frontend/)                           │
│ index.html + style.css + js/* (módulos)       │
└───────────────────┬───────────────────────────┘
        │ invoke() (IPC, comandos Tauri)
┌───────────────────▼───────────────────────────┐
│ Backend Rust (src-tauri/src/)                 │
│ main.rs · commands.rs · config.rs             │
│ git.rs · llm.rs · timer.rs                    │
└────────────┬─────────────────────┬────────────┘
             │                     │
     git (CLI child proc)   HTTP (reqwest)
     repos locales          proveedores LLM
```

## Backend (src-tauri/src/)

| Módulo | Responsabilidad |
|---|---|
| `main.rs` | Punto de entrada, builder de Tauri, registro de comandos, gestión del estado `AppState`. |
| `commands.rs` | Todos los comandos expuestos por IPC (commit manual, dry run, CRUD de repos, settings, export CSV/JSON, start del timer). |
| `config.rs` | `AppConfig`, `RepoEntry`, `CommitHistoryEntry`, enums `LlmProvider` y `SmartMode`, por defecto por proveedor, persistencia JSON atómica y helpers (hash de diffs, timestamps saneados). |
| `git.rs` | Ejecución de comandos Git como procesos hijo, análisis de diffs (`DiffStats`), generación de mensajes heurísticos de fallback y ejecución del pipeline commit + push. |
| `llm.rs` | Cliente HTTP (reqwest, client estático con timeout de 45 s), prompt del sistema, llamada a chat completions (compatibel OpenAI) o a la API `/messages` de Anthropic, saneo de respuestas y `ask_llm_if_ready` para el smart trigger con IA. |
| `timer.rs` | Bucle de automatización en background cada 60 s, evaluación de intervalos/cooldown/disparo por repo, emisión de eventos al frontend. |

### Estado y concurrencia

- `AppState { config: Arc<Mutex<AppConfig>>, timer_running: Arc<Mutex<bool>>, in_flight: Arc<Mutex<InFlightMap>> }` — todo el estado (config global, repos, historial) vive en un `AppConfig` compartido y se persiste en un único JSON. `in_flight` es el mapa `path → lock` por repositorio que serializa el timer y el commit manual (AUD-008).
- El timer corre como tarea de Tokio spawned por `tauri::async_runtime`; se comunica con la UI mediante eventos (`commit-status`, `commit-error`) y trae la ventana al frente cuando hay aprobación pendiente (Human-in-the-Loop).

### Flujo de commit automático

1. Tick cada 60 s; para cada repo habilitado (`enabled && timer_enabled`) se comprueba el intervalo desde el último commit (`sanitize_timestamp` evita timestamps futuros corruptionos).
2. Si `trigger_mode == "ai"`: se hace stage, se calcula el hash del diff; si es idéntico a `last_checked_diff_hash` se omite (ahorro de tokens); si no, `ask_llm_if_ready` pregunta al LLM si el diff justifica un commit y aborta el ciclo si responde que no.
3. `run_commit_internal` (en `git.rs`): `git add .` → `git diff --cached` → estadísticas del diff → decisión de LLM según `SmartMode` (`always`/`smart` con umbral de líneas/`never` con heurística) → saneo del mensaje → prefijo de repo.
4. Si Human-in-the-Loop está activo, el pipeline devuelve un `PendingCommit` (mensaje editable, preview del diff, archivos cambiados) y detiene el flujo; el commit solo ocurre cuando el usuario confirma en la UI.
5. Commit `git commit -m`; si el repo/commit tiene push habilitado, se ejecuta `git push <remote> -- <branch>` usando el NOMBRE del remoto: el `git_token` viaja por `GIT_CONFIG_*` (`http.<host>.extraHeader`) y la URL resuelta solo se sanea para calcular el ámbito del header. La app no pone credenciales en argv ni en logs, pero un remoto con un token embebido en `.git/config` sigue usándolo al hacer push. Acción recomendada: `git remote set-url <remote> https://host/ruta.git` y revocar el token antiguo. Sin token configurado no se intenta el push.
6. El resultado se registra en `commit_history` (máximo 1000 entradas) y se persiste.

### Fallback de resiliencia

Si la llamada LLM falla (timeout, rate limit, respuesta inválida), se genera un mensaje heurístico a partir de las estadísticas del diff. La automatización sigue funcionando con proveedores caídos.

## Frontend (frontend/)

Sin framework ni bundler; `tauri.conf.json` sirve `frontend/` directamente (`frontendDist`). `js/api.js` encapsula las llamadas IPC (`invoke`), `dom.js` los helpers/ref del DOM, y el resto son módulos por vista:

| Módulo | Contenido |
|---|---|
| `api.js` | Wrapper de comandos Tauri. |
| `dom.js` | Referencias y helpers de DOM. |
| `main.js` | Arranque, eventos globales, listeners de backend. |
| `repos.js` | Render y lógica del panel de repositorios (incluye reordenación drag & drop y pinning). |
| `modals.js` | Modales: edición de repo, dry run, aprobación HITL. |
| `settings.js` | Panel de settings (proveedor, credenciales, git token, Smart Mode). |
| `history.js` | Historial con filtros y exportación CSV/JSON. |

## Persistencia

Un único JSON en el directorio de config del usuario (`%APPDATA%\auto-commit-app\config.json` en Windows; equivalentes para macOS/Linux vía `dirs::config_dir()`):

- Ajustes globales de proveedor LLM, Smart Mode, prefijo, HITL, tema, `git_token`.
- Lista de `RepoEntry` (config por repo + `last_commit_time`, `last_checked_diff_hash`, `pinned`, `timer_enabled`).
- `commit_history` completo (hasta 1000 entradas).

La escritura es atómica (tmp + rename) y los campos añadidos con posterioridad usan `#[serde(default)]` para retrocompatibilidad con configuraciones antiguas.

## Externos

- **Git**: se usa el binario `git` del sistema vía procesos hijo (no libgit2).
- **LLM**: endpoint compatible con OpenAI `/chat/completions` para todos los proveedores excepto Anthropic (API `/messages` propia). Los proveedores y defaults están en `config.rs::LlmProvider`.
- **CI/CD**: GitHub Actions (`tauri-apps/tauri-action`, `.github/workflows/release.yml`) construye y publica los binarios de Windows/macOS/Linux al pushear un tag `v*`; se conserva, pero no se ha probado con el código actual. El release 1.2.0 está cerrado en código (master `fa41618`) y pendiente de publicación en Gitea/GitHub. Gitea Actions mantiene un smoke test manual en `.gitea/workflows/runner-test.yml` y un borrador de release inactivo en `docs/ci/gitea-release-wip.patch`.

## Seguridad

- Las API keys y el token de Git se almacenan en el **keyring del SO** (AUD-024) cuando está disponible, con fallback a archivo (`config.json` con placeholders) si no lo está. Es una decisión documentada para un app de escritorio local-first. Restringir el acceso al archivo y no copiarlo a issues, logs ni repositorios.
- `tauri.conf.json` define una CSP mínima (`default-src 'self'`, sin `unsafe-eval`); la feature `devtools` solo está disponible en builds de debug. Capabilities de Tauri v2 restringidas en `src-tauri/capabilities/default.json`.
- El token Git ya no se inyecta en la URL del remote: el push usa el NOMBRE del remoto y el token se pasa al proceso hijo mediante `GIT_CONFIG_COUNT/KEY/VALUE` (`http.<host>.extraHeader` con `Authorization: Basic ...`), por lo que no aparece en argv ni en `.git/config`. El header se acota al host (y puerto) del remoto. Se preservan entradas `GIT_CONFIG_*` preexistentes. Requiere Git >= 2.31 (verificado en tiempo de ejecución con `git --version`); si no se cumple, el push falla con un error claro y no hay fallback a la URL con token. La redacción de stderr (`redact_git_stderr`) sigue activa como segunda barrera, incluida la forma base64 del token. Limitación: el token sigue presente en el entorno del proceso `git` y puede ser leído por sus hooks.
