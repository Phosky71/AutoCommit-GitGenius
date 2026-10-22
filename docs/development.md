# Desarrollo — AutoCommit GitGenius

## Requisitos

- **Node.js 20+** (solo scripts npm; el frontend no tiene bundler ni dependencias en runtime).
- **Rust stable** (toolchain completo).
- **Git** en `PATH` (lo consume la app en runtime).
- Opcional: un proveedor LLM accesible (LM Studio/Ollama locales, o API key cloud) para probar la generación.

## Comandos

| Acción | Comando |
|---|---|
| Desarrollo | `npm run dev` (equivale a `npx tauri dev`) |
| Build | `npm run build` (equivale a `npx tauri build`) |
| Instalar deps | `npm install` |

El instalador resultante se genera en `src-tauri/target/release/bundle/`.

## Release

La rama `fix/v1.1.3` contiene los cierres de auditoría, pero **no se ha hecho bump**: `package.json` y `src-tauri/tauri.conf.json` siguen en `1.1.2` y el release publicado sigue siendo v1.1.2.

1. Revisar y fusionar el PR de `fix/v1.1.3` en `master`. No taggear directamente desde la rama de trabajo.
2. Bump de versión en **dos sitios**: `package.json` y `src-tauri/tauri.conf.json` (deben coincidir; son la fuente del nombre de los binarios). Ejecutar `node scripts/validate-versions.cjs` si está disponible en el árbol.
3. `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. GitHub Actions (`.github/workflows/release.yml`, `tauri-apps/tauri-action`) construye automáticamente Windows (NSIS + MSI), macOS (dmg + app.tar.gz, Apple Silicon) y Linux (AppImage/deb/rpm) y publica el release.

> Lección de v1.0.7: si el tag se crea sin subir la versión en `tauri.conf.json`, los binarios quedan con nombre desfasado respecto al tag. Verificar el bump antes de taggear.

## Verificación antes de commit o PR

```bash
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
```

La suite actual tiene **117 tests** (incluye flujos reales con repositorios temporales para push, dry run, worktrees, CSV y secretos, además de envío off-device y escaneo de secretos). En frontend, `node --check` sobre `frontend/js/*.js` detecta errores de sintaxis; la comprobación visual se hace con `npm run dev` y el banner de bridge ausente es el comportamiento esperado si se abre la UI sin Tauri.

> Los tests no deben usar credenciales reales. Usa valores sintéticos y repositorios temporales.

`.gitea/workflows/runner-test.yml` es solo un smoke test del runner de Gitea Actions del servidor; el pipeline real de releases es GitHub Actions.

## Estructura del proyecto

```text
AutoCommit-GitGenius/
├── .github/workflows/release.yml   # Build multiplataforma en tags v*
├── .gitea/workflows/runner-test.yml # Smoke test del runner de Gitea
├── frontend/
│   ├── index.html                  # Shell: sidebar + paneles
│   ├── style.css                   # Design system, temas dark/light
│   └── js/
│       ├── api.js                  # Wrapper de llamadas IPC
│       ├── dom.js                  # Helpers de DOM
│       ├── main.js                 # Arranque y eventos globales
│       ├── modals.js               # Modales (repo, dry run, HITL)
│       ├── repos.js                # Panel de repos (drag & drop, pinning)
│       ├── settings.js             # Panel de settings
│       └── history.js              # Historial y exportación
├── src-tauri/
│   ├── src/                        # main, commands, config, git, llm, timer
│   ├── capabilities/               # Permisos Tauri v2
│   ├── Cargo.toml
│   └── tauri.conf.json
├── docs/                           # Esta documentación
├── TODOLIST.MD                     # Issues pendientes vivos
├── README.md
├── LICENSE (MIT)
└── package.json
```

## Convenciones

- Mensajes de commit según **Conventional Commits** (la app exige ese formato al LLM en su propio prompt, `llm.rs::SYSTEM_PROMPT`).
- Documentación interna del proyecto en **español** (`docs/`, TODOLIST). El README es bilingüe (EN/ES) por ser proyecto público open source.
- Tests: suite Rust en `src-tauri` (`cargo test --locked`, 117 tests); la UI se verifica manualmente con `npm run dev` y dry run.
- Config local de desarrollo: la app crea/lee `%APPDATA%\auto-commit-app\config.json` — al probar conviene revisar ese archivo si algo no persiste como se espera.

## Rama y flujo

- Rama principal: `master` (emparejada con `origin/master`, remoto GitHub `Phosky71/AutoCommit-GitGenius`).
- CI de PR en `.github/workflows/ci.yml` (ver sección CI); el release se dispara únicamente por tags.

## CI

El workflow `.github/workflows/ci.yml` se ejecuta en `pull_request` y en `push` a `master`:

- `test-ubuntu`: instala las dependencias de sistema de Tauri, configura la identidad git (los tests crean commits en repos temporales), ejecuta `cargo fmt --check` (no usa lockfile), `cargo clippy --all-targets --locked -- -D warnings` y `cargo test --locked` en `src-tauri/`.
- `test-windows`: `cargo test --locked` (hay rutas y hooks sensibles al SO).
- `cargo-audit`: job aparte, no bloqueante (`continue-on-error: true`), con el resultado visible.

Concurrencia con cancelación y permisos mínimos: `permissions: contents: read` a nivel de workflow y `contents: write` solo en el job de publicación de `release.yml`; la build de release usa `--locked`. Caché de cargo con `Swatinem/rust-cache` fijado por SHA.

El step `Validate versions` (`scripts/validate-versions.cjs`) compara `package.json`, `src-tauri/tauri.conf.json` y `src-tauri/Cargo.toml` (y el tag cuando aplica) y falla si difieren; se usa también en `release.yml` antes de construir.

Los workflows fijan las actions por SHA (con comentario de versión) y la toolchain de Rust a `1.99.1`, que satisface el MSRV real del árbol (`1.88.0`, impuesto por `time`, `time-macros`, `darling` y `plist`); `Cargo.toml` declara `rust-version = "1.88.0"`. Las dependencias de Tauri permiten actualizaciones a nivel de patch (`2.10`, `2.7`, `2.6`).

`.gitea/workflows/runner-test.yml` es solo un smoke test manual (`workflow_dispatch`) del runner de Gitea Actions.
