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

## Proceso de release

Flujo real seguido para 1.2.0 (cerrada en código en master `fa41618`) y previsto para futuras versiones:

1. **Rama de trabajo:** crear una rama desde `origin/master`; no taggear desde una rama de trabajo. Los cambios se publican como PR con AGit: `git push origin <rama>:refs/for/master -o topic=<tema>`.
2. **Bump de versión:** actualizar `package.json`, `package-lock.json`, `src-tauri/tauri.conf.json`, `src-tauri/Cargo.toml` y `Cargo.lock` (solo la línea del paquete propio). Ejecutar `node scripts/validate-versions.cjs`; debe devolver la misma versión en los manifiestos.
3. **Verificación en worktree limpio:** crear un worktree temporal en el hash exacto que se va a publicar (nunca verificar sobre un árbol con formato o cambios sin commitear) y ejecutar:
   - `cargo fmt --check`
   - `cargo clippy --all-targets --locked -- -D warnings`
   - `cargo test --locked`
   - `cargo build --release --locked`
   - `node --check` sobre los JS del frontend
   Los esquemas de `src-tauri/gen/schemas/*.json` pueden aparecer modificados después del build sin cambio de contenido; comprobar el diff antes de asumir que hay cambios reales.
4. **Fusión:** crear una rama temporal desde `origin/master` y fusionar el PR con `--no-ff`; el commit de fusión es el que se taggea.
5. **Tag:** crear un tag anotado `vX.Y.Z` sobre el commit de fusión y empujarlo. No mover ni recrear tags existentes.
6. **Publicación:** hay dos caminos.
   - **(a) GitHub Releases:** `.github/workflows/release.yml` usa `tauri-apps/tauri-action` y
     se dispara al empujar un tag `v*` o por `workflow_dispatch` con `tag` + `platforms`.
     **Probado en real:** Linux/macOS el 2026-12-05 y macOS Intel el 2026-12-10.
     `platforms=macos-intel` compila solo Intel en `macos-15-intel` (los runners `macos-13`
     ya no existen) y **añade** los assets a la release existente sin recrearla.
     **Validación sin publicar:** el input `publish` (default `true`) permite ejecutar
     `workflow_dispatch` con `publish=false`: hace solo `tauri build` + sube un artifact,
     sin ejecutar `tauri-action` ni tocar la release. **Toda validación debe usar
     `publish=false`; `publish=true` solo para releases reales.**
     **Firma de código:** cableada y condicionada a secretos, pero **desactivada por decisión**
     (2026-12-10: no comprar certificados). Ver [docs/signing.md](signing.md).
   - **(b) Espejo a Gitea:** `node scripts/mirror-release-to-gitea.mjs --tag vX.Y.Z`.
     Requiere el repo y el tag ya empujados a Gitea y un token de API con `write:repository`
     y `read:user`. Descarga los assets de GitHub, los sube al release equivalente de Gitea
     y verifica SHA-256. Ver `scripts/README.md`.
     **Ejecutado para `v1.2.0` el 2026-12-10:** release #14 con los 9 assets y 9/9 SHA-256 OK.

### Incidente de validación (2026-12-10)

Un `workflow_dispatch` de prueba con `publish=true` (run `48641640538`) reemplazó los dos
assets Windows de `v1.2.0`: `tauri-action` **borra los assets con el mismo nombre** antes de
subir los nuevos. Se restauraron los originales desde `dist-local/v1.2.0/`:

- `AutoCommit_1.2.0_x64-setup.exe` — SHA-256 `be2fef7f3bc658162f6c461480426aa90650bde891b24d10f84791f7f5e9db90`
- `AutoCommit_1.2.0_x64_en-US.msi` — SHA-256 `d610252fc3b63690c21138ff41692ac240c11ee16a90245421fd1729a6e8a1d0`

El release conservó ID y fechas. **Regla permanente: las validaciones siempre usan
`publish=false`; `publish=true` solo para releases reales.**

La validación build-only se ejecutó el 2026-12-10 con `publish=false` (run `48647416608`):
artifact `autocommit-windows-v1.2.0` con los dos instaladores `NotSigned`; la release
`v1.2.0` no cambió (9 assets, mismos digests `be2fef7f…` / `d610252f…`).

### Lecciones aprendidas

- Verificar siempre el estado commiteado, no un árbol con formato sin commitear.
- Regenerar los instaladores después de cada bump y comprobar nombre, `ProductVersion` y SHA256 antes de publicarlos.
- `dist-local/` y `node_modules/` deben quedar fuera de Git.
- Respetar la regla de `AGENTS.md`: `operia-diff-auditor` y semáforo antes de commit y push.

> Lección de v1.0.7: si el tag se crea sin subir la versión en `tauri.conf.json`, los binarios quedan con nombre desfasado respecto al tag. Verificar el bump antes de taggear.

## Verificación antes de commit o PR

```bash
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
```

La suite actual tiene **117 tests** (incluye flujos reales con repositorios temporales para push, dry run, worktrees, CSV y secretos, además de envío off-device y escaneo de secretos). En frontend, `node --check` sobre `frontend/js/*.js` detecta errores de sintaxis; la comprobación visual se hace con `npm run dev` y el banner de bridge ausente es el comportamiento esperado si se abre la UI sin Tauri.

> Los tests no deben usar credenciales reales. Usa valores sintéticos y repositorios temporales.

`.gitea/workflows/runner-test.yml` es solo un smoke test del runner de Gitea Actions del servidor. El workflow de release de Gitea no está activo: se conserva como borrador en `docs/ci/gitea-release-wip.patch`. El pipeline de GitHub Actions se conserva para uso futuro, sin probar con el código actual.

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

`.gitea/workflows/runner-test.yml` es solo un smoke test manual (`workflow_dispatch`) del runner de Gitea Actions. El borrador de release para Gitea se conserva inactivo en `docs/ci/gitea-release-wip.patch`.
