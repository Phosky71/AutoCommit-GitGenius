# AUDIT-CHECKLIST — AutoCommit GitGenius

Checklist de hallazgos de `docs/audit/AUDIT-REPORT.md` para ir marcando conforme se corrigen. Ordenado por sprint según `FIX-PLAN.md`.

## Sprint 0 — Críticos

- [x] AUD-001 Panic por slicing UTF-8 al truncar diffs (`git.rs:94-97`, `llm.rs:160-163`)
- [x] AUD-002 HITL del timer puede commitear el repositorio equivocado (`frontend/js/main.js:44-49`)
- [x] AUD-003 Editar repo desactiva `timer_enabled` y pierde `pinned` (`frontend/js/modals.js:160-173`)
- [x] AUD-004 Modo `ai`: stage prematuro huérfano y diff sin reevaluación (`timer.rs:66-103`)

## Sprint 1 — Flujo de commit/HITL

- [ ] AUD-005 `git tag` fallido tras commit abandona push + historial (`commands.rs:132-142`)
- [ ] AUD-006 Inyección de token inconsistente entre timer y confirm_commit (`commands.rs:152-163`)
- [x] AUD-008 Race entre timer y commit manual (doble commit posible) (`timer.rs`, `commands.rs:12-98`)
- [x] AUD-009 HITL pendiente encadenado sin guardas (`timer.rs:111-149`)
- [x] AUD-015 Historial de confirm_commit con stats a 0 (`commands.rs:188-200`)

## Sprint 2 — Settings/config

- [ ] AUD-010 `save_config` con snapshot de la UI sobrescribe estado del timer (`commands.rs:221-230`)
- [ ] AUD-014 Select de proveedores sin LocalAI ni Together (`index.html:111-121`)
- [ ] AUD-016 `sanitize_timestamp` no aplicado en run_commit manual (`commands.rs:48`)

## Sprint 3 — Robustez/seguridad rápidos

- [ ] AUD-012 Argumentos de git sin separador `--` (`commands.rs:139`, `git.rs:322-324`)
- [ ] AUD-017 Dry run sin HEAD no incluye untracked (`git.rs:158-166`)
- [ ] AUD-018 Errores de git sin stderr (`git.rs`, `commands.rs:124-135`)
- [ ] AUD-019 Export CSV con datos alterados y CSV injection (`commands.rs:324-335`)
- [ ] AUD-020 Errores de LLM con body completo en la UI (`llm.rs:113, 141`)
- [ ] AUD-023 `open_url` permite URLs arbitrarias (`commands.rs:399-419`)
- [ ] AUD-034 ask_llm_if_ready: parseo de "YES" no robusto (`llm.rs:168-172`)

## Sprint 4 — Endurecimiento

- [ ] AUD-007 Comandos Git bloqueantes en contexto async Tokio (`git.rs`, `commands.rs:382`) → migración `tokio::process`
- [ ] AUD-011 `csp: null` + devtools en release + atributos sin escapar (`tauri.conf.json`, `Cargo.toml:7`, `repos.js`)
- [ ] AUD-013 git_token en la línea de comandos del push (`git.rs:315-327`, `commands.rs:156-170`)
- [ ] AUD-021 max_tokens=256 fijo y sin manejo de 429 (`llm.rs:103, 127`)
- [ ] AUD-022 Diffs con secretos enviados a LLM cloud sin filtros (`git.rs:99-103`)
- [ ] AUD-024 Secretos en texto plano + devtools en capabilities (`config.rs`, `capabilities/default.json`)

## Sprint 5 — CI/CD y build

- [ ] AUD-025 Sin package-lock, actions flotantes, sin check de versión en CI (`release.yml`, `package.json`)
- [ ] AUD-036 Cargo.toml fija versiones exactas con `=` (`Cargo.toml:7-10, 18-19`)
- [ ] AUD-037 runner-test.yml: trigger manual o eliminación (`.gitea/workflows/runner-test.yml`)

## Sprint 6 — Limpieza y DX

- [ ] AUD-026 Campos legacy y comandos muertos (`config.rs:126-130`, `commands.rs:259-264`, `main.rs:39`)
- [ ] AUD-027 Listener duplicado en estado vacío de repos (`repos.js:43-49`)
- [ ] AUD-028 Doble escape en nombre de rama (`repos.js:217-222`)
- [ ] AUD-029 api.js: `Promise.resolve(null)` silencioso (`frontend/js/api.js:1-2`)
- [ ] AUD-030 validate_repo_path no detecta worktrees/bare (`commands.rs:267-269`)
- [ ] AUD-031 CSV exportado con orden distinto a la UI (`commands.rs:316-335`)
- [ ] AUD-032 Fuente web desde CDN externo (`index.html:7-8`)
- [ ] AUD-033 list_remote_branches filtra branches con "HEAD" (`commands.rs:286-290`)
- [ ] AUD-035 Push contra la branch configurada, no HEAD (`git.rs:322-324`, `commands.rs:166-170`)

## Verificaciones transversales (al cerrar cada sprint)

- [ ] `git status` limpio de archivos ajenos y solo cambios esperados
- [ ] `cargo check` + `cargo clippy` + `cargo fmt --check` (requiere toolchain Rust — buclear manual instalado si es necesario `rustup`)
- [ ] `cargo test` (nuevos tests de `TEST-PLAN.md`)
- [ ] `npm audit` tras añadir `package-lock.json`
- [ ] Actualizar `docs/project-state.md` y TODOLIST.MD tras cerrar los bugs principales
- [ ] Actualizar README (Known issues, features implicadas) si cambia comportamiento visible
- [ ] Versión: bumps coherentes en package.json + tauri.conf.json + Cargo.toml antes de cada release tag
