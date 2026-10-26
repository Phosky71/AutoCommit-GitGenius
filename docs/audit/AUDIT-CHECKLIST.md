# AUDIT-CHECKLIST — AutoCommit GitGenius

Checklist de hallazgos de `docs/audit/AUDIT-REPORT.md` para ir marcando conforme se corrigen. Ordenado por sprint según `FIX-PLAN.md`.

## Sprint 0 — Críticos

- [x] AUD-001 Panic por slicing UTF-8 al truncar diffs (`git.rs:94-97`, `llm.rs:160-163`)
- [x] AUD-002 HITL del timer puede commitear el repositorio equivocado (`frontend/js/main.js:44-49`)
- [x] AUD-003 Editar repo desactiva `timer_enabled` y pierde `pinned` (`frontend/js/modals.js:160-173`)
- [x] AUD-004 Modo `ai`: stage prematuro huérfano y diff sin reevaluación (`timer.rs:66-103`)

## Sprint 1 — Flujo de commit/HITL

- [x] AUD-005 `git tag` fallido tras commit abandona push + historial (`commands.rs:132-142`)
- [x] AUD-006 Inyección de token inconsistente entre timer y confirm_commit (`commands.rs:152-163`)
      - FIX: `build_authenticated_remote(url, token) -> Option<String>` único en
        `git.rs`, usado por el timer y por confirm_commit. Descarta credenciales
        previas (`usuario@` / `usuario:pass@`), no inyecta nada en ssh:/file:/
        git:// o sin esquema, y con token vacío devuelve None.
      - Tests: git::tests (6 casos unitarios) + flow_tests::
        push_con_credenciales_previas_no_filtran_el_token_en_los_mensajes
        (remoto https con usuario@ en puerto cerrado: push falla de forma
        controlada y ningún mensaje ni entrada del historial contiene el token
        ni la URL).
- [x] AUD-008 Race entre timer y commit manual (doble commit posible) (`timer.rs`, `commands.rs:12-98`)
- [x] AUD-009 HITL pendiente encadenado sin guardas (`timer.rs:111-149`)
- [x] AUD-015 Historial de confirm_commit con stats a 0 (`commands.rs:188-200`)

## Sprint 2 — Settings/config

- [x] AUD-010 `save_config` con snapshot de la UI sobrescribe estado del timer (`commands.rs:221-230`)
- [x] AUD-014 Select de proveedores sin LocalAI ni Together (`index.html:111-121`)
- [x] AUD-016 `sanitize_timestamp` no aplicado en run_commit manual (`commands.rs:48`)

## Sprint 3 — Robustez/seguridad rápidos

- [x] AUD-012 Argumentos de git sin separador `--` (`commands.rs:139`, `git.rs:322-324`)
      - FIX: `--` en `git tag`, `git remote get-url`, `git push <remote> -- <ref>`
        (rama y tag) en git.rs y commands.rs.
      - FIX: validación `is_valid_ref_name` (git.rs): rechaza vacío, prefijo
        `-`, espacios/control, `..`, `@{`, `.lock`, terminales `/`/`.` y
        `~ ^ ? * [ \ :`. Aplicada en el push del timer y de confirm_commit
        (skip con aviso), en `add_repo`/`update_repo` (Err) y en la UI
        (modals.js `validRefName` en `saveRepo` y en el tag de `confirmApproval`).
      - Tests: git::tests (2, con `-f`, `--upload-pack=C:\bin\sh`, `main; x`, ...)
        + flow_tests::los_nombres_de_ref_invalidos_no_llegan_a_git
        (tag `-f` no se crea; rama hostil no llega al remoto; rama válida sí).
- [x] AUD-017 Dry run sin HEAD no incluye untracked (`git.rs:158-166` → implementado: `run_commit_internal` dry run sin HEAD crea índice temporal `GIT_INDEX_FILE` (`auto-commit-dry-index-*.tmp`), `git add .` sobre él y `git diff --cached`, mostrando también untracked; índice real intacto, temp borrado al final)
      - Evidencia: `src-tauri/src/git.rs:515-576` (temp_index, has_head, diff_args, diff_envs).
- [x] AUD-018 Errores de git sin stderr (`git.rs`, `commands.rs:124-135`)
      - FASE 1 en `run_commit_internal` (refactor/async-git): los tres fallos
        (`git add`, `git commit`, `git push`) llevan ahora la causa real —
        stderr truncado a 500 bytes con `truncate_at_char_boundary` y sin
        secretos (`redact_git_stderr`: URLs con credenciales →
        `[git-url-redacted]` y token → `[redacted]`); push por `.output()`
        con timeout 5 min ya no asume "Invalid Token or Branch".
      - Tests: git::stderr_redact_tests (4, incl. truncado UTF-8)
        + flow_tests::el_stderr_de_git_llega_al_mensaje_con_la_causa_real
        (hook pre-commit que rechaza: el texto del hook llega al usuario)
        + flow_tests::el_stderr_del_push_del_timer_no_filtra_token_ni_url
        (push al puerto cerrado incluye "unable to access"/"Failed to
        connect" sin token ni URLs con credenciales).
      - Pendiente fase 2: los `.status()` de `commands.rs` (manual/tag) —
        nada filtrable va por argv allí (git sanitiza su stderr), pero el
        resta cuyo stderr se descarta se resolverá con la migración async de
        commands.rs.
- [x] AUD-019 Export CSV con datos alterados y CSV injection (`commands.rs:324-335`)
      - FIX: `csv_cell()` (commands.rs): TODA celda de texto entre comillas
        (RFC 4180), comillas internas dobladas, saltos de línea PRESERVADOS
        (ya no se sustituyen por espacios ni las comas del repo_path por ';')
        y neutralización de fórmulas: prefijo `'` si la celda empieza por
        `= + - @`. Los campos numéricos/bool van sin citar.
      - Tests: commands::tests_csv_cell (6) + flow_tests::
        la_exportacion_csv_cita_todo_y_neutraliza_formulas (path con coma,
        mensaje `=cmd|'/c calc'!A0`, comillas dobladas y salto de línea).
- [x] AUD-020 Errores de LLM con body completo en la UI (`llm.rs:113, 141`)
      - FIX: `truncate_error_body(body, api_key)` en llm.rs aplicado a los
        errores HTTP de los dos caminos (Anthropic y chat/completions):
        recorta el body a ~500 bytes con `truncate_at_char_boundary` (UTF-8
        seguro) y enmascara la api_key si la respuesta la reflejara
        ("[redacted]"); ni el body kilométrico ni la clave llegan a la UI.
      - Tests: llm::tests (3) — body largo multibyte ('→' de 3 bytes) ≤ 500
        bytes sin pánico, api_key nunca en el output, body corto intacto.
- [x] AUD-023 `open_url` permite URLs arbitrarias (`commands.rs:399-419`)
      - FIX: allowlist `is_safe_open_url` en commands.rs: solo `http://` y
        `https://` (case-sensitive). Cualquier otro esquema (file:,
        javascript:, data:, ms-msdt:, search-ms:, ftp:, mailto:, vacío,
        mayúsculas) se rechaza con Err y NO se pasa a rundll32/ShellExecute
        ni al equivalente macOS/Linux.
      - Tests: commands::tests_open_url (2 — acepta http(s); rechaza los 9
        esquemas peligrosos y casos límite).
- [x] AUD-034 ask_llm_if_ready: parseo de "YES" no robusto (`llm.rs:168-172`)
      - FIX: `parse_yes_no()` en `llm.rs` — YES/NO de token único (tolera
        puntuación final, fences de código y comillas). Todo lo demás (vacío,
        markdown, "YES, but...", basura) es FALLO: sin hash anotado y con
        reintento en el siguiente tick, nunca un YES ni un NO fingido.
      - Tests: llm.rs::parse_yes_no_* (3 tests) + flow_tests::ai_respuesta_*

## Sprint 4 — Endurecimiento

- [x] AUD-007 Comandos Git bloqueantes en contexto async Tokio (`git.rs`, `commands.rs:382`) -> migracion `tokio::process` (fase 1+2 **COMPLETADA**)
      - FASE 1 (refactor/async-git): `run_git`/`ejecutar_con_timeout`
        (tokio::process, kill_on_drop, GIT_TERMINAL_PROMPT=0, timeouts 60 s /
        push 5 min) y TODO el pipeline de `run_commit_internal` ya async;
        persist_config migrado a spawn_blocking (patrón snapshot); timer.rs
        bloque ai sigue sync.
      - FASE 2 (commands.rs: `open_url` migrado a tokio::process, `select_directory` ya en spawn_blocking, todos los paths de comandos usan run_git async).
      - Tests de la fase:
        * git::git_run_tests (4: ejecución+stdout, GIT_INDEX_FILE, stderr en
          fallo, timeout simulado) y git::stderr_redact_tests (4).
        * flow_tests::un_push_lento_no_bloquea_otros_comandos: hook pre-push
          que duerme 6 s en el emisor; el push dura ≥ 5 s mientras get_config
          responde en < 3 s en el MISMO runtime current-thread (demuestra que
          el pipeline async no bloquea el worker de Tokio).
        * flow_tests::el_stderr_de_git_llega_al_mensaje_con_la_causa_real y
          el_stderr_del_push_del_timer_no_filtra_token_ni_url (AUD-018).
- [x] AUD-011 `csp: null` + devtools en release + atributos sin escapar (`tauri.conf.json`, `Cargo.toml:7`, `repos.js`)
- [x] AUD-013 git_token en la línea de comandos del push (`git.rs:315-327`, `commands.rs:156-170`)
- [x] AUD-021 max_tokens=256 fijo y sin manejo de 429 (`llm.rs:103, 127`)
      - FIX: `max_tokens` configurable (default 512, rango 64-4096), manejo 429 con `Retry-After` parseado y acotado, `rate_limit_error` propio.
      - Tests: `llm::tests::aud021_*` (retry_after, error 429 redacta clave, max_tokens en ambos cuerpos).
- [x] AUD-022 Diffs con secretos enviados a LLM cloud sin filtros (`git.rs:99-103`)
      - FIX: `scan_diff_for_secrets`, `secret_guard_message`, guarda en `llm_commit_message` y `ask_llm_if_ready`. `sends_diff_off_device` considera endpoint/clave. Bloquea antes de red, avisa UI.
      - Tests: `llm::tests::aud022_*` (todos los patrones, rutas sensibles, linealidad, no expone valores).
- [x] AUD-024 Secretos en texto plano + devtools en capabilities (`config.rs`, `capabilities/default.json`)
      - FIX: crate `keyring` (Windows Credential Manager / macOS Keychain / secret-service), migración automática al arrancar, fallback a archivo si llavero no disponible, serde(default) en campos, escritura atómica `persist_config` intacta, sin loguear secretos. Tests de migración y fallback en `config.rs` y `flow_tests.rs`.

## Sprint 5 — CI/CD y build

- [x] AUD-025 Sin package-lock, actions flotantes, sin check de versión en CI (`release.yml`, `package.json`)
      - FIX: `package-lock.json` committeado, `release.yml` usa `npm ci`, nuevo `.github/workflows/ci.yml` en pull_request con cargo check/clippy/fmt/validate-versions. Acciones con tags (SHA pinning pendiente de verificación con red). Workflows no probables localmente.
- [x] AUD-036 Cargo.toml fija versiones exactas con `=` (`Cargo.toml:7-10, 18-19`)
      - FIX: Cargo.toml usa rangos de minor (`"2.10"`, `"2.7"`, etc.) + `Cargo.lock` versionado. `cargo audit` recomendado en CI.
- [x] AUD-037 runner-test.yml: trigger manual o eliminación (`.gitea/workflows/runner-test.yml`)
      - FIX: ya era `workflow_dispatch:` only (solo manual).

## Sprint 6 — Limpieza y DX

- [x] AUD-026 Campos legacy y comandos muertos (`config.rs:126-130`, `commands.rs:259-264`, `main.rs:39`)
      - FIX: campos legacy comentados como `// LEGACY (AUD-026)` en `AppConfig`; comandos `get_masked_api_key`, `mask_api_key`, `stop_auto_commit` eliminados del registro en `main.rs` y de `commands.rs`.
- [x] AUD-027 Listener duplicado en estado vacío de repos (`repos.js:43-49`)
      - FIX: delegación de eventos en `setupRepoDelegation` maneja `#btn-add-repo-empty` (línea 144), no hay listeners duplicados.
- [x] AUD-028 Doble escape en nombre de rama (`repos.js:217-222`)
      - FIX: `loadBranchForRepo` usa `el.textContent = branch || ''` (línea 226) sin `escHtml`.
- [x] AUD-029 api.js: `Promise.resolve(null)` silencioso (`frontend/js/api.js:1-2`)
      - FIX: `invoke` y `listen` lanzan error visible + aviso UI si bridge no listo (`hasTauriBridge`, `showBridgeWarning`).
- [x] AUD-030 validate_repo_path no detecta worktrees/bare (`commands.rs:267-269`)
      - FIX: acepta `.git` como dir/file y detecta bare repo (HEAD + objects + refs).
- [x] AUD-031 CSV exportado con orden distinto a la UI (`commands.rs:316-335`)
      - FIX: `export_history_csv` usa `ordenar_historial_desc` igual que UI.
- [x] AUD-032 Fuente web desde CDN externo (`index.html:7-8`)
      - FIX: `--font-body` en `style.css` usa system-ui stack, sin `fontshare`.
- [x] AUD-033 list_remote_branches filtra branches con "HEAD" (`commands.rs:286-290`)
      - FIX: `es_head_simbolico_remoto` filtra solo `*/HEAD` con `->` o HEAD simbólico.
- [x] AUD-035 Push contra la branch configurada, no HEAD (`git.rs:322-324`, `commands.rs:166-170`)
      - FIX: `current_branch_name` comprobado antes de push, avisa si difiere.

## Verificaciones transversales (al cerrar cada sprint)

- [x] `git status` limpio de archivos ajenos y solo cambios esperados
- [x] `cargo check` + `cargo clippy` + `cargo fmt --check` (requiere toolchain Rust — buclear manual instalado si es necesario `rustup`)
- [x] `cargo test` (nuevos tests de `TEST-PLAN.md`)
- [ ] `npm audit` tras añadir `package-lock.json`
- [ ] Actualizar `docs/project-state.md` y TODOLIST.MD tras cerrar los bugs principales
- [ ] Actualizar README (Known issues, features implicadas) si cambia comportamiento visible
- [ ] Versión: bumps coherentes en package.json + tauri.conf.json + Cargo.toml antes de cada release tag

## Validación automatizada del Sprint 1 (2026-10-20)

Validación ejecutada **con código** (sin pasos manuales): repositorios Git
temporales, app simulada de Tauri (`tauri::test::mock_app`) y configuración
persistida en un directorio temporal (override de `get_config_path` solo en
builds de test: el `config.json` real del usuario no se lee ni se escribe).
Suite: `cargo test` → 25 tests (16 previos + 9 de flujo).

| Caso | Estado | Evidencia automatizada | Corrección |
|---|---|---|---|
| HITL y descarte | Superado | `hitl_el_timer_emite_una_unica_aprobacion_y_bloquea_hasta_resolverla` (1 PendingCommit por operación; el 2.º tick no emite otra; el descarte limpia el flag y en modo `ai` no deja nada staged; la confirmación commitea y registra historial) y `hitl_el_descarte_deja_el_repo_listo_para_la_siguiente_operacion` | Ninguna adicional: AUD-009 (`21f7fed`) correcto. Nota: el gate `pending_approval` se aplica al timer (según especificación); el commit manual no lo consulta |
| Timer frente a ejecución manual | Superado (se detectó y corrigió un defecto adicional) | `el_timer_y_la_ejecucion_manual_no_producen_commits_duplicados` (1 commit exacto con ambos flujos en paralelo), `el_commit_manual_espera_al_slot_del_repo_y_no_produce_efectos` (bloqueo verificado con waker no-op, sin efectos), `los_slots_de_exclusion_son_independientes_por_repositorio`, `el_cooldown_bloquea_dentro_de_la_ventana_y_permite_el_commit_al_vencer` | **Defecto encontrado**: el timer ejecutaba el pipeline con el snapshot de `repos` del inicio del tick → con un `last_commit_time` rancio el cooldown era ineficaz. Corregido en `6dfadd4` (relectura del repo tras adquirir el slot) con test de regresión `el_timer_relee_el_cooldown_fresco_tras_adquirir_el_slot`, que **falla sin el fix** y pasa con él |
| Estadísticas del historial | Superado (capa backend) / No automatizable (capa UI) | `confirm_commit_registra_las_estadisticas_reales_del_diff` (compara la entrada del historial con el `git diff --cached --numstat` real: fichero nuevo, modificado, binario; `used_llm` real; sin cambios staged no hay commit ni entrada) + 5 tests unitarios de `parse_numstat` (binarios `-`, renombrados `=>` y `{a => b}`, líneas malformadas/vacías, salida vacía) | Ninguna: AUD-015 (`76d2d3f`) correcto. La capa de presentación (render del panel de historial en `history.js`) no se verifica automáticamente: el frontend no tiene bundler ni runner de tests |
| Tag duplicado | Superado | `un_tag_duplicado_no_aborta_el_commit_el_push_ni_el_historial` con remoto local bare real: 1.er commit crea y empuja el tag; 2.º commit con el mismo tag → aviso `(⚠️ Tag not created: ... already exists)`, commit creado, rama verificada en el remoto (`git log main` del remoto), historial conserva la entrada | Ninguna: AUD-005 (`fa19b06`) correcto |

### Limitaciones de la validación automatizada

- **Frontend (JS)**: no existe bundler ni runner de tests (`package.json` sin
  `package-lock.json`, sin Vitest). No se verifica automáticamente el
  `discardApproval()` del modal (botón/X/fondo/ESC) ni el render de las
  estadísticas en el panel de historial. La capa de comandos Tauri que produce
  los datos sí está cubierta.
- **LLM real**: las llamadas al LLM no se prueban (requieren un servidor). El
  modo `ai` del timer solo se ejercita en la rama de descarte (limpieza del
  staging); la decisión `YES/NO` sigue sin cobertura automatizada (requeriría
  un stub HTTP).
- **Reevaluación del cooldown dentro de `run_commit_internal`**: con los
  parámetros actuales (`last_commit_time` inmutable durante la llamada) la
  segunda comprobación no puede rechazar por sí sola; la protección efectiva
  frente a commits solapados la aporta el slot por repositorio (verificado
  automatizadamente).
