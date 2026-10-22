use std::sync::{Arc, Mutex};
use tauri::Manager;
use tauri::{AppHandle, Emitter};
use tokio::time::{interval, Duration};

use crate::config::{
    now_unix, sanitize_timestamp, AppConfig, AppState, CommitHistoryEntry, CommitResult,
    DiffStatsPublic, InFlightMap, LlmProvider, RepoEntry, Result, SmartMode,
};
use crate::git::run_commit_internal;

/// Gate por repositorio del tick del timer (AUD-009 / AUD-008).
/// Un repo se procesa solo si: está habilitado, tiene el timer activo, no tiene
/// una aprobación HITL pendiente y su intervalo ya ha vencido.
pub fn should_process_repo(repo: &RepoEntry, elapsed_minutes: u64) -> bool {
    repo.enabled
        && repo.timer_enabled
        && !repo.pending_approval
        && elapsed_minutes >= repo.interval_minutes
}

#[tauri::command]
pub async fn start_auto_commit(
    state: tauri::State<'_, AppState>,
    app_handle: AppHandle,
) -> Result<()> {
    {
        let mut running = state.timer_running.lock().map_err(|e| e.to_string())?;
        if *running {
            return Err("Timer is already running".into());
        }
        *running = true;
    }

    let timer_arc = Arc::clone(&state.timer_running);
    let config_arc = Arc::clone(&state.config);
    // FIX AUD-008: el mapa de exclusión se captura como Arc (State no es 'static)
    let in_flight_arc = Arc::clone(&state.in_flight);

    tauri::async_runtime::spawn(async move {
        let mut tick = interval(Duration::from_secs(60));
        tick.tick().await;

        loop {
            tick.tick().await;

            let is_running = match timer_arc.lock() {
                Ok(g) => *g,
                Err(_) => break,
            };
            if !is_running {
                break;
            }

            let Some(params) = tick_params_from_config(&config_arc) else {
                continue;
            };

            let _ = timer_tick(&app_handle, &config_arc, &in_flight_arc, params).await;
        }
    });

    Ok(())
}

/// Parámetros de un tick del timer (snapshot de la configuración al inicio del
/// tick). Se encapsulan para poder ejecutar un tick de forma aislada (tests).
pub struct TickParams {
    pub provider: LlmProvider,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub max_tokens: u32,
    pub smart_mode: SmartMode,
    pub smart_threshold_lines: u64,
    pub human_in_the_loop: bool,
    pub repos: Vec<RepoEntry>,
    pub git_token: String,
}

/// Construye los parámetros de un tick a partir de la configuración actual.
/// Devuelve None si la configuración está bloqueada (envenenada).
pub fn tick_params_from_config(config_arc: &Arc<Mutex<AppConfig>>) -> Option<TickParams> {
    let c = config_arc.lock().ok()?;
    Some(TickParams {
        provider: c.provider.clone(),
        base_url: c.llm_base_url.clone(),
        model: c.llm_model_name.clone(),
        api_key: c.llm_api_key.clone(),
        max_tokens: c.max_tokens,
        smart_mode: c.smart_mode.clone(),
        smart_threshold_lines: c.smart_threshold_lines,
        human_in_the_loop: c.human_in_the_loop,
        repos: c.repos.clone(),
        git_token: c.git_token.clone(),
    })
}

/// Ejecuta un tick completo del timer sobre el snapshot de repositorios.
/// Devuelve los resultados del pipeline por repositorio (los eventos, el
/// historial y el foco de ventana se gestionan igual que antes).
pub async fn timer_tick<R: tauri::Runtime>(
    app_handle: &AppHandle<R>,
    config_arc: &Arc<Mutex<AppConfig>>,
    in_flight_arc: &Arc<Mutex<InFlightMap>>,
    params: TickParams,
) -> Vec<CommitResult> {
    let TickParams {
        provider,
        base_url,
        model,
        api_key,
        max_tokens,
        smart_mode,
        smart_threshold_lines: threshold,
        human_in_the_loop: hitl,
        repos,
        git_token,
    } = params;
    let mut results: Vec<CommitResult> = Vec::new();

    let now = now_unix();

    for repo in &repos {
        let safe_last_commit = sanitize_timestamp(repo.last_commit_time);
        let elapsed_minutes = (now.saturating_sub(safe_last_commit)) / 60;

        // FIX AUD-009 / AUD-008: gate único por repo — habilitado, con
        // timer activo, sin aprobación pendiente y con el intervalo
        // vencido. Si hay una aprobación HITL en curso, no se regenera
        // otra PendingCommit ni se vuelve a llamar al LLM.
        if !should_process_repo(repo, elapsed_minutes) {
            continue;
        }

        let path = repo.path.clone();

        // FIX AUD-008: exclusión mutua por repo (timer vs commit manual).
        // Se sostiene durante toda la iteración (evaluación ai + commit)
        // y se libera al terminar la vuelta del for. Si el lock interno
        // está envenenado, saltamos este repo en este tick por seguridad.
        let _repo_slot = match crate::config::acquire_repo_slot_from_map(in_flight_arc, &path).await
        {
            Ok(g) => g,
            Err(_) => continue,
        };

        // FIX (defecto detectado al validar el Sprint 1): `repos` es un
        // snapshot del inicio del tick y puede estar obsoleto (p. ej. un
        // commit manual posterior). Releemos el repo del config DESPUÉS
        // de adquirir el slot: cooldown, last_commit_time y el flag de
        // aprobación pendiente son frescos. Sin esto, el cooldown del
        // timer no era efectivo (usaba un last_commit_time rancio).
        let fresh_repo = {
            let Ok(c) = config_arc.lock() else {
                continue;
            };
            match c.repos.iter().find(|r| r.path == path) {
                Some(r) => r.clone(),
                None => continue,
            }
        };
        if fresh_repo.pending_approval {
            continue;
        }
        let trigger_mode = fresh_repo.trigger_mode.clone();
        // FIX AUD-016: el sanitize se centraliza dentro de run_commit_internal
        // (cubre commit manual y timer); aquí se pasa el valor crudo.
        let safe_last_commit = fresh_repo.last_commit_time;

        // --- NUEVO: AI SMART TRIGGER LOGIC ---
        if trigger_mode == "ai" {
            // FIX AUD-004 (1/3): evaluamos sobre un índice TEMPORAL
            // (GIT_INDEX_FILE) para no contaminar el índice real del
            // usuario cuando el veredicto final sea "aún no".
            let temp_index = std::env::temp_dir().join(format!(
                "auto-commit-index-{}-{}.tmp",
                now_unix(),
                std::process::id()
            ));
            // Copiamos el índice real si existe, para que el diff
            // refleje también lo que el usuario ya tenía staged.
            // (Si .git es un fichero —worktree/submodule— arrancamos
            // de un índice vacío y `add .` lo repuebla.)
            let real_index = std::path::Path::new(&path).join(".git").join("index");
            if let Ok(bytes) = std::fs::read(&real_index) {
                let _ = std::fs::write(&temp_index, &bytes);
            }

            let idx_str = temp_index.to_string_lossy();
            let envs = [("GIT_INDEX_FILE", idx_str.as_ref())];
            let ai_ready = 'ai_eval: {
                // Staging sobre el índice temporal (no el real)
                let staged_out = crate::git::run_git(
                    &path,
                    ["add", "."],
                    &envs,
                    crate::git::GIT_DEFAULT_TIMEOUT,
                )
                .await;
                let staged_ok = staged_out.map(|o| o.status.success()).unwrap_or(false);
                if !staged_ok {
                    break 'ai_eval Err("Failed to stage diff for AI evaluation".to_string());
                }

                let out = match crate::git::run_git(
                    &path,
                    ["diff", "--cached"],
                    &envs,
                    crate::git::GIT_DEFAULT_TIMEOUT,
                )
                .await
                {
                    Ok(o) => o,
                    Err(e) => break 'ai_eval Err(format!("Git diff error: {}", e)),
                };
                let diff_content = String::from_utf8_lossy(&out.stdout).to_string();

                if diff_content.trim().is_empty() {
                    break 'ai_eval Ok(false); // Nada que commitear
                }

                let current_hash = crate::config::calculate_hash(&diff_content);

                // AHORRO DE TOKENS: diff idéntico a la última decisión
                // negativa → saltamos (ver persistencia más abajo)
                if current_hash == fresh_repo.last_checked_diff_hash {
                    break 'ai_eval Ok(false);
                }

                // FIX AUD-004 (2/3): el hash ya NO se persiste antes de
                // la decisión del LLM. Solo se guarda si la respuesta
                // es explícitamente "NO" (ver match de abajo).
                match crate::llm::ask_llm_if_ready(
                    &provider,
                    &base_url,
                    &model,
                    &api_key,
                    max_tokens,
                    &diff_content,
                )
                .await
                {
                    Ok(true) => break 'ai_eval Ok(true),
                    Ok(false) => {
                        // La IA respondió explícitamente que no está listo:
                        // guardamos el hash para no re-evaluar el mismo diff.
                        if let Ok(mut c) = config_arc.lock() {
                            if let Some(r) = c.repos.iter_mut().find(|r| r.id == repo.id) {
                                r.last_checked_diff_hash = current_hash;
                            }
                        }
                        break 'ai_eval Ok(false);
                    }
                    Err(e) => {
                        // FIX AUD-004 (3/3): si el LLM falla NO se persiste
                        // el hash; el próximo tick reintentará la evaluación.
                        // AUD-022: además, un bloqueo por secretos se avisa en
                        // la UI (el hash tampoco se persiste y no se commitea).
                        if e.starts_with(crate::llm::SECRET_GUARD_PREFIX) {
                            if let Some(window) = app_handle.get_webview_window("main") {
                                let _ = window.emit("ai-secret-guard", e.clone());
                            }
                        }
                        break 'ai_eval Err(e);
                    }
                }
            };

            // Limpieza del índice temporal en todos los casos
            let _ = std::fs::remove_file(&temp_index);

            match ai_ready {
                Err(_) => {
                    continue;
                } // fallo de git o del LLM: reintentar
                Ok(false) => {
                    continue;
                } // la IA decidió que aún no está listo
                Ok(true) => {} // listo: continúa el flujo de commit normal
            }
        }
        // --- FIN AI SMART TRIGGER ---

        let push_enabled = fresh_repo.push_enabled;
        let push_remote = fresh_repo.push_remote.clone();
        let push_branch = fresh_repo.push_branch.clone();
        let commit_prefix = fresh_repo.commit_prefix.clone();
        let cooldown = fresh_repo.cooldown_minutes;

        match run_commit_internal(
            &path,
            &provider,
            &base_url,
            &model,
            &api_key,
            max_tokens,
            &smart_mode,
            threshold,
            push_enabled,
            &push_remote,
            &push_branch,
            &commit_prefix,
            cooldown,
            safe_last_commit,
            false,
            hitl,
            &git_token, // FIX 1
        )
        .await
        {
            Ok(r) => {
                results.push(r.clone());
                let is_empty =
                    r.message == "No changes to commit" || r.message.starts_with("Cooldown");

                if !is_empty {
                    if r.pending_approval.is_some() {
                        // FIX AUD-009: marcar "aprobación en curso" para
                        // que el siguiente tick no duplique la llamada
                        // LLM ni sobrescriba el modal.
                        if let Ok(mut c) = config_arc.lock() {
                            crate::config::set_pending_approval(&mut c, &path, true);
                        }
                        if let Some(window) = app_handle.get_webview_window("main") {
                            let _ = window.unminimize();
                            let _ = window.set_focus();
                        }
                    } else {
                        let stats = r.diff_stats.clone().unwrap_or(DiffStatsPublic {
                            files_changed: 0,
                            insertions: 0,
                            deletions: 0,
                            estimated_tokens: 0,
                        });
                        let entry = CommitHistoryEntry {
                            timestamp: now_unix(),
                            repo_path: path.clone(),
                            message: r.message.clone(),
                            used_llm: r.used_llm,
                            files_changed: stats.files_changed,
                            insertions: stats.insertions,
                            deletions: stats.deletions,
                            estimated_tokens: stats.estimated_tokens,
                        };
                        // FIX AUD-007: la mutación va bajo lock (igual que
                        // antes) y el snapshot capturado en ese mismo lock se
                        // persiste FUERA del worker async y del lock de
                        // config (spawn_blocking + lock de persistencia).
                        // NOTA: si falla el lock no hay snapshot ni persist
                        // (igual que antes con push_history).
                        let snapshot = {
                            if let Ok(mut c) = config_arc.lock() {
                                if let Some(re) = c.repos.iter_mut().find(|re| re.path == path) {
                                    re.last_commit_time = now_unix();
                                }
                                crate::config::apply_history_entry(&mut c, entry);
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(snapshot) = snapshot {
                            let _ = crate::config::persist_snapshot_async(snapshot).await;
                        }
                    }
                    let _ = app_handle.emit("commit-status", &r);
                }
            }
            Err(e) => {
                let _ = app_handle.emit("commit-error", &e);
            }
        }
    }
    results
}

#[tauri::command]
pub async fn stop_auto_commit(state: tauri::State<'_, AppState>) -> Result<()> {
    *state.timer_running.lock().map_err(|e| e.to_string())? = false;
    Ok(())
}
