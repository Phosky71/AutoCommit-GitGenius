use tauri::State;

use crate::config::{
    get_config_path, now_unix, AppConfig, AppState, CommitHistoryEntry, CommitResult,
    DiffStatsPublic, LlmProvider, RepoEntry, Result, SmartMode, MAX_MAX_TOKENS, MIN_MAX_TOKENS,
};
use crate::git::{
    analyze_diff, run_commit_internal, run_git, GIT_DEFAULT_TIMEOUT, GIT_PUSH_TIMEOUT,
};
use crate::llm::call_llm;

#[tauri::command]
pub async fn run_commit(path: String, state: State<'_, AppState>) -> Result<CommitResult> {
    // FIX AUD-008: exclusión mutua por repo — si el timer ya está operando este
    // repositorio, esta llamada manual espera; y viceversa.
    let _repo_slot = state.acquire_repo_slot(&path).await?;

    let (
        provider,
        base_url,
        model,
        api_key,
        smart_mode,
        threshold,
        hitl,
        push_enabled,
        push_remote,
        push_branch,
        commit_prefix,
        cooldown,
        last_commit,
        git_token, // FIX 1
        max_tokens,
    ) = {
        let c = state.config.lock().map_err(|e| e.to_string())?;
        let repo = c.repos.iter().find(|r| r.path == path);
        (
            c.provider.clone(),
            c.llm_base_url.clone(),
            c.llm_model_name.clone(),
            c.llm_api_key.clone(),
            c.smart_mode.clone(),
            c.smart_threshold_lines,
            c.human_in_the_loop,
            repo.map(|r| r.push_enabled).unwrap_or(c.push_enabled),
            repo.map(|r| r.push_remote.clone())
                .unwrap_or(c.push_remote.clone()),
            repo.map(|r| r.push_branch.clone())
                .unwrap_or(c.push_branch.clone()),
            repo.map(|r| r.commit_prefix.clone())
                .unwrap_or(c.commit_prefix.clone()),
            repo.map(|r| r.cooldown_minutes)
                .unwrap_or(c.cooldown_minutes),
            repo.map(|r| r.last_commit_time)
                .unwrap_or(c.last_successful_commit),
            c.git_token.clone(),
            c.max_tokens,
        )
    };

    let result = run_commit_internal(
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
        last_commit,
        false,
        hitl,
        &git_token,
    )
    .await?;

    if result.pending_approval.is_none()
        && result.message != "No changes to commit"
        && !result.message.starts_with("Cooldown")
    {
        let stats = result.diff_stats.clone().unwrap_or(DiffStatsPublic {
            files_changed: 0,
            insertions: 0,
            deletions: 0,
            estimated_tokens: 0,
        });
        let entry = CommitHistoryEntry {
            timestamp: now_unix(),
            repo_path: path.clone(),
            message: result.message.clone(),
            used_llm: result.used_llm,
            files_changed: stats.files_changed,
            insertions: stats.insertions,
            deletions: stats.deletions,
            estimated_tokens: stats.estimated_tokens,
        };
        // FIX AUD-007: mutación bajo lock y snapshot; la escritura en disco
        // corre en el pool de bloqueo con el lock YA soltado (clippy no
        // permite await con el guard vivo y no cambia la semántica de
        // AUD-008/009: la mutación sigue atómica bajo lock).
        let snapshot = {
            let mut c = state.config.lock().map_err(|e| e.to_string())?;
            if let Some(r) = c.repos.iter_mut().find(|r| r.path == path) {
                r.last_commit_time = now_unix();
            }
            crate::config::apply_history_entry(&mut c, entry);
            c.clone()
        };
        crate::config::persist_snapshot_async(snapshot).await?;
    }
    Ok(result)
}

#[tauri::command]
pub async fn confirm_commit(
    path: String,
    message: String,
    push_enabled: bool,
    used_llm: bool,
    tag: Option<String>,
    state: State<'_, AppState>,
) -> Result<CommitResult> {
    // FIX AUD-009: el pendiente se está resolviendo (vía modal). Liberamos el
    // repo de forma incondicional ANTES de ejecutar: si el commit falla, el
    // siguiente ciclo del timer podrá re-emitir una nueva petición.
    // FIX AUD-007: la mutación va bajo lock y el snapshot se persiste con el
    // lock ya soltado (spawn_blocking), sin cambiar el orden de AUD-008/009.
    let snapshot_aud009 = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        crate::config::set_pending_approval(&mut c, &path, false);
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot_aud009).await?;

    let (push_remote, push_branch, git_token) = {
        let c = state.config.lock().map_err(|e| e.to_string())?;
        let repo = c.repos.iter().find(|r| r.path == path);
        (
            repo.map(|r| r.push_remote.clone())
                .unwrap_or(c.push_remote.clone()),
            repo.map(|r| r.push_branch.clone())
                .unwrap_or(c.push_branch.clone()),
            c.git_token.clone(),
        )
    };

    // EL NUEVO BLOQUEO: Si quiere hacer push pero no hay token, cortamos la ejecución.
    if push_enabled && git_token.trim().is_empty() {
        return Err(
            "Git Token is required for pushing. Please add it in Settings, or disable Push."
                .to_string(),
        );
    }

    let add_out = run_git(&path, ["add", "."], &[], GIT_DEFAULT_TIMEOUT)
        .await
        .map_err(|e| format!("Git add error: {}", e))?;
    if !add_out.status.success() {
        return Err(format!(
            "Git add failed: {}",
            crate::git::stderr_resumen(&add_out, &git_token)
        ));
    }

    let diff_check_out = run_git(
        &path,
        ["diff", "--cached", "--quiet"],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
    .map_err(|e| format!("Git diff check error: {}", e))?;
    if diff_check_out.status.success() {
        return Err("No staged changes to commit".to_string());
    }

    // FIX AUD-015: capturar stats reales ANTES de crear el commit. El numstat
    // se parsea por tabulador (parse_numstat) y los tokens se estiman con la
    // misma heurística aproximada que usa analyze_diff (~4 bytes/token).
    let numstat_out = run_git(
        &path,
        ["diff", "--cached", "--numstat"],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
    .map_err(|e| format!("Git numstat error: {}", e))?;
    let (numstat_files, insertions, deletions) =
        parse_numstat(&String::from_utf8_lossy(&numstat_out.stdout));
    let estimated_tokens = (insertions + deletions) * 8;

    // Commit
    let commit_out = run_git(&path, ["commit", "-m", &message], &[], GIT_DEFAULT_TIMEOUT)
        .await
        .map_err(|e| format!("Git commit error: {}", e))?;
    if !commit_out.status.success() {
        return Err(format!(
            "Git commit failed: {}",
            crate::git::stderr_resumen(&commit_out, &git_token)
        ));
    }

    // Tag — FIX AUD-005: best-effort. El commit YA existe; un tag inválido o
    // duplicado ("already exists") no debe abortar el push ni el historial.
    // Se consigue la razón (stderr) y se añade un aviso al final del mensaje.
    let mut tag_created = false;
    let mut final_message = message.clone();
    if let Some(t) = &tag {
        // FIX AUD-012: nombre de tag inválido no llega a git (un "-f" ya no
        // puede interpretarse como flag; además del `--` del comando)
        if !crate::git::is_valid_ref_name(t) {
            final_message = format!("{} (⚠️ Tag not created: invalid tag name)", final_message);
        } else {
            match run_git(&path, ["tag", "--", t], &[], GIT_DEFAULT_TIMEOUT).await {
                Ok(out) if out.status.success() => tag_created = true,
                Ok(out) => {
                    let reason = crate::git::stderr_resumen(&out, &git_token);
                    let reason = if reason.is_empty() {
                        format!("git tag failed (exit code {:?})", out.status.code())
                    } else {
                        reason
                    };
                    final_message = format!("{} (⚠️ Tag not created: {})", final_message, reason);
                }
                Err(e) => {
                    final_message = format!("{} (⚠️ Tag not created: {})", final_message, e);
                }
            }
        }
    }

    // Push (Con el Token obligatorio inyectado)
    if push_enabled {
        // FIX AUD-012: nombres de remote/rama inválidos (config.json editable a
        // mano) no llegan a git; los mensajes ya validados en la UI pasan igual
        if !crate::git::is_valid_ref_name(&push_remote)
            || !crate::git::is_valid_ref_name(&push_branch)
        {
            final_message = format!(
                "{} (⚠️ Push skipped: invalid remote or branch name)",
                final_message
            );
        } else if !crate::git::current_branch_name(&path)
            .await
            .map(|b| b == push_branch)
            .unwrap_or(false)
        {
            // AUD-035: nunca empujar una rama distinta de la configurada.
            let actual = crate::git::current_branch_name(&path)
                .await
                .unwrap_or_else(|_| "(unknown)".to_string());
            // El commit y el tag local ya existen (el tag se crea más arriba);
            // solo se omite el push de rama y de tag.
            final_message = format!(
                "{} (⚠️ Push skipped (branch and tag): current branch '{}' does not match configured push branch '{}')",
                final_message, actual, push_branch
            );
        } else if !crate::git::supports_git_config_env().await {
            final_message = format!(
                "{} (⚠️ Push failed: Git >= 2.31 is required for secure credential passing)",
                final_message
            );
        } else {
            let mut remote_url = push_remote.clone();
            let remote_args = vec!["remote", "get-url", "--", &push_remote];
            if let Ok(out) = run_git(&path, remote_args, &[], GIT_DEFAULT_TIMEOUT).await {
                let url = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !url.is_empty() {
                    remote_url = url;
                }
            }

            if crate::git::remote_url_has_embedded_credentials(&remote_url) {
                // La app no usa la URL en argv/logs, pero `git push <nombre>`
                // sigue leyendo `.git/config`: el token embebido NO se ignora.
                final_message = format!(
                    "{} (⚠️ Remote URL has embedded credentials; they are NOT ignored: the app keeps them out of argv/logs, but git can still use the credentials stored in .git/config on push. Run `git remote set-url <remote> https://host/path.git` and revoke the old token.)",
                    final_message
                );
            }

            // Hacemos el push de la rama por NOMBRE de remoto; la URL resuelta
            // solo se usa para calcular el ámbito saneado del header. (FIX AUD-012:
            // `--` antes del nombre)
            let branch_args = crate::git::push_args(&push_remote, &push_branch);

            let prev_count = match crate::git::parse_git_config_count() {
                Ok(n) => n,
                Err(msg) => {
                    final_message = format!("{} (Push failed: {})", final_message, msg);
                    return Ok(CommitResult {
                        repo_path: path.clone(),
                        message: final_message,
                        used_llm,
                        diff_stats: None,
                        pending_approval: None,
                    });
                }
            };
            let mut prev_entries = Vec::new();
            for i in 0..prev_count {
                if let (Ok(kv), Ok(vv)) = (
                    std::env::var(format!("GIT_CONFIG_KEY_{}", i)),
                    std::env::var(format!("GIT_CONFIG_VALUE_{}", i)),
                ) {
                    prev_entries.push((format!("GIT_CONFIG_KEY_{}", i), kv));
                    prev_entries.push((format!("GIT_CONFIG_VALUE_{}", i), vv));
                }
            }
            let mut auth_error: Option<String> = None;
            let envs = match crate::git::authenticated_git_env(
                prev_count,
                &prev_entries,
                &remote_url,
                &git_token,
            ) {
                Ok(e) => e,
                Err(msg) => {
                    auth_error = Some(msg);
                    Vec::new()
                }
            };
            if let Some(msg) = auth_error {
                final_message = format!("{} (⚠️ Push failed: {msg})", final_message);
                return Ok(CommitResult {
                    repo_path: path.clone(),
                    message: final_message,
                    used_llm,
                    diff_stats: None,
                    pending_approval: None,
                });
            }
            let env_refs: Vec<(&str, &str)> =
                envs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            let push_out = run_git(&path, &branch_args, &env_refs, GIT_PUSH_TIMEOUT)
                .await
                .map_err(|e| format!("Git push error: {}", e))?;

            if !push_out.status.success() {
                // FIX AUD-018: la causa real del push, redactada ANTES de
                // truncar para que el token/URL nunca se publique.
                let causa = crate::git::stderr_resumen(&push_out, &git_token);
                let causa = if causa.is_empty() {
                    format!("git push failed (exit code {:?})", push_out.status.code())
                } else {
                    causa
                };
                final_message = format!("{} (⚠️ Push failed: {causa})", final_message);
            } else if tag_created {
                // FIX AUD-005: solo se intenta el push del tag si su creación
                // funcionó (la rama ya se pudo empujar)
                if let Some(t) = &tag {
                    let tag_args = crate::git::push_args(&push_remote, t);

                    let env_refs: Vec<(&str, &str)> =
                        envs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                    let push_tag_out = run_git(&path, &tag_args, &env_refs, GIT_PUSH_TIMEOUT)
                        .await
                        .map_err(|e| format!("Git push tag error: {}", e))?;

                    if !push_tag_out.status.success() {
                        let causa = crate::git::stderr_resumen(&push_tag_out, &git_token);
                        let causa = if causa.is_empty() {
                            format!(
                                "git push tag failed (exit code {:?})",
                                push_tag_out.status.code()
                            )
                        } else {
                            causa
                        };
                        final_message = format!("{} (⚠️ Tag push failed: {causa})", final_message);
                    }
                }
            }
        }
    }

    let entry = CommitHistoryEntry {
        timestamp: now_unix(),
        repo_path: path.clone(),
        message: final_message.clone(),
        used_llm,
        // FIX AUD-015: stats reales del diff staged en el momento del commit
        files_changed: numstat_files,
        insertions,
        deletions,
        estimated_tokens,
    };

    // FIX AUD-007: mutación bajo lock + snapshot; escritura en el pool de
    // bloqueo con el lock ya soltado (semántica AUD-008/009 intacta).
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        if let Some(r) = c.repos.iter_mut().find(|r| r.path == path) {
            r.last_commit_time = now_unix();
        }
        crate::config::apply_history_entry(&mut c, entry);
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;

    Ok(CommitResult {
        repo_path: path.clone(),
        message: final_message,
        // FIX AUD-015: devolver el used_llm real (proviene del PendingCommit
        // que generó el mensaje), no false fijo
        used_llm,
        diff_stats: None,
        pending_approval: None,
    })
}

// FIX AUD-009: descartar el modal de aprobación (Discard/Escape/click fuera)
// libera el repo para que el timer pueda volver a evaluarlo. En modo `ai`, el
// staging lo generó el propio flujo del timer, así que garantizamos que no
// queda nada staged al descartar.
#[tauri::command]
pub async fn cancel_pending(path: String, state: State<'_, AppState>) -> Result<()> {
    // FIX AUD-007: mutación bajo lock; persistencia en el pool de bloqueo con
    // el lock ya soltado (drop explícito antes del await).
    let trigger_mode = {
        let (trigger_mode, snapshot) = {
            let mut c = state.config.lock().map_err(|e| e.to_string())?;
            let mut trigger_mode = String::new();
            if let Some(r) = c.repos.iter_mut().find(|r| r.path == path) {
                trigger_mode = r.trigger_mode.clone();
            }
            crate::config::set_pending_approval(&mut c, &path, false);
            (trigger_mode, c.clone())
        };
        crate::config::persist_snapshot_async(snapshot).await?;
        trigger_mode
    };

    if trigger_mode == "ai" {
        // `git reset` (mixed): deshace el stage sin borrar cambios del working tree
        let _ = run_git(&path, ["reset"], &[], GIT_DEFAULT_TIMEOUT).await;
    }

    Ok(())
}

#[tauri::command]
pub async fn dry_run_commit(path: String, state: State<'_, AppState>) -> Result<CommitResult> {
    let (provider, base_url, model, api_key, max_tokens, smart_mode, threshold, commit_prefix) = {
        let c = state.config.lock().map_err(|e| e.to_string())?;
        let repo_prefix = c
            .repos
            .iter()
            .find(|r| r.path == path)
            .map(|r| r.commit_prefix.clone())
            .unwrap_or_else(|| c.commit_prefix.clone());
        (
            c.provider.clone(),
            c.llm_base_url.clone(),
            c.llm_model_name.clone(),
            c.llm_api_key.clone(),
            c.max_tokens,
            c.smart_mode.clone(),
            c.smart_threshold_lines,
            repo_prefix,
        )
    };
    run_commit_internal(
        &path,
        &provider,
        &base_url,
        &model,
        &api_key,
        max_tokens,
        &smart_mode,
        threshold,
        false,
        "origin",
        "main",
        &commit_prefix,
        0,
        0,
        true,
        false,
        "",
    )
    .await
}

/// FIX AUD-010: guarda SOLO los campos de ajustes generales enviados desde la
/// UI, bajo un único lock. Nunca toca `repos` (estado gestionado por el timer:
/// `last_commit_time`, `last_checked_diff_hash`, `pending_approval`) ni
/// `commit_history` ni `last_successful_commit`, por lo que guardar ajustes
/// desde la ventana de Settings ya no puede revertir el trabajo del timer.
/// Un argumento `None` conserva el valor actual.
/// AUD-024: API key y git_token se guardan en el llavero del SO; en config.json
/// se guardan placeholders vacíos.
#[tauri::command]
#[allow(clippy::too_many_arguments)] // firma plana exigida por los args de invoke de Tauri
pub async fn save_settings(
    provider: Option<LlmProvider>,
    llm_base_url: Option<String>,
    llm_model_name: Option<String>,
    llm_api_key: Option<String>,
    max_tokens: Option<u32>,
    smart_mode: Option<SmartMode>,
    smart_threshold_lines: Option<u64>,
    human_in_the_loop: Option<bool>,
    git_token: Option<String>,
    theme: Option<String>,
    state: State<'_, AppState>,
) -> Result<()> {
    if let Some(v) = max_tokens {
        if !(MIN_MAX_TOKENS..=MAX_MAX_TOKENS).contains(&v) {
            return Err(format!(
                "max_tokens must be between {MIN_MAX_TOKENS} and {MAX_MAX_TOKENS}"
            ));
        }
    }

    // AUD-024: guardar secretos en llavero inmediatamente si se proporcionan
    if let Some(ref key) = llm_api_key {
        crate::config::keyring_set_api_key(key)?;
    }
    if let Some(ref token) = git_token {
        crate::config::keyring_set_git_token(token)?;
    }

    // FIX AUD-007: mutaciones en bloque bajo lock; escritura fuera del
    // worker async (lock soltado antes del await).
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        if let Some(v) = provider {
            c.provider = v;
        }
        if let Some(v) = llm_base_url {
            c.llm_base_url = v;
        }
        if let Some(v) = llm_model_name {
            c.llm_model_name = v;
        }
        // AUD-024: no guardar la API key en config.json (se queda en llavero)
        // El campo en memoria se actualiza para uso inmediato, pero se persiste vacío
        if llm_api_key.is_some() {
            c.llm_api_key.clear();
        }
        if let Some(v) = max_tokens {
            c.max_tokens = v;
        }
        if let Some(v) = smart_mode {
            c.smart_mode = v;
        }
        if let Some(v) = smart_threshold_lines {
            c.smart_threshold_lines = v;
        }
        if let Some(v) = human_in_the_loop {
            c.human_in_the_loop = v;
        }
        // AUD-024: no guardar el git_token en config.json (se queda en llavero)
        if git_token.is_some() {
            c.git_token.clear();
        }
        if let Some(v) = theme {
            c.theme = v;
        }
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

/// Deprecado en favor de `save_settings`: sobrescribe el `AppConfig` íntegro
/// con el snapshot que envíe el frontend, incluyendo `repos` (estado gestionado
/// por el timer). Conservado por retrocompatibilidad con clientes antiguos.
#[deprecated(
    note = "use save_settings: save_config overwrites the whole AppConfig, including timer-managed repo state"
)]
#[tauri::command]
pub async fn save_config(config: AppConfig, state: State<'_, AppState>) -> Result<()> {
    if !(MIN_MAX_TOKENS..=MAX_MAX_TOKENS).contains(&config.max_tokens) {
        return Err(format!(
            "max_tokens must be between {MIN_MAX_TOKENS} and {MAX_MAX_TOKENS}"
        ));
    }
    // FIX AUD-007: mismo patrón snapshot + spawn_blocking que save_settings.
    let snapshot = {
        let mut app_config = state.config.lock().map_err(|e| e.to_string())?;
        let history = app_config.commit_history.clone();
        let last = app_config.last_successful_commit;
        *app_config = config;
        app_config.commit_history = history;
        app_config.last_successful_commit = last;
        app_config.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

#[tauri::command]
pub async fn get_config(state: State<'_, AppState>) -> Result<AppConfig> {
    Ok(state.config.lock().map_err(|e| e.to_string())?.clone())
}

#[tauri::command]
pub async fn load_config_from_file(state: State<'_, AppState>) -> Result<AppConfig> {
    let config_path = get_config_path()?;
    // FIX AUD-007: la lectura del fichero (bloqueante) sale al pool de
    // bloqueo; el parseo es puro y el lock solo asigna el estado en memoria.
    let mut config: AppConfig = if config_path.exists() {
        let content = tokio::task::spawn_blocking(move || std::fs::read_to_string(&config_path))
            .await
            .map_err(|e| format!("read join error: {e}"))?
            .map_err(|e| format!("Read error: {e}"))?;
        serde_json::from_str(&content).map_err(|e| format!("Config parse error: {e}"))?
    } else {
        AppConfig::default()
    };
    // AUD-021: un config.json editado a mano no puede dejar el límite fuera
    // del rango soportado por los proveedores.
    config.max_tokens = config.max_tokens.clamp(MIN_MAX_TOKENS, MAX_MAX_TOKENS);
    
    // AUD-024: migrar secretos al llavero si existen en texto plano,
    // y cargar desde llavero los que falten.
    let (_migrated_api, _migrated_token, warning) = crate::config::migrate_secrets_to_keyring(&mut config);
    crate::config::load_secrets_from_keyring(&mut config);
    
    *state.config.lock().map_err(|e| e.to_string())? = config.clone();
    
    // Devolver warning si hubo fallo de keyring (para que la UI pueda avisar)
    if let Some(w) = warning {
        // No fallar, solo avisar: el config se guarda con placeholders vacíos
        eprintln!("Keyring warning: {w}");
    }
    Ok(config)
}

#[tauri::command]
pub async fn get_provider_defaults(provider: LlmProvider) -> Result<(String, String)> {
    Ok((
        provider.default_base_url().to_string(),
        provider.default_model().to_string(),
    ))
}

#[tauri::command]
pub async fn validate_repo_path(path: String) -> Result<bool> {
    // AUD-030: un worktree/submódulo usa `.git` como ARCHIVO con `gitdir:`;
    // un repo bare no tiene `.git`. Ambos son repositorios git válidos.
    let p = std::path::Path::new(&path);
    if !p.is_dir() {
        return Ok(false);
    }
    let dot_git = p.join(".git");
    if dot_git.is_dir() || dot_git.is_file() {
        return Ok(true);
    }
    Ok(p.join("HEAD").is_file() && p.join("objects").is_dir() && p.join("refs").is_dir())
}

#[tauri::command]
pub async fn get_current_branch(path: String) -> Result<String> {
    let out = run_git(
        &path,
        ["rev-parse", "--abbrev-ref", "HEAD"],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
    .map_err(|e| format!("Git branch error: {}", e))?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// AUD-033: oculta únicamente la línea simbólica `<remoto>/HEAD [-> ...]`;
/// una rama real como `origin/fix/HEAD-detection` debe seguir visible.
fn es_head_simbolico_remoto(linea: &str) -> bool {
    let mut partes = linea.split_whitespace();
    let Some(nombre) = partes.next() else {
        return false;
    };
    if !nombre.ends_with("/HEAD") {
        return false;
    }
    matches!(partes.next(), None | Some("->"))
}

#[tauri::command]
pub async fn list_remote_branches(path: String) -> Result<Vec<String>> {
    let out = run_git(&path, ["branch", "-r"], &[], GIT_DEFAULT_TIMEOUT)
        .await
        .map_err(|e| format!("Git remote branch error: {}", e))?;
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !es_head_simbolico_remoto(l))
        .collect())
}

#[tauri::command]
pub async fn get_diff_preview(path: String, state: State<'_, AppState>) -> Result<DiffStatsPublic> {
    let threshold = state
        .config
        .lock()
        .map_err(|e| e.to_string())?
        .smart_threshold_lines;

    let has_head = run_git(
        &path,
        ["rev-parse", "--verify", "HEAD"],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
    .map(|o| o.status.success())
    .unwrap_or(false);

    let args = if has_head {
        vec!["diff", "HEAD"]
    } else {
        vec!["diff"]
    };

    let out = run_git(&path, &args, &[], GIT_DEFAULT_TIMEOUT)
        .await
        .map_err(|e| format!("Git diff error: {}", e))?;

    let diff_str = String::from_utf8_lossy(&out.stdout);

    let stats = analyze_diff(&diff_str, threshold);
    Ok(DiffStatsPublic {
        files_changed: stats.files_changed,
        insertions: stats.insertions,
        deletions: stats.deletions,
        estimated_tokens: stats.estimated_tokens,
    })
}

/// AUD-031: UI y CSV deben compartir exactamente el mismo orden (más reciente
/// primero), sin depender del orden de inserción del historial persistido.
fn ordenar_historial_desc(historial: &mut [CommitHistoryEntry]) {
    historial.sort_by_key(|a| std::cmp::Reverse(a.timestamp));
}

#[tauri::command]
pub async fn get_commit_history(state: State<'_, AppState>) -> Result<Vec<CommitHistoryEntry>> {
    let mut h = state
        .config
        .lock()
        .map_err(|e| e.to_string())?
        .commit_history
        .clone();
    ordenar_historial_desc(&mut h);
    Ok(h)
}

#[tauri::command]
pub async fn export_history_csv(state: State<'_, AppState>) -> Result<String> {
    let c = state.config.lock().map_err(|e| e.to_string())?;
    let mut historial = c.commit_history.clone();
    ordenar_historial_desc(&mut historial);
    let mut csv = "timestamp,repo,message,used_llm,files_changed,insertions,deletions,est_tokens\n"
        .to_string();
    for e in &historial {
        // FIX AUD-019: todas las celdas de texto con citado completo
        // (comillas dobladas, saltos de línea preservados) y neutralización
        // de prefijos de fórmula; los campos numéricos/bool van sin citar.
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{}\n",
            e.timestamp,
            csv_cell(&e.repo_path),
            csv_cell(&e.message),
            e.used_llm,
            e.files_changed,
            e.insertions,
            e.deletions,
            e.estimated_tokens,
        ));
    }
    Ok(csv)
}

#[tauri::command]
pub async fn clear_commit_history(state: State<'_, AppState>) -> Result<()> {
    // FIX AUD-007: snapshot + spawn_blocking (lock soltado antes del await)
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        c.commit_history.clear();
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

#[tauri::command]
pub async fn add_repo(repo: RepoEntry, state: State<'_, AppState>) -> Result<()> {
    // FIX AUD-012: remoto y rama se pasan a `git push`; se validan al guardar
    // (la UI ya valida, pero el config.json es editable a mano)
    validar_nombres_ref_del_repo(&repo)?;
    // FIX AUD-007: snapshot + spawn_blocking
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        c.repos.push(repo);
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

/// FIX AUD-012: validación común de push_remote/push_branch (difieren solo en
/// el mensaje; usa las mismas reglas que la UI).
fn validar_nombres_ref_del_repo(repo: &RepoEntry) -> Result<()> {
    if !crate::git::is_valid_ref_name(&repo.push_remote)
        || !crate::git::is_valid_ref_name(&repo.push_branch)
    {
        return Err("Invalid git remote or branch name: a ref cannot be empty, start with '-', contain spaces, \"..\" or characters like ~ ^ ? * [ \\ : .".to_string());
    }
    Ok(())
}

#[tauri::command]
pub async fn remove_repo(id: String, state: State<'_, AppState>) -> Result<()> {
    // FIX AUD-007: snapshot + spawn_blocking
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        c.repos.retain(|r| r.id != id);
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

#[tauri::command]
pub async fn update_repo(repo: RepoEntry, state: State<'_, AppState>) -> Result<()> {
    // FIX AUD-012: misma validación que en add_repo
    validar_nombres_ref_del_repo(&repo)?;
    // FIX AUD-007: snapshot + spawn_blocking
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;
        if let Some(r) = c.repos.iter_mut().find(|r| r.id == repo.id) {
            let old_time = r.last_commit_time;
            // FIX AUD-003: el estado de runtime (timer y pin) no debe pisarse desde la edición
            let old_timer_enabled = r.timer_enabled;
            let old_pinned = r.pinned;
            // FIX AUD-009: el flag de aprobación pendiente es estado runtime del
            // timer/HITL; el panel de repos nunca lo debe modificar
            let old_pending_approval = r.pending_approval;
            *r = repo;
            r.last_commit_time = old_time;
            r.timer_enabled = old_timer_enabled;
            r.pinned = old_pinned;
            r.pending_approval = old_pending_approval;
        }
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

#[tauri::command]
pub async fn get_repos(state: State<'_, AppState>) -> Result<Vec<RepoEntry>> {
    Ok(state
        .config
        .lock()
        .map_err(|e| e.to_string())?
        .repos
        .clone())
}

#[tauri::command]
pub async fn select_directory(app_handle: tauri::AppHandle) -> Result<String> {
    use tauri_plugin_dialog::DialogExt;
    // FIX AUD-007: el dialog bloqueante corre en el pool de bloqueo para no
    // congelar el runtime de Tokio (blocking_pick_folder es sync y estaba
    // llamándose dentro de un comando async).
    let path = tokio::task::spawn_blocking(move || {
        app_handle
            .dialog()
            .file()
            .set_title("Selecciona el repositorio Git")
            .blocking_pick_folder()
    })
    .await
    .map_err(|e| format!("dialog join error: {}", e))?;

    match path {
        Some(p) => p
            .into_path()
            .map(|pb| pb.to_string_lossy().replace('\\', "/"))
            .map_err(|e| format!("Invalid path: {}", e)),
        None => Err("No folder selected".to_string()),
    }
}

#[tauri::command]
pub async fn test_connection(
    provider: LlmProvider,
    base_url: String,
    model: String,
    api_key: String,
) -> Result<String> {
    call_llm(
        &provider,
        &base_url,
        &model,
        &api_key,
        512,
        "Reply with exactly the word 'Connected'.",
    )
    .await
    .map(|_| "Connection successful!".to_string())
}

#[tauri::command]
pub async fn open_url(url: String) -> crate::config::Result<()> {
    // FIX AUD-023: el comando recibe cualquier string del frontend y en
    // Windows se ejecuta vía rundll32 (FileProtocolHandler ≈ ShellExecute),
    // capaz de invocar handlers arbitrarios del SO (file:, ms-msdt:;
    // search-ms:, …, data:, javascript: en combinación con XSS — AUD-011).
    // Allowlist estricta: solo http(s).
    if !is_safe_open_url(&url) {
        return Err("open_url only accepts http:// and https:// URLs".into());
    }

    // AUD-007: migración a tokio::process para no bloquear el runtime async.
    // spawn desprendido (detached) para que no espere a que el navegador cierre.
    #[cfg(target_os = "windows")]
    {
        let _ = tokio::process::Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", &url])
            .spawn();
    }

    #[cfg(target_os = "macos")]
    {
        let _ = tokio::process::Command::new("open").arg(&url).spawn();
    }

    #[cfg(target_os = "linux")]
    {
        let _ = tokio::process::Command::new("xdg-open").arg(&url).spawn();
    }

    Ok(())
}

#[tauri::command]
pub async fn reorder_repos(repo_ids: Vec<String>, state: State<'_, AppState>) -> Result<()> {
    // FIX AUD-007: snapshot + spawn_blocking
    let snapshot = {
        let mut c = state.config.lock().map_err(|e| e.to_string())?;

        // Ordenamos el vector basándonos en el índice en el que aparecen los IDs en el frontend
        c.repos.sort_by_cached_key(|r| {
            repo_ids
                .iter()
                .position(|id| id == &r.id)
                .unwrap_or(usize::MAX)
        });
        c.clone()
    };
    crate::config::persist_snapshot_async(snapshot).await?;
    Ok(())
}

// FIX AUD-015: parseo puro de `git diff --cached --numstat`.
// Formato por línea: "<insertions>\t<deletions>\t<path>" donde binarios usan
// '-' en ambos campos, y renombrados llegan como "old => new" (o con llaves
// en paths parciales) solo en la 3.ª columna. Líneas vacías se ignoran.
pub fn parse_numstat(output: &str) -> (usize, usize, usize) {
    let mut files_changed = 0usize;
    let mut insertions = 0usize;
    let mut deletions = 0usize;

    for line in output.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.split('\t');
        let (Some(ins), Some(del), Some(_path)) = (parts.next(), parts.next(), parts.next()) else {
            continue; // línea sin las 3 columnas: ignorar
        };

        files_changed += 1;
        // '-' (binario) o cualquier no-numérico cuenta como 0 líneas
        insertions += ins.trim().parse::<usize>().unwrap_or(0);
        deletions += del.trim().parse::<usize>().unwrap_or(0);
    }

    (files_changed, insertions, deletions)
}

#[cfg(test)]
mod tests {
    use super::parse_numstat;

    #[test]
    fn normal_lines_add_up() {
        let out = "10\t3\tsrc/app.rs\n2\t0\tREADME.md\n";
        assert_eq!(parse_numstat(out), (2, 12, 3));
    }

    #[test]
    fn binary_files_are_counted_but_not_as_lines() {
        // '-' en numstat = binario (caso de TEST-PLAN); cuenta 1 archivo, 0 líneas
        let out = "-\t-\tlogo.png\n5\t1\tmain.rs\n";
        assert_eq!(parse_numstat(out), (2, 5, 1));
    }

    #[test]
    fn renamed_files_count_as_one_file() {
        // renombrado con flecha y con llaves: solo cambia la 3.ª columna
        let out = "9\t2\tsrc/old.rs => src/new.rs\n1\t1\t{a/sub => b/sub}/shared.rs\n";
        assert_eq!(parse_numstat(out), (2, 10, 3));
    }

    #[test]
    fn empty_and_malformed_lines_are_ignored() {
        // líneas con menos de 3 campos separados por tab se ignoran por completo
        let out = "\n   \ngarbage-no-tabs\n7\t2\n3\t4\tvalid.rs\n";
        assert_eq!(parse_numstat(out), (1, 3, 4));
    }

    #[test]
    fn empty_output_returns_zeros() {
        assert_eq!(parse_numstat(""), (0, 0, 0));
    }
}

// FIX AUD-019: celda CSV segura para export_history_csv.
/// - TODA celda de texto va entre comillas (RFC 4180): las comas y los saltos
///   de línea se conservan intactos dentro de las comillas (antes las comas
///   del repo_path se sustituían por ';' --- alterar datos --- y un salto de
///   línea rompía la fila).
/// - Las comillas internas se duplican (`"` -> `""`).
/// - Protección contra inyección de fórmulas (Excel/Sheets): si el primer
///   carácter no blanco es `=`, `+`, `-` o `@`, o si la celda empieza por tab
///   (`0x09`) o CR (`0x0D`), se añade prefijo `'` (dentro de las comillas; la
///   celda queda como texto inerte).
pub fn csv_cell(content: &str) -> String {
    let primer_no_blanco = content.chars().find(|c| !c.is_whitespace());
    let protegida = if matches!(primer_no_blanco, Some('=' | '+' | '-' | '@'))
        || content.starts_with('\t')
        || content.starts_with('\r')
    {
        format!("'{content}")
    } else {
        content.to_string()
    };
    format!("\"{}\"", protegida.replace('"', "\"\""))
}

#[cfg(test)]
mod tests_csv_cell {
    use super::csv_cell;

    #[test]
    fn la_coma_se_conserva_entre_comillas() {
        // AUD-019: antes se sustituía por ';' (dato alterado)
        assert_eq!(csv_cell("C:/mi,repo"), "\"C:/mi,repo\"");
    }

    #[test]
    fn las_comillas_internas_se_duplican() {
        assert_eq!(csv_cell("di\"go"), "\"di\"\"go\"");
    }

    #[test]
    fn el_salto_de_linea_se_preserva_dentro_de_las_comillas() {
        // ROMPE la fila visualmente en el texto, es CSV válido de una sola fila
        assert_eq!(
            csv_cell("una linea\notra linea"),
            "\"una linea\notra linea\""
        );
    }

    #[test]
    fn formulas_de_excel_sheets_se_neutralizan_con_prefijo() {
        assert_eq!(csv_cell("=cmd|'/c calc'!A0"), "\"'=cmd|'/c calc'!A0\"");
        assert_eq!(csv_cell("+1"), "\"'+1\"");
        assert_eq!(csv_cell("-rm -rf /"), "\"'-rm -rf /\"");
        assert_eq!(csv_cell("@bot"), "\"'@bot\"");
    }

    #[test]
    fn texto_normal_va_entre_comillas_sin_cambios_internos() {
        assert_eq!(csv_cell("feat: todo ok"), "\"feat: todo ok\"");
        assert_eq!(csv_cell(""), "\"\"");
    }

    #[test]
    fn solo_el_primer_caracter_inicia_formula() {
        assert_eq!(csv_cell("a=b"), "\"a=b\"");
    }

    #[test]
    fn formulas_tras_espacios_tabulador_o_cr_se_neutralizan() {
        assert_eq!(csv_cell(" =cmd"), "\"' =cmd\"");
        assert_eq!(csv_cell("\t=cmd"), "\"'\t=cmd\"");
        assert_eq!(csv_cell("\r=cmd"), "\"'\r=cmd\"");
        assert_eq!(csv_cell("\tcmd"), "\"'\tcmd\"");
        assert_eq!(csv_cell(" texto normal"), "\" texto normal\"");
    }
}

// FIX AUD-023: allowlist de esquema para `open_url`.
pub fn is_safe_open_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

#[cfg(test)]
mod tests_open_url {
    use super::is_safe_open_url;

    #[test]
    fn acepta_solo_http_y_https() {
        assert!(is_safe_open_url("https://operia.dev/docs"));
        assert!(is_safe_open_url("http://localhost:1234/docs"));
    }

    #[test]
    fn rechaza_todo_lo_que_no_es_http_o_https() {
        // Casos de la consigna y del informe de auditoría
        for url in [
            "file:///C:/Windows/System32/drivers",
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "ms-msdt:x",
            "search-ms:query=regreso",
            "ftp://host/fichero",
            "mailto:victima@example.com",
            "HTTPS://con-mayusculas-se-rechaza",
            "",
        ] {
            assert!(!is_safe_open_url(url), "{:?}", url);
        }
    }
}

#[cfg(test)]
mod tests_remote_head {
    use super::es_head_simbolico_remoto;

    #[test]
    fn aud033_solo_filtra_la_linea_simbolica_head() {
        assert!(es_head_simbolico_remoto("origin/HEAD"));
        assert!(es_head_simbolico_remoto("origin/HEAD -> origin/main"));
        assert!(es_head_simbolico_remoto("upstream/HEAD -> upstream/trunk"));
        assert!(!es_head_simbolico_remoto("origin/main"));
        assert!(!es_head_simbolico_remoto("origin/fix/HEAD-detection"));
        assert!(!es_head_simbolico_remoto("origin/HEAD-fix"));
        assert!(!es_head_simbolico_remoto(""));
    }
}
