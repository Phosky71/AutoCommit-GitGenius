use std::process::Command;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

use crate::config::{
    sanitize_timestamp, CommitResult, DiffStatsPublic, LlmProvider, PendingCommit, Result,
    SmartMode,
};
use crate::llm::call_llm;

// ---------- HELPER PARA OCULTAR VENTANA DE CONSOLA EN WINDOWS ----------
pub fn git_command(path: &str) -> Command {
    let mut cmd = Command::new("git");
    cmd.current_dir(path);

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd
}

// ---------- DIFF STATS (privado al módulo) ----------

#[derive(Clone, Debug)]
pub struct DiffStats {
    pub files_changed: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub is_significant: bool,
    pub is_too_large: bool, // FIX: Nuevo cortocircuito de seguridad
    pub estimated_tokens: usize,
}

pub fn analyze_diff(diff: &str, threshold_lines: u64) -> DiffStats {
    let mut insertions = 0usize;
    let mut deletions = 0usize;
    let mut files_changed = 0usize;
    for line in diff.lines() {
        if line.starts_with('+') && !line.starts_with("+++") {
            insertions += 1;
        } else if line.starts_with('-') && !line.starts_with("---") {
            deletions += 1;
        } else if line.starts_with("diff --git") {
            files_changed += 1;
        }
    }
    let total = (insertions + deletions) as u64;
    let prompt_overhead_tokens = 95;

    DiffStats {
        files_changed,
        insertions,
        deletions,
        is_significant: total >= threshold_lines || files_changed >= 3,
        // FIX: Cortocircuito. Si hay más de 40 archivos o 3000 líneas, evitamos el LLM.
        is_too_large: files_changed > 40 || total > 3000,
        estimated_tokens: (diff.len() / 4) + prompt_overhead_tokens,
    }
}

pub fn generate_fallback_message(stats: &DiffStats) -> String {
    if stats.files_changed == 0 {
        return "chore: minor update".to_string();
    }
    if stats.deletions > stats.insertions * 2 {
        return format!(
            "refactor: remove code across {} file(s)",
            stats.files_changed
        );
    }
    if stats.insertions > 0 && stats.deletions == 0 {
        return format!("feat: add new code in {} file(s)", stats.files_changed);
    }
    format!(
        "chore: update {} file(s) (+{} -{} lines)",
        stats.files_changed, stats.insertions, stats.deletions
    )
}

// ---------- LLM MESSAGE HELPER ----------

pub async fn llm_commit_message(
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    diff_content: &str,
    stats: &DiffStats,
) -> (String, bool) {
    let max_diff = if provider.requires_api_key() {
        16_000
    } else {
        8_000
    };
    let diff_text = if diff_content.len() > max_diff {
        // FIX AUD-001: truncado seguro en frontera de carácter UTF-8
        format!(
            "(Diff truncated)...\n{}",
            crate::utils_diff::truncate_at_char_boundary(diff_content, max_diff)
        )
    } else {
        diff_content.to_string()
    };
    let prompt = format!(
        "Generate a commit message for these changes:\n\n{}",
        diff_text
    );
    match call_llm(provider, base_url, model, api_key, &prompt).await {
        Ok(msg) => (msg, true),
        Err(_) => (generate_fallback_message(stats), false),
    }
}

// ---------- CORE COMMIT LOGIC ----------

#[allow(clippy::too_many_arguments)]
pub async fn run_commit_internal(
    path: &str,
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    smart_mode: &SmartMode,
    smart_threshold_lines: u64,
    push_enabled: bool,
    push_remote: &str,
    push_branch: &str,
    commit_prefix: &str,
    cooldown_minutes: u64,
    last_commit_time: u64,
    dry_run: bool,
    human_in_the_loop: bool,
    git_token: &str,
) -> Result<CommitResult> {
    use crate::config::now_unix;

    // FIX AUD-016: sanitize centralizado de la marca de tiempo para TODAS las
    // comprobaciones de cooldown de esta función (la inicial y la previa al
    // commit). Un timestamp futuro (reloj adelantado, edición manual del
    // config) saturaba elapsed()=0 en ambas y bloqueaba los commits del camino
    // manual de forma permanente, sin pista de causa.
    let last_commit_time = sanitize_timestamp(last_commit_time);

    // Cooldown check
    if !dry_run && cooldown_minutes > 0 {
        let elapsed = now_unix().saturating_sub(last_commit_time);
        if elapsed < cooldown_minutes * 60 {
            return Ok(CommitResult {
                repo_path: path.to_string(),
                message: format!(
                    "Cooldown active: {}s remaining",
                    cooldown_minutes * 60 - elapsed
                ),
                used_llm: false,
                diff_stats: None,
                pending_approval: None,
            });
        }
    }

    // 1. Stage (solo si no es dry run)
    if !dry_run {
        let add_status = git_command(path)
            .args(["add", "."])
            .status()
            .map_err(|e| format!("Git add error: {}", e))?;

        if !add_status.success() {
            return Err(format!("Git add failed with exit code: {}", add_status));
        }
    }

    // 2. Diff (FIX: Manejo del Dry Run para detectar cambios staged + unstaged)
    let diff_args = if dry_run {
        // Comprobamos si HEAD existe (si no es el primer commit del repo)
        let has_head = git_command(path)
            .args(["rev-parse", "--verify", "HEAD"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);

        if has_head {
            vec!["diff", "HEAD"]
        } else {
            vec!["diff"]
        }
    } else {
        vec!["diff", "--cached"]
    };

    let diff_out = git_command(path)
        .args(&diff_args)
        .output()
        .map_err(|e| format!("Git diff error: {}", e))?;

    let diff_content = String::from_utf8_lossy(&diff_out.stdout);

    if diff_content.trim().is_empty() {
        return Ok(CommitResult {
            repo_path: path.to_string(),
            message: "No changes to commit".to_string(),
            used_llm: false,
            diff_stats: None,
            pending_approval: None,
        });
    }

    // 3. Analyze
    let stats = analyze_diff(&diff_content, smart_threshold_lines);
    let stats_public = DiffStatsPublic {
        files_changed: stats.files_changed,
        insertions: stats.insertions,
        deletions: stats.deletions,
        estimated_tokens: stats.estimated_tokens,
    };

    // 4. LLM decision (FIX: Cortocircuito si es demasiado masivo)
    let (commit_message, used_llm) = if stats.is_too_large {
        (generate_fallback_message(&stats), false)
    } else {
        match smart_mode {
            SmartMode::Never => (generate_fallback_message(&stats), false),
            SmartMode::Smart => {
                if stats.is_significant {
                    llm_commit_message(provider, base_url, model, api_key, &diff_content, &stats)
                        .await
                } else {
                    (generate_fallback_message(&stats), false)
                }
            }
            SmartMode::Always => {
                llm_commit_message(provider, base_url, model, api_key, &diff_content, &stats).await
            }
        }
    };

    // --- FILTRO DE SANITIZACIÓN MULTI-LÍNEA ---
    let mut clean_lines = Vec::new();
    let mut is_first_text_line = true;

    for line in commit_message.lines() {
        let trimmed = line.trim();

        // Ignoramos bloques markdown si la IA se salta la regla
        if trimmed.starts_with("```") {
            continue;
        }

        if is_first_text_line && !trimmed.is_empty() {
            let mut first_line = trimmed;
            let lower = first_line.to_lowercase();

            // Quitamos la típica introducción charlatana de las IAs
            if lower.starts_with("here is") || lower.starts_with("commit message") {
                if let Some(idx) = first_line.find(':') {
                    first_line = first_line[idx + 1..].trim();
                }
            }
            first_line = first_line.trim_matches(|c| c == '"' || c == '\'' || c == '`');

            let final_title = if !commit_prefix.is_empty() {
                format!("{} {}", commit_prefix.trim(), first_line)
            } else {
                first_line.to_string()
            };
            clean_lines.push(final_title);
            is_first_text_line = false;
        } else if !is_first_text_line {
            // Empujamos el resto del cuerpo (viñetas, explicaciones por fichero)
            clean_lines.push(line.to_string());
        }
    }

    let mut clean_message = clean_lines.join("\n").trim().to_string();

    // Dry run → salir antes de commitear
    if dry_run {
        return Ok(CommitResult {
            repo_path: path.to_string(),
            // Añadimos salto de línea para que se lea mejor en la UI
            message: format!("[DRY RUN]\n{}", clean_message),
            used_llm,
            diff_stats: Some(stats_public),
            pending_approval: None,
        });
    }

    let files_changed_list: Vec<String> = git_command(path)
        .args(["diff", "--cached", "--name-only"])
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let diff_preview: String = diff_content.lines().take(60).collect::<Vec<_>>().join("\n");

    if human_in_the_loop {
        return Ok(CommitResult {
            repo_path: path.to_string(),
            message: clean_message.clone(),
            used_llm,
            diff_stats: Some(stats_public.clone()),
            pending_approval: Some(PendingCommit {
                repo_path: path.to_string(),
                message: clean_message.clone(),
                used_llm,
                diff_stats: stats_public,
                diff_preview,
                files_changed_list,
            }),
        });
    }

    // 5. Commit
    // FIX AUD-008: re-evaluar el cooldown justo antes del commit. El check
    // inicial (líneas anteriores del payload) puede quedar obsoleto si la
    // llamada LLM tardó (timeout 45 s) o si otro flujo ya commiteó.
    if !dry_run && cooldown_minutes > 0 {
        let elapsed = now_unix().saturating_sub(last_commit_time);
        if elapsed < cooldown_minutes * 60 {
            return Ok(CommitResult {
                repo_path: path.to_string(),
                message: format!(
                    "Cooldown active: {}s remaining",
                    cooldown_minutes * 60 - elapsed
                ),
                used_llm: false,
                diff_stats: None,
                pending_approval: None,
            });
        }
    }

    let commit_status = git_command(path)
        .args(["commit", "-m", &clean_message])
        .status()
        .map_err(|e| format!("Git commit error: {}", e))?;

    if !commit_status.success() {
        return Err(format!(
            "Git commit failed with exit code: {}",
            commit_status
        ));
    }

    // 6. Push opcional con Token Obligatorio
    if push_enabled {
        if git_token.trim().is_empty() {
            // Si no hay token, avisamos en el historial pero NO fallamos el proceso
            clean_message = format!("{} (⚠️ Push skipped: Git Token required)", clean_message);
        } else {
            let mut push_args = Vec::new();
            let mut target_remote = push_remote.to_string();

            // Usamos vec! para evitar el error [E0282]
            let remote_args = vec!["remote", "get-url", push_remote];
            if let Ok(out) = git_command(path).args(&remote_args).output() {
                // (o sin .await si dejaste el síncrono)
                let url = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if url.starts_with("https://") {
                    // Quitamos el https:// inicial
                    let without_scheme = url.trim_start_matches("https://");

                    // Si la URL ya tiene un "usuario@" o "usuario:password@", lo eliminamos para no duplicar
                    let host_and_path = match without_scheme.find('@') {
                        Some(idx) => &without_scheme[idx + 1..],
                        None => without_scheme,
                    };

                    // Ensamblamos la URL universal limpia
                    target_remote = format!("https://{}@{}", git_token.trim(), host_and_path);

                    push_args.push("-c".to_string());
                    push_args.push("credential.helper=".to_string());
                }
            }

            push_args.push("push".to_string());
            push_args.push(target_remote);
            push_args.push(push_branch.to_string());

            // Al remover el .await arreglamos el error [E0277]
            let push_status = git_command(path)
                .args(&push_args)
                .status()
                .map_err(|e| format!("Git push error: {}", e))?;

            if !push_status.success() {
                clean_message = format!(
                    "{} (⚠️ Push failed: Invalid Token or Branch)",
                    clean_message
                );
            }
        }
    }

    Ok(CommitResult {
        repo_path: path.to_string(),
        message: clean_message,
        used_llm,
        diff_stats: Some(stats_public),
        pending_approval: None,
    })
}
