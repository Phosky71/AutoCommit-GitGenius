use std::ffi::OsStr;
#[cfg(test)]
use std::process::Command;
use std::process::Output;
use std::time::Duration;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

use tokio::process::Command as TokioCommand;

use crate::config::{
    sanitize_timestamp, CommitResult, DiffStatsPublic, LlmProvider, PendingCommit, Result,
    SmartMode,
};
use crate::llm::call_llm;

// ---------- HELPER PARA OCULTAR VENTANA DE CONSOLA EN WINDOWS ----------
#[cfg(test)]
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

// ---------- FIX AUD-007 (fase 1): helper ASYNC de comandos Git ----------

/// Timeout por defecto para comandos git (60 s). Un git colgado (red muerta,
/// prompt de credenciales) no debe bloquear un worker de Tokio para siempre.
pub const GIT_DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

/// Timeout de `git push`: puede arrastrar cientos de MB por red.
pub const GIT_PUSH_TIMEOUT: Duration = Duration::from_secs(300);

/// Ejecuta `git <args>` en `repo` de forma ASÍNCRONA (tokio::process) y con
/// timeout: es el único camino que debe usar el pipeline Git dentro de
/// funciones async. Reemplaza a los `std::process::Command` bloqueantes de
/// `run_commit_internal` (AUD-007) y captura stdout/stderr con `.output()`
/// (AUD-018).
///
/// - `kill_on_drop(true)`: al vencer el timeout (o abortar el futuro) el
///   proceso hijo se mata en el Drop evitando procesos git huérfanos.
/// - Se fija `GIT_TERMINAL_PROMPT=0` (además de los `envs`): un push con auth
///   pendiente no puede abrir un prompt interactivo y colgar el pipeline.
/// - Devuelve `std::process::Output` para que los llamadores traten el estado
///   y los buffers igual que antes; `Err` solo para spawn inválido /
///   timeout / error de Tokio.
pub(crate) async fn run_git<I, S>(
    repo: &str,
    args: I,
    envs: &[(&str, &str)],
    timeout: Duration,
) -> Result<Output>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut cmd = TokioCommand::new("git");
    cmd.current_dir(repo);
    cmd.kill_on_drop(true);

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.as_std_mut().creation_flags(CREATE_NO_WINDOW);
    }

    // Nunca permitir prompts interactivos de git (colgaría el pipeline)
    cmd.env("GIT_TERMINAL_PROMPT", "0");
    for (clave, valor) in envs {
        cmd.env(clave, valor);
    }
    let argv: Vec<S> = args.into_iter().collect();
    let nombre = argv.first().map_or_else(
        || "git".to_string(),
        |s| s.as_ref().to_string_lossy().trim().to_string(),
    );
    cmd.args(argv);

    let out = ejecutar_con_timeout(cmd, timeout, &nombre).await;
    match out {
        Ok(output) => {
            if !output.status.success() {
                if let Some(lock_msg) = mensaje_index_lock(repo) {
                    return Err(lock_msg);
                }
            }
            Ok(output)
        }
        Err(e) => {
            if e.contains("timed out") {
                if let Some(lock_msg) = mensaje_index_lock(repo) {
                    return Err(format!("{e}; {lock_msg}"));
                }
            }
            Err(e)
        }
    }
}

/// Ejecuta un `tokio::process::Command` ya configurado con timeout y matando
/// el hijo al vencer el plazo (`kill_on_drop`) o al abortar el futuro.
/// Es la mecánica común de `run_git`; pública para poder probarla con
/// procesos no-git (timeout simulado determinista).
#[allow(dead_code)]
pub(crate) async fn ejecutar_con_timeout(
    mut cmd: TokioCommand,
    timeout: Duration,
    nombre: &str,
) -> Result<Output> {
    match tokio::time::timeout(timeout, cmd.output()).await {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(e)) => Err(format!("git {nombre} spawn failed: {e}")),
        Err(_) => Err(format!(
            "git {nombre} timed out after {:.0}s (proceso eliminado)",
            timeout.as_secs_f64()
        )),
    }
}

/// FIX AUD-007 (fase 2, commit 5): si un comando git (o un timeout previo)
/// dejó `index.lock` en el repositorio, devuelve un mensaje explícito con el
/// repo y el fichero. NO se borra automáticamente: el usuario decide.
pub fn mensaje_index_lock(repo: &str) -> Option<String> {
    let lock = std::path::Path::new(repo).join(".git").join("index.lock");
    if lock.exists() {
        Some(format!(
            "git index.lock left behind at {} (remove it manually to retry)",
            lock.display()
        ))
    } else {
        None
    }
}

// FIX AUD-012: nombres de ref que se pasan a `git tag` / `git push` validados
// antes de llegar a git. Además del separador `--` (el que llama siempre lo
// añade), se rechaza de raíz lo que git no aceptaría como nombre de ref o lo
// que podría interpretarse como opción:
// - vacío o prefijo `-` ("-f", "--upload-pack=...")
// - espacios y caracteres de control ("main; x", saltos de línea)
// - "..", terminación ".lock", secuencia "@{", sufijos "/" o "."
// - los caracteres prohibidos en refs: ~ ^ ? * [ \ :
/// Valida un nombre de tag, rama o remoto para `git tag`/`git push`.
/// Valores válidos: "main", "origin", "feature/xyz", "v1.2.3".
pub fn is_valid_ref_name(name: &str) -> bool {
    if name.is_empty() || name.starts_with('-') {
        return false;
    }
    if name.contains("..") || name.contains("@{") || name.ends_with(".lock") {
        return false;
    }
    for c in name.chars() {
        if c.is_whitespace() || c.is_control() {
            return false;
        }
        if matches!(c, '~' | '^' | '?' | '*' | '[' | '\\' | ':') {
            return false;
        }
    }
    !(name.ends_with('/') || name.ends_with('.'))
}

#[cfg(test)]
mod tests {
    #[test]
    fn nombres_de_ref_validos_pasan() {
        for valido in ["main", "origin", "feature/xyz", "v1.2.3", "release-2"] {
            assert!(super::is_valid_ref_name(valido), "{}", valido);
        }
    }

    #[test]
    fn nombres_de_ref_inyectables_o_invalidos_se_rechazan() {
        // AUD-012: los valores que las pruebas exigen explícitamente
        for invalido in ["-f", "--upload-pack=C:\\bin\\sh", "main; x", "una rama"] {
            assert!(!super::is_valid_ref_name(invalido), "{}", invalido);
        }
        // resto de nombres no válidos para refs de git
        for invalido in [
            "",
            "-x",
            "a..b",
            "a@{b",
            "HEAD~1",
            "puntero^",
            "glob*",
            "br[acket",
            "back\\slash",
            "con:dos",
            "sali.de.lock",
            "termina/",
            "termina.",
            "con\nsalto",
            "con\ttab",
        ] {
            assert!(!super::is_valid_ref_name(invalido), "{:?}", invalido);
        }
    }

    // AUD-022: el generador de mensajes no llama a la red si hay secretos.
    #[tokio::test]
    async fn aud022_llm_commit_message_usa_fallback_sin_red() {
        let stats = super::DiffStats {
            files_changed: 1,
            insertions: 1,
            deletions: 0,
            is_significant: true,
            is_too_large: false,
            estimated_tokens: 10,
        };
        let (mensaje, used_llm) = super::llm_commit_message(
            &crate::config::LlmProvider::OpenAi,
            "http://127.0.0.1:9/v1",
            "test-model",
            "st-fake-api-key",
            512,
            "+api_key = abcdefghijklmnop\n",
            &stats,
        )
        .await;
        assert!(!used_llm);
        assert!(!mensaje.contains("abcdefghijklmnop"), "{mensaje}");
        assert!(mensaje.starts_with("feat: add new code"), "{mensaje}");
    }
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
    max_tokens: u32,
    diff_content: &str,
    stats: &DiffStats,
) -> (String, bool) {
    // AUD-022/AUD-039: si el diff va a salir del equipo (API key o endpoint
    // remoto, incluido Custom), y contiene secretos verosímiles, no se llama
    // al LLM; el mensaje heurístico es seguro y local.
    if crate::config::sends_diff_off_device(provider, base_url, api_key)
        && !crate::llm::scan_diff_for_secrets(diff_content).is_empty()
    {
        return (generate_fallback_message(stats), false);
    }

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
    match call_llm(provider, base_url, model, api_key, max_tokens, &prompt).await {
        Ok(msg) => (msg, true),
        Err(_) => (generate_fallback_message(stats), false),
    }
}

// ---------- FIX AUD-018: stderr de git en los mensajes, sin secretos ----------

/// Límite de bytes de stderr que se incluye en los mensajes de error.
const STDERR_MAX_BYTES: usize = 500;

/// Extrae el stderr de un `Output` de git listo para incluirse en un mensaje:
/// sin espacios sobrantes, truncado a 500 bytes en frontera de carácter UTF-8
/// y con los secretos enmascarados (`redact_git_stderr`).
pub(crate) fn stderr_resumen(out: &Output, git_token: &str) -> String {
    let binding = String::from_utf8_lossy(&out.stderr);
    let raw = binding.trim();
    let redactado = redact_git_stderr(raw, git_token);
    crate::utils_diff::truncate_at_char_boundary(&redactado, STDERR_MAX_BYTES).to_string()
}

/// Enmascara, en un texto de error de git, toda URL con credenciales
/// (`esquema://usuario@host/...` → `[git-url-redacted]`) y después el token
/// (`... → [redacted]`). El stderr de un push fallido reproduce la URL del
/// remoto con el token inyectado: sin este paso, AUD-018 (mostrar stderr)
/// reabriría la fuga que cerró AUD-006 (que también prohíbe el host en los
/// mensajes).
pub(crate) fn redact_git_stderr(stderr: &str, git_token: &str) -> String {
    let sin_urls = quitar_urls_con_credenciales(stderr);
    if git_token.trim().is_empty() {
        return sin_urls;
    }
    let token = git_token.trim();
    let mut out = sin_urls.replace(token, "[redacted]");
    let b64 = base64_encode(&format!("x-access-token:{}", token));
    out = out.replace(&b64, "[redacted]");
    out
}

/// Reemplaza cada URL con credenciales (`esquema://algo@host/...`) por
/// `[git-url-redacted]`. Sin regex (sin dependencias nuevas): recorre el
/// texto buscando `://`, camina hacia atrás hasta el inicio del esquema y
/// hacia delante hasta un espacio, comilla o fin de texto; si el fragmento
/// contiene `@`, es una URL con credenciales y se enmascara completa
/// (host y ruta incluidos).
fn quitar_urls_con_credenciales(texto: &str) -> String {
    let bytes = texto.as_bytes();
    let mut salida = String::with_capacity(texto.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"://") {
            // ¿Hay un esquema con letras justo delante? (mirar atrás)
            let mut inicio = i;
            let mut hay_letras = false;
            while inicio > 0 && es_caracter_de_esquema(bytes[inicio - 1]) {
                if bytes[inicio - 1].is_ascii_alphabetic() {
                    hay_letras = true;
                }
                inicio -= 1;
            }
            if hay_letras {
                let mut fin = i + 3;
                while fin < bytes.len() && !es_fin_de_url(bytes[fin]) {
                    fin += 1;
                }
                if bytes[inicio..fin].contains(&b'@') {
                    // URL con credenciales: quitar el esquema ya volcado al
                    // final de `salida` (se copió carácter a carácter) y
                    // enmascarar el fragmento completo (host y ruta incluidos).
                    salida.truncate(salida.len() - (i - inicio));
                    salida.push_str("[git-url-redacted]");
                } else {
                    // URL sin credenciales: en pie (el esquema ya está en salida)
                    salida.push_str(&texto[i..fin]);
                }
                i = fin;
            } else {
                salida.push(':');
                i += 1;
            }
        } else {
            // Copia carácter a carácter respetando fronteras UTF-8.
            let c = texto[i..].chars().next().unwrap_or('\u{FFFD}');
            salida.push(c);
            i += c.len_utf8();
        }
    }
    salida
}

fn es_caracter_de_esquema(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.'
}

fn es_fin_de_url(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'\'' | b'"' | b'`' | b'<' | b'>')
}

// ---------- CORE COMMIT LOGIC ----------

/// AUD-035: rama actual (detached HEAD devuelve "HEAD"), para no empujar una
/// rama distinta de la configurada.
pub async fn current_branch_name(path: &str) -> Result<String> {
    let out = run_git(
        path,
        ["rev-parse", "--abbrev-ref", "HEAD"],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
    .map_err(|e| format!("Git branch error: {e}"))?;
    if !out.status.success() {
        return Err(format!("Git branch failed with exit code {}", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[allow(clippy::too_many_arguments)]
pub async fn run_commit_internal(
    path: &str,
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    max_tokens: u32,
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
        let add_out = run_git(path, ["add", "."], &[], GIT_DEFAULT_TIMEOUT)
            .await
            .map_err(|e| format!("Git add error: {e}"))?;

        if !add_out.status.success() {
            // FIX AUD-018: la causa de git llega al usuario (stderr truncado
            // y sin secretos) en vez de solo el código de salida.
            return Err(format!(
                "Git add failed with exit code {}: {}",
                add_out.status,
                stderr_resumen(&add_out, git_token)
            ));
        }
    }

    // 2. Diff (FIX: Manejo del Dry Run para detectar cambios staged + unstaged)
    let mut temp_index: Option<std::path::PathBuf> = None;
    let diff_args: Vec<&str>;
    let diff_envs: Vec<(String, String)>;
    if dry_run {
        // Comprobamos si HEAD existe (si no es el primer commit del repo)
        let has_head = run_git(
            path,
            ["rev-parse", "--verify", "HEAD"],
            &[],
            GIT_DEFAULT_TIMEOUT,
        )
        .await
        .map(|o| o.status.success())
        .unwrap_or(false);

        if has_head {
            diff_args = vec!["diff", "HEAD"];
            diff_envs = Vec::new();
        } else {
            // AUD-017: sin HEAD, `git diff` no muestra los ficheros sin
            // trackear. Se prepara un índice TEMPORAL (nunca el real) y se
            // compara contra él para que el dry run vea también los untracked.
            let temp = std::env::temp_dir().join(format!(
                "auto-commit-dry-index-{}-{}.tmp",
                now_unix(),
                std::process::id()
            ));
            let real_index = std::path::Path::new(path).join(".git").join("index");
            if let Ok(bytes) = std::fs::read(real_index) {
                let _ = std::fs::write(&temp, bytes);
            }
            let temp_text = temp.to_string_lossy().to_string();
            let envs = [("GIT_INDEX_FILE", temp_text.as_str())];
            match run_git(path, ["add", "."], &envs, GIT_DEFAULT_TIMEOUT).await {
                Ok(out) if out.status.success() => {}
                Ok(out) => {
                    let _ = std::fs::remove_file(&temp);
                    return Err(format!(
                        "Git add (dry run) failed with exit code {}: {}",
                        out.status,
                        stderr_resumen(&out, git_token)
                    ));
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&temp);
                    return Err(format!("Git add (dry run) error: {e}"));
                }
            }
            temp_index = Some(temp);
            diff_args = vec!["diff", "--cached"];
            diff_envs = vec![("GIT_INDEX_FILE".to_string(), temp_text)];
        }
    } else {
        diff_args = vec!["diff", "--cached"];
        diff_envs = Vec::new();
    }

    let env_refs: Vec<(&str, &str)> = diff_envs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let diff_result = run_git(path, diff_args, &env_refs, GIT_DEFAULT_TIMEOUT).await;
    if let Some(temp) = &temp_index {
        let _ = std::fs::remove_file(temp);
    }
    let diff_out = diff_result.map_err(|e| format!("Git diff error: {e}"))?;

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
                    llm_commit_message(
                        provider,
                        base_url,
                        model,
                        api_key,
                        max_tokens,
                        &diff_content,
                        &stats,
                    )
                    .await
                } else {
                    (generate_fallback_message(&stats), false)
                }
            }
            SmartMode::Always => {
                llm_commit_message(
                    provider,
                    base_url,
                    model,
                    api_key,
                    max_tokens,
                    &diff_content,
                    &stats,
                )
                .await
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

    let files_changed_list: Vec<String> = run_git(
        path,
        ["diff", "--cached", "--name-only"],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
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

    let commit_out = run_git(
        path,
        ["commit", "-m", &clean_message],
        &[],
        GIT_DEFAULT_TIMEOUT,
    )
    .await
    .map_err(|e| format!("Git commit error: {e}"))?;

    if !commit_out.status.success() {
        // FIX AUD-018: la causa real (hook de pre-commit, conflicto...),
        // con stderr truncado y enmascarado.
        return Err(format!(
            "Git commit failed with exit code {}: {}",
            commit_out.status,
            stderr_resumen(&commit_out, git_token)
        ));
    }

    // 6. Push opcional con Token Obligatorio
    if push_enabled {
        if git_token.trim().is_empty() {
            // Si no hay token, avisamos en el historial pero NO fallamos el proceso
            clean_message = format!("{} (⚠️ Push skipped: Git Token required)", clean_message);
        // FIX AUD-012: nombres inválidos no llegan a git (defensa además del
        // separador `--`, para config.json editado a mano)
        } else if !is_valid_ref_name(push_remote) || !is_valid_ref_name(push_branch) {
            clean_message = format!(
                "{} (⚠️ Push skipped: invalid remote or branch name)",
                clean_message
            );
        } else if !current_branch_name(path)
            .await
            .map(|b| b == push_branch)
            .unwrap_or(false)
        {
            // AUD-035: el push va por `push_branch`; si no es la rama actual,
            // git empujaría otra cosa (o fallaría). No se empuja.
            let actual = current_branch_name(path)
                .await
                .unwrap_or_else(|_| "(unknown)".to_string());
            clean_message = format!(
                "{} (⚠️ Push skipped: current branch '{}' does not match configured push branch '{}')",
                clean_message, actual, push_branch
            );
        } else if !crate::git::supports_git_config_env().await {
            clean_message = format!(
                "{} (⚠️ Push failed: Git >= 2.31 is required for secure credential passing)",
                clean_message
            );
        } else {
            let mut remote_url = push_remote.to_string();
            let remote_args = ["remote", "get-url", "--", push_remote];
            if let Ok(out) = run_git(path, remote_args, &[], GIT_DEFAULT_TIMEOUT).await {
                let url = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !url.is_empty() {
                    remote_url = url;
                }
            }

            if remote_url_has_embedded_credentials(&remote_url) {
                // La app no usa la URL en argv/logs, pero `git push <nombre>`
                // sigue leyendo `.git/config`: el token embebido NO se ignora.
                clean_message = format!(
                    "{} (⚠️ Remote URL has embedded credentials; they are NOT ignored: the app keeps them out of argv/logs, but git can still use the credentials stored in .git/config on push. Run `git remote set-url <remote> https://host/path.git` and revoke the old token.)",
                    clean_message
                );
            }

            // FIX AUD-013: el token NO va en argv. Se pasa por
            // GIT_CONFIG_COUNT/KEY/VALUE (http.<host>.extraHeader) al proceso hijo,
            // preservando entradas GIT_CONFIG_* preexistentes. La URL resuelta
            // solo se usa para el ámbito saneado del header; el push va por NOMBRE
            // de remoto.
            let prev_count = match crate::git::parse_git_config_count() {
                Ok(n) => n,
                Err(msg) => {
                    clean_message = format!("{} (⚠️ Push failed: {})", clean_message, msg);
                    return Ok(CommitResult {
                        repo_path: path.to_string(),
                        message: clean_message,
                        used_llm,
                        diff_stats: Some(stats_public),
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
            let envs = match crate::git::authenticated_git_env(
                prev_count,
                &prev_entries,
                &remote_url,
                git_token,
            ) {
                Ok(e) => e,
                Err(msg) => {
                    clean_message = format!("{} (⚠️ Push failed: {msg})", clean_message);
                    return Ok(CommitResult {
                        repo_path: path.to_string(),
                        message: clean_message,
                        used_llm,
                        diff_stats: Some(stats_public),
                        pending_approval: None,
                    });
                }
            };
            let branch_args = push_args(push_remote, push_branch);

            let env_refs: Vec<(&str, &str)> =
                envs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            let push_out = run_git(path, &branch_args, &env_refs, GIT_PUSH_TIMEOUT)
                .await
                .map_err(|e| format!("Git push error: {e}"))?;

            if !push_out.status.success() {
                let causa = stderr_resumen(&push_out, git_token);
                clean_message = format!("{} (⚠️ Push failed: {causa})", clean_message);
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

// ---------- FIX AUD-013: credenciales fuera de la línea de comandos ----------

/// Codifica en base64 estándar (con padding) sin dependencias nuevas.
pub fn base64_encode(input: &str) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        out.push(ALPHABET[b0 >> 2] as char);
        out.push(ALPHABET[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((b1 & 0x0f) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[b2 & 0x3f] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Argumentos de `git push` (rama o tag). El remoto se pasa siempre por
/// NOMBRE; la URL resuelta solo se usa para calcular el ámbito del header de
/// autenticación.
pub(crate) fn push_args(remote: &str, refspec: &str) -> Vec<String> {
    vec![
        "push".to_string(),
        remote.to_string(),
        "--".to_string(),
        refspec.to_string(),
    ]
}

const HTTPS_SCHEME: &str = "https://";

/// Devuelve la autoridad de una URL `https://` sin distinguir mayúsculas en el
/// esquema, o `None` si no es https. El host se normaliza al construir el
/// ámbito del header, no aquí.
fn https_authority(remote_url: &str) -> Option<&str> {
    let scheme = remote_url.get(..HTTPS_SCHEME.len())?;
    if !scheme.eq_ignore_ascii_case(HTTPS_SCHEME) {
        return None;
    }
    let rest = &remote_url[HTTPS_SCHEME.len()..];
    Some(rest.split(['/', '?', '#']).next().unwrap_or(rest))
}

/// `true` si una URL https lleva userinfo (`usuario[:token]@host`). No
/// devuelve ni registra la URL ni las credenciales. El esquema se compara sin
/// distinguir mayúsculas (`HTTPS://`, `Https://`).
pub(crate) fn remote_url_has_embedded_credentials(remote_url: &str) -> bool {
    https_authority(remote_url).is_some_and(|authority| authority.contains('@'))
}

/// Construye las variables de entorno GIT_CONFIG_* que inyectan el token de
/// Git como `http.<url-base>.extraHeader`, sin tocar la línea de comandos ni
/// `.git/config`. Preserva las entradas GIT_CONFIG_* recibidas en
/// `prev_entries` (a partir del índice `prev_count`). Solo tiene efecto para
/// remotos https; para otros esquemas devuelve las previas sin cambios.
pub fn authenticated_git_env(
    prev_count: usize,
    prev_entries: &[(String, String)],
    remote_url: &str,
    token: &str,
) -> Result<Vec<(String, String)>> {
    let token = token.trim();
    if token.is_empty() {
        return Ok(prev_entries.to_vec());
    }
    // El esquema se compara sin distinguir mayúsculas. El userinfo solo puede
    // aparecer en la autoridad, antes del primer `/`, `?` o `#`; así un `@` en
    // la ruta no se confunde con credenciales.
    let Some(authority) = https_authority(remote_url) else {
        return Ok(prev_entries.to_vec());
    };
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    if host_port.is_empty() {
        return Err("invalid remote url: missing host".to_string());
    }
    // Normaliza el host (incluido el puerto) para que HTTPS://Host y
    // https://host compartan el mismo ámbito de `http.<url>.extraHeader`.
    let base = format!("https://{}/", host_port.to_ascii_lowercase());

    let auth_value = format!(
        "Authorization: Basic {}",
        base64_encode(&format!("x-access-token:{}", token))
    );

    let mut envs: Vec<(String, String)> = prev_entries
        .iter()
        .filter(|(k, _)| k != "GIT_CONFIG_COUNT")
        .cloned()
        .collect();
    envs.push(("GIT_CONFIG_COUNT".to_string(), (prev_count + 1).to_string()));
    let idx = prev_count;
    envs.push((
        format!("GIT_CONFIG_KEY_{}", idx),
        format!("http.{}.extraHeader", base),
    ));
    envs.push((format!("GIT_CONFIG_VALUE_{}", idx), auth_value));
    Ok(envs)
}

/// Lee y valida `GIT_CONFIG_COUNT` del entorno del proceso.
/// Devuelve 0 si no está definida; error claro si no es un entero no negativo válido.
pub fn parse_git_config_count() -> Result<usize> {
    match std::env::var("GIT_CONFIG_COUNT") {
        Ok(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid GIT_CONFIG_COUNT: {:?}", v)),
        Err(_) => Ok(0),
    }
}

/// Parsea `git --version` y devuelve (major, minor, patch) si es posible.
pub async fn git_version() -> Option<(u32, u32, u32)> {
    let out = run_git(".", ["--version"], &[], GIT_DEFAULT_TIMEOUT)
        .await
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let after = text.split("version").nth(1)?.trim();
    let mut parts = after.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts
        .next()
        .and_then(|p| {
            p.chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse()
                .ok()
        })
        .unwrap_or(0);
    Some((major, minor, patch))
}

/// GIT_CONFIG_COUNT/KEY/VALUE (http.extraHeader) requiere Git >= 2.31.
pub async fn supports_git_config_env() -> bool {
    match git_version().await {
        Some((maj, min, _)) => maj > 2 || (maj == 2 && min >= 31),
        None => false,
    }
}

// ---------- Tests del helper async (AUD-007 fase 1) ----------

#[cfg(test)]
mod git_run_tests {
    use super::{ejecutar_con_timeout, git_command, run_git, GIT_DEFAULT_TIMEOUT};
    use std::path::PathBuf;
    use std::time::Duration;
    use tokio::process::Command as TokioCommand;

    /// Directorio temporal con limpieza a la salida (patrón de flow_tests).
    struct TempGit {
        dir: PathBuf,
        /// Ruta en String para poder devolver `&str` desde `path()`.
        ruta: String,
    }

    impl TempGit {
        fn new(tag: &str) -> TempGit {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "autocommit-run-git-{}-{}-{}",
                std::process::id(),
                tag,
                nanos
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let ruta = dir.to_string_lossy().to_string();
            let ok = git_command(&ruta).args(["init", "-q"]).output().unwrap();
            assert!(ok.status.success(), "init del repo temporal");
            let ok = git_command(&ruta)
                .args(["config", "user.email", "t@example.com"])
                .output()
                .unwrap();
            assert!(ok.status.success());
            TempGit { dir, ruta }
        }

        fn path(&self) -> &str {
            &self.ruta
        }
    }

    impl Drop for TempGit {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[tokio::test]
    async fn run_git_ejecuta_y_devuelve_stdout_en_repos_temporales() {
        let tg = TempGit::new("ok");
        std::fs::write(tg.dir.join("a.txt"), "contenido\n").unwrap();

        let add = run_git(tg.path(), ["add", "."], &[], GIT_DEFAULT_TIMEOUT)
            .await
            .expect("git add");
        assert!(
            add.status.success(),
            "git add falló: {}",
            String::from_utf8_lossy(&add.stderr)
        );

        let diff = run_git(tg.path(), ["diff", "--cached"], &[], GIT_DEFAULT_TIMEOUT)
            .await
            .expect("git diff");
        assert!(diff.status.success());
        let texto = String::from_utf8_lossy(&diff.stdout);
        assert!(
            texto.contains("a.txt"),
            "el diff staged debe tener a.txt: {}",
            texto
        );
    }

    #[tokio::test]
    async fn run_git_con_env_inyectado_git_index_file() {
        // Igual que hace el timer en modo ai (comando "add ."/"diff --cached"
        // sobre un índice temporal sin tocar el índice real del repo).
        let tg = TempGit::new("env-index");
        std::fs::write(tg.dir.join("b.txt"), "sin-staging\n").unwrap();

        let indice = tg.dir.join("temporal-index");
        // Cow::Borrowed predeterminado: asegurar un String con titularidad
        // para poder vivirla toda la prueba.
        let indice_texto = indice.to_string_lossy().to_string();
        let envs = [("GIT_INDEX_FILE", indice_texto.as_str())];

        let add = run_git(tg.path(), ["add", "."], &envs, GIT_DEFAULT_TIMEOUT)
            .await
            .expect("add al índice temporal");
        assert!(
            add.status.success(),
            "add con índice temporal falló: {}",
            String::from_utf8_lossy(&add.stderr)
        );

        let diff = run_git(tg.path(), ["diff", "--cached"], &envs, GIT_DEFAULT_TIMEOUT)
            .await
            .expect("diff del índice temporal");
        assert!(String::from_utf8_lossy(&diff.stdout).contains("b.txt"));

        // El índice REAL del repo no ha sido tocado: sigue sin ficheros staged
        let real = run_git(tg.path(), ["diff", "--cached"], &[], GIT_DEFAULT_TIMEOUT)
            .await
            .expect("diff del índice real");
        assert!(
            String::from_utf8_lossy(&real.stdout).trim().is_empty(),
            "el índice real debe seguir vacío"
        );
    }

    #[tokio::test]
    async fn run_git_devuelve_el_stderr_cuando_el_comando_falla() {
        let tg = TempGit::new("fail");
        // rev-parse de una ref inexistente sale con error y stderr no vacío
        let out = run_git(
            tg.path(),
            ["rev-parse", "--verify", "NO-REF"],
            &[],
            GIT_DEFAULT_TIMEOUT,
        )
        .await
        .expect("el proceso corre (exit != 0 no es Err)");
        assert!(!out.status.success());
        assert!(
            !String::from_utf8_lossy(&out.stderr).trim().is_empty(),
            "stderr con la causa"
        );
    }

    #[tokio::test]
    async fn run_git_detecta_index_lock_restante() {
        let tg = TempGit::new("indexlock");
        std::fs::write(tg.dir.join("a.txt"), "x\n").unwrap();
        // Creamos el lock a mano (simula un git interrumpido).
        let lock = tg.dir.join(".git").join("index.lock");
        std::fs::write(&lock, b"").unwrap();
        assert!(lock.exists());

        let res = run_git(tg.path(), ["add", "."], &[], GIT_DEFAULT_TIMEOUT).await;
        match res {
            Err(e) => {
                assert!(
                    e.contains("index.lock left behind") && e.contains("index.lock"),
                    "mensaje explícito con repo/fichero: {}",
                    e
                );
            }
            Ok(o) => panic!("con index.lock presente debe fallar: {:?}", o),
        }
        // El lock NO se borra automáticamente.
        assert!(
            lock.exists(),
            "el lock se conserva para que el usuario decida"
        );
    }
    #[tokio::test]
    async fn run_git_corta_con_timeout_simulado() {
        // Timeout simulado determinista con un proceso lento real: la mecánica
        // (timeout + kill_on_drop) vive en `ejecutar_con_timeout`, que es lo
        // que usa run_git. `ping -n 100 127.0.0.1` tarda ~99 s en Windows: un
        // plazo de 400 ms debe devolver Err "timed out" y matar el hijo
        // INMEDIATAMENTE (el test entero no debe superar ~1 s). Nota: sin
        // wrapper `cmd /c`: matar a cmd.exe no mataría al nieto ping.exe.
        // (Proyecto enfocado a Windows: rundll32, rutas, etc.)
        let mut cmd = TokioCommand::new("ping");
        cmd.args(["-n", "100", "127.0.0.1"]);
        cmd.kill_on_drop(true);

        let resultado = ejecutar_con_timeout(cmd, Duration::from_millis(400), "ping")
            .await
            .expect_err("un proceso lento debe acabar en Err");
        assert!(
            resultado.contains("timed out") && resultado.contains("(proceso eliminado)"),
            "mensaje de timeout esperado, obtenido: {}",
            resultado
        );
    }
}

// ---------- Tests de authenticated_git_env (AUD-013) ----------

#[cfg(test)]
mod authenticated_env_tests {
    use super::{authenticated_git_env, push_args, remote_url_has_embedded_credentials};

    #[test]
    fn sin_previo_genera_indice_0() {
        let envs = authenticated_git_env(0, &[], "https://github.com/o/r.git", "tok").unwrap();
        let count = envs
            .iter()
            .find(|(k, _)| k == "GIT_CONFIG_COUNT")
            .unwrap()
            .1
            .clone();
        assert_eq!(count, "1");
        assert!(envs
            .iter()
            .any(|(k, v)| k == "GIT_CONFIG_KEY_0" && v == "http.https://github.com/.extraHeader"));
        assert!(envs.iter().any(|(k, _)| k == "GIT_CONFIG_VALUE_0"));
        assert!(!envs.iter().any(|(k, _)| k == "GIT_CONFIG_KEY_1"));
        assert!(!envs.iter().any(|(k, _)| k == "GIT_CONFIG_VALUE_1"));
    }

    #[test]
    fn count_previo_2_genera_indice_2() {
        let prev = vec![
            ("GIT_CONFIG_KEY_0".to_string(), "k0".to_string()),
            ("GIT_CONFIG_VALUE_0".to_string(), "v0".to_string()),
            ("GIT_CONFIG_KEY_1".to_string(), "k1".to_string()),
            ("GIT_CONFIG_VALUE_1".to_string(), "v1".to_string()),
        ];
        let envs = authenticated_git_env(2, &prev, "https://github.com/o/r.git", "tok").unwrap();
        let count = envs
            .iter()
            .find(|(k, _)| k == "GIT_CONFIG_COUNT")
            .unwrap()
            .1
            .clone();
        assert_eq!(count, "3");
        assert!(envs.iter().any(|(k, _)| k == "GIT_CONFIG_KEY_2"));
        assert!(envs.iter().any(|(k, _)| k == "GIT_CONFIG_VALUE_2"));
        // previas conservadas
        assert!(envs
            .iter()
            .any(|(k, v)| k == "GIT_CONFIG_KEY_0" && v == "k0"));
        assert!(envs
            .iter()
            .any(|(k, v)| k == "GIT_CONFIG_KEY_1" && v == "k1"));
    }

    #[test]
    fn non_https_devuelve_previas() {
        let prev = vec![("GIT_CONFIG_KEY_0".to_string(), "k0".to_string())];
        let envs = authenticated_git_env(1, &prev, "ssh://git@host/repo.git", "tok").unwrap();
        assert_eq!(envs, prev);
    }

    #[test]
    fn push_usa_nombre_y_env_saneado_sin_credenciales() {
        let remote_name = "origin";
        let remote_url = "https://user:SECRETTOKEN123@host/repo.git";
        let token = "SECRETTOKEN123";

        // El push va por NOMBRE; la URL con credenciales previas no llega a argv.
        let args = push_args(remote_name, "main");
        assert_eq!(args.join(" "), "push origin -- main");
        for arg in &args {
            assert!(!arg.contains(token), "token en argv: {arg}");
            assert!(!arg.contains("user:"), "userinfo en argv: {arg}");
            assert!(!arg.contains("@host"), "userinfo en argv: {arg}");
        }

        // La URL solo se usa para el ámbito del header, ya saneado.
        let envs = authenticated_git_env(0, &[], remote_url, token).unwrap();
        for (k, v) in &envs {
            if k == "GIT_CONFIG_VALUE_0" {
                continue;
            }
            assert!(!k.contains(token) && !k.contains("user:") && !k.contains("@host"));
            assert!(!v.contains(token) && !v.contains("user:") && !v.contains("@host"));
        }
        let key = envs
            .iter()
            .find(|(k, _)| k == "GIT_CONFIG_KEY_0")
            .map(|(_, v)| v.as_str())
            .expect("header key");
        assert_eq!(key, "http.https://host/.extraHeader");

        // Un remoto ssh no recibe header de autenticación.
        let ssh = authenticated_git_env(0, &[], "git@host:repo.git", token).unwrap();
        assert!(ssh.is_empty(), "ssh no debe generar header: {ssh:?}");

        assert!(remote_url_has_embedded_credentials(remote_url));
        assert!(!remote_url_has_embedded_credentials(
            "https://host/repo.git"
        ));
        assert!(!remote_url_has_embedded_credentials("git@host:repo.git"));
    }

    #[test]
    fn esquema_https_en_mayusculas_se_normaliza() {
        let remote_url = "HTTPS://user:SECRET@Host:8443/r.git";
        let token = "SECRET";

        // El push sigue yendo por NOMBRE: ni la URL ni el SECRET van en argv.
        let args = push_args("origin", "main");
        for arg in &args {
            assert!(!arg.contains("SECRET"), "credencial en argv: {arg}");
            assert!(!arg.contains("user:"), "userinfo en argv: {arg}");
            assert!(!arg.contains("@Host"), "host con userinfo en argv: {arg}");
        }

        let envs = authenticated_git_env(0, &[], remote_url, token).unwrap();
        for (k, v) in &envs {
            assert!(
                !k.contains("SECRET") && !v.contains("SECRET"),
                "credencial en entorno: {k}={v}"
            );
            assert!(
                !k.contains("user:") && !v.contains("user:"),
                "userinfo en entorno: {k}={v}"
            );
            assert!(
                !k.contains("@Host") && !v.contains("@Host"),
                "host sin normalizar en entorno: {k}={v}"
            );
        }
        let key = envs
            .iter()
            .find(|(k, _)| k == "GIT_CONFIG_KEY_0")
            .map(|(_, v)| v.as_str())
            .expect("header key");
        assert_eq!(key, "http.https://host:8443/.extraHeader");
        assert!(remote_url_has_embedded_credentials(remote_url));

        // Variante con esquema capitalizado de forma mixta y sin userinfo.
        let mixed = authenticated_git_env(0, &[], "Https://host/r.git", token).unwrap();
        let mixed_key = mixed
            .iter()
            .find(|(k, _)| k == "GIT_CONFIG_KEY_0")
            .map(|(_, v)| v.as_str())
            .expect("header key mixto");
        assert_eq!(mixed_key, "http.https://host/.extraHeader");
        assert!(!remote_url_has_embedded_credentials("Https://host/r.git"));
    }

    #[test]
    fn git_config_count_invalido_no_aplica_a_helper() {
        // El helper ya no lee el entorno; la validación ocurre en la capa llamante.
        let envs = authenticated_git_env(0, &[], "https://github.com/o/r.git", "tok").unwrap();
        assert!(!envs.is_empty());
    }
}

#[cfg(test)]
mod parse_git_config_count_tests {
    use super::parse_git_config_count;

    #[test]
    fn ausente_devuelve_cero() {
        std::env::remove_var("GIT_CONFIG_COUNT");
        assert_eq!(parse_git_config_count().unwrap(), 0);
    }

    #[test]
    fn valido() {
        std::env::set_var("GIT_CONFIG_COUNT", "3");
        assert_eq!(parse_git_config_count().unwrap(), 3);
        std::env::remove_var("GIT_CONFIG_COUNT");
    }

    #[test]
    fn vacio_da_error() {
        std::env::set_var("GIT_CONFIG_COUNT", "");
        assert!(parse_git_config_count().is_err());
        std::env::remove_var("GIT_CONFIG_COUNT");
    }

    #[test]
    fn abc_da_error() {
        std::env::set_var("GIT_CONFIG_COUNT", "abc");
        assert!(parse_git_config_count().is_err());
        std::env::remove_var("GIT_CONFIG_COUNT");
    }

    #[test]
    fn negativo_da_error() {
        std::env::set_var("GIT_CONFIG_COUNT", "-1");
        assert!(parse_git_config_count().is_err());
        std::env::remove_var("GIT_CONFIG_COUNT");
    }

    #[test]
    fn desbordamiento_da_error() {
        std::env::set_var("GIT_CONFIG_COUNT", "999999999999999999999");
        assert!(parse_git_config_count().is_err());
        std::env::remove_var("GIT_CONFIG_COUNT");
    }
}

#[cfg(test)]
mod redact_base64_tests {
    use super::redact_git_stderr;

    #[test]
    fn enmascara_forma_base64() {
        let token = "tok123";
        let b64 = super::base64_encode(&format!("x-access-token:{}", token));
        let stderr = format!("header {}", b64);
        let out = redact_git_stderr(&stderr, token);
        assert!(!out.contains(&b64));
        assert!(out.contains("[redacted]"));
    }
}

// ---------- Tests de redacción de stderr (AUD-018) ----------

#[cfg(all(test, target_os = "windows"))]
mod stderr_redact_tests {
    use super::{redact_git_stderr, stderr_resumen};
    use std::os::windows::process::ExitStatusExt;
    use std::process::{ExitStatus, Output};

    fn salida_con_stderr(stderr: &str) -> Output {
        Output {
            status: ExitStatus::from_raw(1),
            stdout: Vec::new(),
            stderr: stderr.as_bytes().to_vec(),
        }
    }

    #[test]
    fn el_stderr_del_push_con_token_no_filtra_ni_url_ni_token() {
        let stderr = "fatal: unable to access 'https://st-test-token-31337@127.0.0.1:9/no/acceso.git/': Failed to connect to 127.0.0.1 port 9 after 1 ms: Could not connect to server";
        let limpio = redact_git_stderr(stderr, "st-test-token-31337");
        assert!(
            limpio.contains("Failed to connect") && limpio.contains("fatal: unable to access"),
            "la CAUSA debe sobrevivir: {}",
            limpio
        );
        assert!(
            !limpio.contains("st-test-token-31337"),
            "sin token: {}",
            limpio
        );
        assert!(
            !limpio.contains("127.0.0.1:9"),
            "sin host/puerto de la URL con credenciales: {}",
            limpio
        );
        assert!(limpio.contains("[git-url-redacted]"));
    }

    #[test]
    fn stderr_sin_urls_llega_intacto_y_el_token_se_enmascara() {
        let stderr = "error: failed to push some refs to 'origin'";
        assert_eq!(redact_git_stderr(stderr, ""), stderr);
        assert_eq!(
            redact_git_stderr("fatal: Authentication failed for tok12345", "tok12345"),
            "fatal: Authentication failed for [redacted]"
        );
    }

    #[test]
    fn urls_sin_credenciales_se_mantienen() {
        let stderr = "warning: redirecting to https://example.com/orig/repo.git/";
        assert_eq!(redact_git_stderr(stderr, ""), stderr);
        // Solo un @ dentro del esqueleto sin esquema no es una URL a enmascarar
        let medio = "contacto en usuario@host para detalles";
        assert_eq!(redact_git_stderr(medio, ""), medio);
    }

    #[test]
    fn token_con_y_sin_usuario_y_percent_encoded() {
        // Token con usuario previo en la URL
        let s1 =
            "fatal: unable to access 'https://olduser:oldpass@host.example.com/repo.git/': 403";
        let out1 = redact_git_stderr(s1, "newtok");
        assert!(out1.contains("[git-url-redacted]"), "{}", out1);
        assert!(!out1.contains("olduser") && !out1.contains("oldpass"));

        // Token con caracteres percent-encoded (%2F) en el remoto
        let s2 = "fatal: unable to access 'https://tok%2Fen@host.example.com/r.git/': denied";
        let out2 = redact_git_stderr(s2, "tok%2Fen");
        assert!(out2.contains("[git-url-redacted]"), "{}", out2);
        assert!(!out2.contains("tok%2Fen"), "{}", out2);

        // Sin usuario previo: solo el token inyectado
        let s3 = "fatal: unable to access 'https://tokonly@h.example.com/r.git/': 401";
        let out3 = redact_git_stderr(s3, "tokonly");
        assert!(out3.contains("[git-url-redacted]"), "{}", out3);
        assert!(!out3.contains("tokonly"), "{}", out3);
    }

    #[test]
    fn varias_urls_en_un_mismo_mensaje() {
        let s = "push a https://a:secret1@h1/r.git/ fallo; tambien https://b:secret2@h2/r2.git/ dio 500";
        let out = redact_git_stderr(s, "");
        assert_eq!(out.matches("[git-url-redacted]").count(), 2, "{}", out);
        assert!(!out.contains("secret1") && !out.contains("secret2"));
        assert!(!out.contains("h1") && !out.contains("h2"));
    }

    #[test]
    fn url_sin_credenciales_intacta_y_texto_alrededor() {
        let s = "info: redirected to https://example.com/orig/repo.git/ (sin creds)";
        assert_eq!(redact_git_stderr(s, ""), s);
        // URL sin creds seguida de otra con creds: solo la segunda se enmascara
        let s2 = "see https://plain.example.com/x and https://u:p@secret.example.com/y";
        let out = redact_git_stderr(s2, "");
        assert!(out.contains("https://plain.example.com/x"), "{}", out);
        assert!(out.contains("[git-url-redacted]"), "{}", out);
        assert!(!out.contains("secret.example.com"), "{}", out);
    }
    #[test]
    fn stderr_se_trunca_en_frontera_utf8() {
        // 499 bytes ASCII + un carácter de 3 bytes: el corte a 500 caería
        // dentro del carácter; debe retroceder a frontera sin panic.
        let body = format!("{}{}", "x".repeat(499), "→→→ filtrado");
        let out = stderr_resumen(&salida_con_stderr(&body), "");
        assert!(
            out.len() <= 500,
            "stderr truncado a 500 bytes: {}",
            out.len()
        );
        assert!(
            out.starts_with("x".repeat(495).as_str()),
            "contenido conservado"
        );
    }

    #[test]
    fn token_que_cruza_el_limite_de_500_bytes_no_deja_restos() {
        // El token empieza en el byte 495 y termina pasados los 500: si se
        // truncara antes de redactar, quedaría un prefijo visible.
        let token = "ghp_QzX7mK2vN9aR4tW8";
        let body = format!("{}{} cola", "x".repeat(495), token);
        let out = stderr_resumen(&salida_con_stderr(&body), token);
        assert!(out.len() <= 500, "stderr truncado: {}", out.len());
        // Ningún fragmento del token de 4 o más caracteres puede sobrevivir.
        for start in 0..token.len() {
            for end in (start + 4)..=token.len() {
                let fragment = &token[start..end];
                assert!(
                    !out.contains(fragment),
                    "fragmento del token visible {fragment:?}: {out:?}"
                );
            }
        }
    }
}
