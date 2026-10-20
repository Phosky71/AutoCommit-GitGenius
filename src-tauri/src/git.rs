use std::ffi::OsStr;
use std::process::{Command, Output};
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
// Consumido cuando run_commit_internal migre al helper (siguiente commit).
#[allow(dead_code)]
pub const GIT_DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

/// Timeout de `git push`: puede arrastrar cientos de MB por red.
#[allow(dead_code)]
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
// Se consume en el commit de migración de run_commit_internal (AUD-007 fase 1).
#[allow(dead_code)]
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

    ejecutar_con_timeout(cmd, timeout, &nombre).await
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

// FIX AUD-006: construcción única de la URL de remoto con token inyectado.
// Antes había dos implementaciones divergentes: git.rs descartaba las
// credenciales previas de la URL (`usuario@` / `usuario:pass@`) y
// confirm_commit hacía un `replacen("https://", ...)` que con un remoto
// `https://usuario@host/...` producía una URL malformada
// (`https://token@usuario@host/...`) y un push roto solo en el flujo manual.
//
/// Devuelve `Some(url)` solo cuando conviene inyectar el token (remoto `https://`
/// y token no vacío); `None` en cualquier otro caso (ssh:/file:/git://, sin
/// esquema, token vacío o blanco) — el que llama conserva la URL original.
/// Si la URL ya traía credenciales se descartan antes de inyectar las
/// nuestras (el host de una URL https no contiene '@', por lo que el primer
/// '@' marca el fin de las credenciales previas).
pub fn build_authenticated_remote(url: &str, token: &str) -> Option<String> {
    let token = token.trim();
    if token.is_empty() || !url.starts_with("https://") {
        return None;
    }
    let without_scheme = &url["https://".len()..];
    let host_and_path = match without_scheme.find('@') {
        Some(idx) => &without_scheme[idx + 1..],
        None => without_scheme,
    };
    if host_and_path.is_empty() {
        return None; // "https://" sin host: no hay destino ni que inyectar
    }
    Some(format!("https://{}@{}", token, host_and_path))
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
    use super::build_authenticated_remote as b;

    #[test]
    fn https_normal_inyecta_el_token() {
        assert_eq!(
            b("https://github.com/orig/repo.git", "tokento"),
            Some("https://tokento@github.com/orig/repo.git".to_string())
        );
    }

    #[test]
    fn https_con_usuario_previo_las_descarta_y_no_duplica_credenciales() {
        // BUG AUD-006: con usuario previo el replacen producía
        // "https://token@usuario@host/..." malformada.
        assert_eq!(
            b("https://usuario@github.com/orig/repo.git", "tokento"),
            Some("https://tokento@github.com/orig/repo.git".to_string())
        );
        assert_eq!(
            b(
                "https://usuario:contrasena@github.com/orig/repo.git",
                "tokento"
            ),
            Some("https://tokento@github.com/orig/repo.git".to_string())
        );
    }

    #[test]
    fn token_con_blancos_se_recorta() {
        assert_eq!(
            b("https://github.com/orig/repo.git", "  tokento  "),
            Some("https://tokento@github.com/orig/repo.git".to_string())
        );
    }

    #[test]
    fn token_vacio_o_blanco_no_inyecta_nada() {
        assert_eq!(b("https://github.com/orig/repo.git", ""), None);
        assert_eq!(b("https://github.com/orig/repo.git", "   "), None);
    }

    #[test]
    fn urls_sin_https_se_devuelven_intactas_como_none() {
        // ssh://, file:// y git:// no van por https: ninguna inyección
        assert_eq!(b("git@github.com:orig/repo.git", "tokento"), None);
        assert_eq!(b("ssh://git@github.com/orig/repo.git", "tokento"), None);
        assert_eq!(b("file:///C:/remoto.git", "tokento"), None);
        assert_eq!(b("git://github.com/orig/repo.git", "tokento"), None);
        assert_eq!(b("http://github.com/orig/repo.git", "tokento"), None);
        assert_eq!(b("", "tokento"), None);
    }

    #[test]
    fn la_url_construida_nunca_arrastro_credenciales_previas() {
        // El helper solo construye la URL; los mensajes de error del push son
        // literales sin URL (se comprueba de punta a punta en flow_tests::
        // push_con_credenciales_previas_no_filtran_el_token). Aquí se cubre
        // por contrato que ningún resultado arrastra las credenciales viejas.
        for url in [
            "https://usuario@github.com/orig/repo.git",
            "https://usuario:pass@github.com/orig/repo.git",
        ] {
            let out = b(url, "tokento").expect("https con token");
            assert!(out.starts_with("https://tokento@"), "{}", out);
            assert!(!out.contains("@usuario"), "{}", out);
            assert!(!out.contains("usuario:pass"), "{}", out);
        }
    }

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
        // FIX AUD-012: nombres inválidos no llegan a git (defensa además del
        // separador `--`, para config.json editado a mano)
        } else if !is_valid_ref_name(push_remote) || !is_valid_ref_name(push_branch) {
            clean_message = format!(
                "{} (⚠️ Push skipped: invalid remote or branch name)",
                clean_message
            );
        } else {
            let mut push_args = Vec::new();
            let mut target_remote = push_remote.to_string();

            // Usamos vec! para evitar el error [E0282]
            let remote_args = vec!["remote", "get-url", "--", push_remote];
            if let Ok(out) = git_command(path).args(&remote_args).output() {
                // (o sin .await si dejaste el síncrono)
                let url = String::from_utf8_lossy(&out.stdout).trim().to_string();
                // FIX AUD-006: construcción única de la URL con token (gestiona
                // credenciales previas y esquemas no https de forma idéntica
                // al flujo manual de confirm_commit).
                if let Some(con_token) = build_authenticated_remote(&url, git_token) {
                    target_remote = con_token;
                    push_args.push("-c".to_string());
                    push_args.push("credential.helper=".to_string());
                }
            }

            push_args.push("push".to_string());
            push_args.push(target_remote);
            // FIX AUD-012: separador de fin de opciones, la rama no puede
            // interpretarse como flag de git
            push_args.push("--".to_string());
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
