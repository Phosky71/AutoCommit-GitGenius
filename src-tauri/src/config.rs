use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use keyring::Entry;

pub type Result<T> = std::result::Result<T, String>;

// ---------- PROVIDERS ----------

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum LlmProvider {
    #[default]
    LmStudio,
    Ollama,
    LocalAi,
    Custom,
    OpenAi,
    Groq,
    Gemini,
    Anthropic,
    Mistral,
    Together,
    OpenRouter,
}

impl LlmProvider {
    pub fn default_base_url(&self) -> &'static str {
        match self {
            LlmProvider::LmStudio => "http://localhost:1234/v1",
            LlmProvider::Ollama => "http://localhost:11434/v1",
            LlmProvider::LocalAi => "http://localhost:8080/v1",
            LlmProvider::Custom => "http://localhost:8000/v1",
            LlmProvider::OpenAi => "https://api.openai.com/v1",
            LlmProvider::Groq => "https://api.groq.com/openai/v1",
            LlmProvider::Gemini => "https://generativelanguage.googleapis.com/v1beta/openai",
            LlmProvider::Anthropic => "https://api.anthropic.com/v1",
            LlmProvider::Mistral => "https://api.mistral.ai/v1",
            LlmProvider::Together => "https://api.together.xyz/v1",
            LlmProvider::OpenRouter => "https://openrouter.ai/api/v1",
        }
    }
    pub fn default_model(&self) -> &'static str {
        match self {
            LlmProvider::LmStudio => "local-model",
            LlmProvider::Ollama => "llama3.2",
            LlmProvider::LocalAi => "gpt-4",
            LlmProvider::Custom => "local-model",
            LlmProvider::OpenAi => "gpt-4o-mini",
            LlmProvider::Groq => "llama-3.3-70b-versatile",
            LlmProvider::Gemini => "gemini-2.0-flash",
            LlmProvider::Anthropic => "claude-3-5-haiku-20241022",
            LlmProvider::Mistral => "mistral-small-latest",
            LlmProvider::Together => "meta-llama/Llama-3-8b-chat-hf",
            LlmProvider::OpenRouter => "openai/gpt-4o-mini",
        }
    }
    pub fn requires_api_key(&self) -> bool {
        matches!(
            self,
            LlmProvider::OpenAi
                | LlmProvider::Groq
                | LlmProvider::Gemini
                | LlmProvider::Anthropic
                | LlmProvider::Mistral
                | LlmProvider::Together
                | LlmProvider::OpenRouter
        )
    }
    pub fn is_anthropic(&self) -> bool {
        *self == LlmProvider::Anthropic
    }
}

/// Decide si el diff puede salir del equipo. No basta el enum del proveedor:
/// `Custom` puede apuntar a un endpoint cloud y los proveedores locales pueden
/// llevar una API key. Si no se puede interpretar la URL, se asume remoto.
pub fn sends_diff_off_device(provider: &LlmProvider, base_url: &str, api_key: &str) -> bool {
    provider.requires_api_key()
        || !api_key.trim().is_empty()
        || !base_url_host(base_url)
            .map(host_is_loopback)
            .unwrap_or(false)
}

/// Extrae el host de una URL http(s) sin aceptar atajos por substring. Los
/// userinfo se descartan por el último `@` y el puerto solo se elimina cuando
/// es numérico; un host con puerto no numérico se considera remoto.
fn base_url_host(base_url: &str) -> Option<&str> {
    let trimmed = base_url.trim();
    let (scheme, rest) = trimmed.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }

    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.chars().any(|c| c.is_whitespace() || c == '\\') {
        return None;
    }

    let authority = authority
        .rsplit_once('@')
        .map(|(_, host)| host)
        .unwrap_or(authority);
    if authority.is_empty() {
        return None;
    }

    if let Some(after_open) = authority.strip_prefix('[') {
        let close = after_open.find(']')?;
        let host = &after_open[..close];
        let after = &after_open[close + 1..];
        if !after.is_empty() {
            let port = after.strip_prefix(':')?;
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        }
        return Some(host);
    }

    // IPv6 sin corchetes: no tiene puerto separable de forma fiable.
    if authority.matches(':').count() > 1 {
        return Some(authority);
    }

    if let Some((host, port)) = authority.rsplit_once(':') {
        if host.is_empty() {
            return None;
        }
        if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
            return Some(host);
        }
    }

    Some(authority)
}

fn host_is_loopback(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

// ---------- SMART MODE ----------

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SmartMode {
    Always,
    #[default]
    Smart,
    Never,
}

// ---------- MULTI-REPO ----------

pub fn calculate_hash<T: Hash>(t: &T) -> u64 {
    let mut s = DefaultHasher::new();
    t.hash(&mut s);
    s.finish()
}

fn default_trigger_mode() -> String {
    "interval".to_string()
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RepoEntry {
    pub id: String,
    pub path: String,
    #[serde(default = "default_trigger_mode")]
    pub trigger_mode: String,
    #[serde(skip)]
    pub last_checked_diff_hash: u64,
    pub interval_minutes: u64,
    #[serde(default)]
    pub timer_enabled: bool,
    #[serde(default)]
    pub pinned: bool,
    pub enabled: bool,
    pub push_enabled: bool,
    pub push_remote: String,
    pub push_branch: String,
    pub commit_prefix: String,
    pub last_commit_time: u64,
    pub cooldown_minutes: u64,
    // FIX AUD-009: aprobación HITL en curso para este repo (bloquea el siguiente
    // tick del timer hasta que se confirme o descarte). Se persiste para que
    // configs antiguas sin este campo sigan deserializando.
    #[serde(default)]
    pub pending_approval: bool,
}

// ---------- HISTORY ----------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CommitHistoryEntry {
    pub timestamp: u64,
    pub repo_path: String,
    pub message: String,
    pub used_llm: bool,
    pub files_changed: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub estimated_tokens: usize,
}

// ---------- CONFIG ----------

#[derive(Serialize, Deserialize, Clone)]
pub struct AppConfig {
    // LEGACY (AUD-026): el flujo single-repo original fue sustituido por
    // `repos[]`. Estos campos se conservan serializados para no romper
    // config.json antiguos; la lógica nueva no debe usarlos.
    pub repo_path: String,
    pub auto_commit_enabled: bool,
    pub interval_minutes: u64,
    pub auto_start: bool,
    pub provider: LlmProvider,
    pub llm_base_url: String,
    pub llm_model_name: String,
    pub llm_api_key: String,
    // AUD-021: límite de tokens de salida del LLM (64..=4096). El default
    // mantiene compatibilidad con config.json antiguos sin este campo.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    pub smart_mode: SmartMode,
    pub smart_threshold_lines: u64,
    pub push_enabled: bool,
    pub push_remote: String,
    pub push_branch: String,
    pub commit_prefix: String,
    pub cooldown_minutes: u64,
    pub human_in_the_loop: bool,

    // FIX 1: Se añade #[serde(default)] para que los viejos config.json no fallen al cargar
    #[serde(default)]
    pub git_token: String,

    #[serde(default = "default_theme")]
    pub theme: String,
    pub last_successful_commit: u64,
    pub repos: Vec<RepoEntry>,
    pub commit_history: Vec<CommitHistoryEntry>,
}

fn default_theme() -> String {
    "dark".to_string()
}

fn default_max_tokens() -> u32 {
    512
}

pub const MIN_MAX_TOKENS: u32 = 64;
pub const MAX_MAX_TOKENS: u32 = 4096;

impl Default for AppConfig {
    fn default() -> Self {
        let provider = LlmProvider::default();
        Self {
            repo_path: String::new(),
            auto_commit_enabled: false,
            interval_minutes: 30,
            auto_start: false,
            llm_base_url: provider.default_base_url().to_string(),
            llm_model_name: provider.default_model().to_string(),
            llm_api_key: String::new(),
            max_tokens: default_max_tokens(),
            provider,
            smart_mode: SmartMode::default(),
            smart_threshold_lines: 10,
            push_enabled: true,
            push_remote: "origin".to_string(),
            push_branch: "main".to_string(),
            commit_prefix: String::new(),
            cooldown_minutes: 5,
            human_in_the_loop: true,
            git_token: String::new(), // Nuevo campo
            theme: "dark".to_string(),
            last_successful_commit: 0,
            repos: Vec::new(),
            commit_history: Vec::new(),
        }
    }
}

// ---------- STATE ----------

// FIX AUD-008: mapa de exclusión por repo — path → lock por repositorio
pub type InFlightMap = HashMap<String, Arc<tokio::sync::Mutex<()>>>;

pub struct AppState {
    pub config: Arc<Mutex<AppConfig>>,
    pub timer_running: Arc<Mutex<bool>>,
    // FIX AUD-008: exclusión mutua por repositorio entre el timer y el commit
    // manual. Mapa path → lock; se crean locks bajo demanda. El std Mutex solo
    // protege el mapa (jamás se mantiene durante I/O); el tokio Mutex sí puede
    // sostenerse a través de .await sin bloquear threads.
    pub in_flight: Arc<Mutex<InFlightMap>>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            config: Arc::new(Mutex::new(AppConfig::default())),
            timer_running: Arc::new(Mutex::new(false)),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl AppState {
    /// FIX AUD-008: adquiere el slot de exclusión mutua del repositorio dado.
    /// El guard (OwnedMutexGuard) debe mantenerse vivo hasta el final de la
    /// operación de commit (timer o manual).
    pub async fn acquire_repo_slot(
        &self,
        path: &str,
    ) -> std::result::Result<tokio::sync::OwnedMutexGuard<()>, String> {
        acquire_repo_slot_from_map(&self.in_flight, path).await
    }
}

/// FIX AUD-008: variante usable desde el timer (State no es 'static, así que
/// el spawn del timer captura solo el Arc del mapa de exclusión).
pub async fn acquire_repo_slot_from_map(
    in_flight: &Arc<Mutex<InFlightMap>>,
    path: &str,
) -> std::result::Result<tokio::sync::OwnedMutexGuard<()>, String> {
    let entry = {
        let mut map = in_flight.lock().map_err(|e| e.to_string())?;
        map.entry(path.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    };
    let guard = entry.clone().lock_owned().await;
    Ok(guard)
}

// ---------- PUBLIC TYPES ----------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DiffStatsPublic {
    pub files_changed: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub estimated_tokens: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PendingCommit {
    #[serde(default)]
    pub repo_path: String,
    pub message: String,
    pub used_llm: bool,
    pub diff_stats: DiffStatsPublic,
    pub diff_preview: String,
    pub files_changed_list: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CommitResult {
    #[serde(default)]
    pub repo_path: String,
    pub message: String,
    pub used_llm: bool,
    pub diff_stats: Option<DiffStatsPublic>,
    pub pending_approval: Option<PendingCommit>,
}

// ---------- HELPERS ----------

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn sanitize_timestamp(ts: u64) -> u64 {
    let now = now_unix();
    if ts > now + 60 {
        0
    } else {
        ts
    }
}

// ---------- CONFIG PATH OVERRIDE (solo tests) ----------
// Permite que los tests de integración persistan la config en un directorio
// temporal. Nunca se activa en producción (solo lo llama el código de test),
// y evita por completo tocar el config.json real del usuario.
#[cfg(test)]
static CONFIG_PATH_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);

#[cfg(test)]
#[doc(hidden)]
pub fn set_config_path_override(path: PathBuf) -> std::result::Result<(), String> {
    let mut guard = CONFIG_PATH_OVERRIDE.lock().map_err(|e| e.to_string())?;
    *guard = Some(path);
    Ok(())
}

#[cfg(test)]
#[doc(hidden)]
pub fn clear_config_path_override() {
    if let Ok(mut guard) = CONFIG_PATH_OVERRIDE.lock() {
        *guard = None;
    }
}

/// FIX AUD-009: marca (o limpia) la aprobación pendiente de un repositorio.
/// Devuelve true si el repo existe en la configuración y se ha actualizado.
pub fn set_pending_approval(config: &mut AppConfig, repo_path: &str, value: bool) -> bool {
    if let Some(r) = config.repos.iter_mut().find(|r| r.path == repo_path) {
        r.pending_approval = value;
        true
    } else {
        false
    }
}

pub fn get_config_path() -> Result<PathBuf> {
    // Solo tests: ruta alternativa de configuración (nunca en producción)
    #[cfg(test)]
    {
        let override_path = {
            let guard = CONFIG_PATH_OVERRIDE.lock().map_err(|e| e.to_string())?;
            guard.clone()
        };
        if let Some(p) = override_path {
            if let Some(dir) = p.parent() {
                fs::create_dir_all(dir).map_err(|e| format!("Create dir error: {}", e))?;
            }
            return Ok(p);
        }
    }

    let mut path =
        dirs::config_dir().ok_or_else(|| "Failed to get config directory".to_string())?;
    path.push("auto-commit-app");
    fs::create_dir_all(&path).map_err(|e| format!("Create dir error: {}", e))?;
    path.push("config.json");
    Ok(path)
}

pub fn persist_config(config: &AppConfig) -> Result<()> {
    let path = get_config_path()?;
    let mut temp_path = path.clone();
    temp_path.set_extension("tmp");

    let json = serde_json::to_string_pretty(config)
        .map_err(|e| format!("JSON serialization error: {}", e))?;

    fs::write(&temp_path, json).map_err(|e| format!("Write error: {}", e))?;
    fs::rename(&temp_path, &path).map_err(|e| format!("Rename error: {}", e))?;

    Ok(())
}

// ---------- FIX AUD-007: persistencia fuera del worker async ----------

/// Serializa las escrituras en disco ENTRE comandos async con el lock de
/// config ya soltado: dos persists en competencia terminan en orden (el último
/// en procesarse deja el último snapshot; cada snapshot es autoconsistente,
/// tomado bajo el lock de config). NOTA de disciplina: si un comando A muta
/// y persiste y después un comando B muta y persiste, B se procesa tras A y
/// su snapshot contiene ya las mutaciones de A.
static PERSIST_WRITE_LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();

/// Persistencia async de un snapshot ya capturado bajo el lock de config.
/// La escritura atómica (tmp + rename) corre en el pool de bloqueo de Tokio
/// (spawn_blocking): `persist_config` y su lógica NO cambian, solo deja de
/// bloquear al worker async.
pub async fn persist_snapshot_async(snapshot: AppConfig) -> Result<()> {
    let lock = PERSIST_WRITE_LOCK.get_or_init(|| tokio::sync::Mutex::new(()));
    let _guard = lock.lock().await;
    tokio::task::spawn_blocking(move || persist_config(&snapshot))
        .await
        .map_err(|e| format!("persist join error: {e}"))?
}

/// Lógica de mutación compartida con el patrón async
/// (mutar bajo lock → snapshot → persistir fuera del hilo). Sin cambios de
/// comportamiento (retención de 1000 entradas + last_successful_commit).
pub fn apply_history_entry(config: &mut AppConfig, entry: CommitHistoryEntry) {
    config.commit_history.push(entry);

    if config.commit_history.len() > 1000 {
        let excess = config.commit_history.len() - 1000;
        config.commit_history.drain(0..excess);
    }

    config.last_successful_commit = now_unix();
}

// ---------- KEYRING (AUD-024) ----------

const KEYRING_SERVICE: &str = "auto-commit-app";

/// Clave del llavero para la API key del LLM.
fn keyring_api_key_entry() -> Entry {
    Entry::new(KEYRING_SERVICE, "llm_api_key")
}

/// Clave del llavero para el Git token.
fn keyring_git_token_entry() -> Entry {
    Entry::new(KEYRING_SERVICE, "git_token")
}

/// Guarda la API key en el llavero del SO. Si falla, devuelve error pero no hace panic.
pub fn keyring_set_api_key(key: &str) -> Result<()> {
    let entry = keyring_api_key_entry();
    if key.is_empty() {
        let _ = entry.delete_password();
        Ok(())
    } else {
        entry.set_password(key).map_err(|e| format!("Keyring set api_key error: {e}"))
    }
}

/// Obtiene la API key del llavero del SO. Si no existe o falla, devuelve String vacía.
pub fn keyring_get_api_key() -> String {
    let entry = keyring_api_key_entry();
    entry.get_password().map_err(|e| format!("Keyring get api_key error: {e}")).unwrap_or_default()
}

/// Guarda el Git token en el llavero del SO. Si falla, devuelve error pero no hace panic.
pub fn keyring_set_git_token(token: &str) -> Result<()> {
    let entry = keyring_git_token_entry();
    if token.is_empty() {
        let _ = entry.delete_password();
        Ok(())
    } else {
        entry.set_password(token).map_err(|e| format!("Keyring set git_token error: {e}"))
    }
}

/// Obtiene el Git token del llavero del SO. Si no existe o falla, devuelve String vacía.
pub fn keyring_get_git_token() -> String {
    let entry = keyring_git_token_entry();
    entry.get_password().map_err(|e| format!("Keyring get git_token error: {e}")).unwrap_or_default()
}

/// Migra secretos desde config.json al llavero del SO.
/// Devuelve (api_key_migrated, git_token_migrated, error_msg_if_any).
/// Si el llavero no está disponible, deja los secretos en config.json y avisa.
pub fn migrate_secrets_to_keyring(config: &mut AppConfig) -> (bool, bool, Option<String>) {
    let mut api_key_migrated = false;
    let mut git_token_migrated = false;
    let mut warning = None;

    // Intentar migrar API key
    if !config.llm_api_key.is_empty() {
        match keyring_set_api_key(&config.llm_api_key) {
            Ok(()) => {
                config.llm_api_key.clear();
                api_key_migrated = true;
            }
            Err(e) => {
                warning = Some(format!("Keyring unavailable for API key (fallback to file): {e}"));
            }
        }
    }

    // Intentar migrar Git token
    if !config.git_token.is_empty() {
        match keyring_set_git_token(&config.git_token) {
            Ok(()) => {
                config.git_token.clear();
                git_token_migrated = true;
            }
            Err(e) => {
                warning = Some(format!("Keyring unavailable for Git token (fallback to file): {e}"));
            }
        }
    }

    (api_key_migrated, git_token_migrated, warning)
}

/// Carga secretos desde el llavero al config en memoria (no persiste en JSON).
/// Se llama al arrancar la app para poblar los campos en memoria.
pub fn load_secrets_from_keyring(config: &mut AppConfig) {
    // Solo cargar si el campo en JSON está vacío (placeholder)
    if config.llm_api_key.is_empty() {
        config.llm_api_key = keyring_get_api_key();
    }
    if config.git_token.is_empty() {
        config.git_token = keyring_get_git_token();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // FIX AUD-002: retrocompatibilidad de config.json — un PendingCommit guardado
    // antes de añadir repo_path debe seguir deserializando (#[serde(default)]).
    #[test]
    fn pending_commit_without_repo_path_deserializes() {
        let json = r#"{"message":"m","used_llm":true,
            "diff_stats":{"files_changed":1,"insertions":2,"deletions":0,"estimated_tokens":10},
            "diff_preview":"d","files_changed_list":["a.rs"]}"#;
        let p: PendingCommit = serde_json::from_str(json).expect("deser old payload");
        assert_eq!(p.repo_path, "");
        assert_eq!(p.message, "m");
    }

    // AUD-039: la decisión de enviar fuera del equipo depende del endpoint y de
    // la clave, no solo del enum del proveedor. Los hosts engañosos deben caer
    // siempre del lado conservador (remoto).
    #[test]
    fn sends_diff_off_device_usa_endpoint_y_clave() {
        let casos = [
            (LlmProvider::OpenAi, "http://127.0.0.1:9/v1", "", true),
            (
                LlmProvider::Custom,
                "http://127.0.0.1:8000/v1",
                "st-fake",
                true,
            ),
            (LlmProvider::Custom, "http://localhost:8000/v1", "", false),
            (
                LlmProvider::Custom,
                "http://localhost:8000/v1",
                "   ",
                false,
            ),
            (LlmProvider::Custom, "https://api.example.test/v1", "", true),
            (LlmProvider::Ollama, "http://localhost:11434/v1", "", false),
            (
                LlmProvider::Ollama,
                "http://192.168.1.50:11434/v1",
                "",
                true,
            ),
            (
                LlmProvider::Custom,
                "http://localhost.evil.com/v1",
                "",
                true,
            ),
            (
                LlmProvider::Custom,
                "http://127.0.0.1.evil.com/v1",
                "",
                true,
            ),
            (
                LlmProvider::Custom,
                "http://user:pass@127.0.0.1:1234/v1",
                "",
                false,
            ),
            (LlmProvider::Custom, "http://127.0.0.2:9999/v1", "", false),
            (LlmProvider::Custom, "http://128.0.0.1/v1", "", true),
            (LlmProvider::Custom, "http://[::1]:11434/v1", "", false),
            (
                LlmProvider::Custom,
                "https://[0:0:0:0:0:0:0:1]/v1",
                "",
                false,
            ),
            (LlmProvider::Custom, "http://[::1].evil.com/v1", "", true),
            (LlmProvider::Custom, "http://[::1]evil/v1", "", true),
            (LlmProvider::Custom, "http://localhost:abc/v1", "", true),
            (LlmProvider::Custom, "not-a-url", "", true),
            (LlmProvider::Custom, "http://LOCALHOST:8000/v1", "", false),
        ];
        for (provider, base_url, api_key, esperado) in casos {
            assert_eq!(
                sends_diff_off_device(&provider, base_url, api_key),
                esperado,
                "{provider:?} {base_url:?} key={api_key:?}"
            );
        }
    }

    // AUD-021: config.json antiguos sin max_tokens cargan con el default 512.
    #[test]
    fn app_config_without_max_tokens_uses_512() {
        let mut valor = serde_json::to_value(AppConfig::default()).unwrap();
        valor.as_object_mut().unwrap().remove("max_tokens");
        let cfg: AppConfig = serde_json::from_value(valor).expect("deser config antigua");
        assert_eq!(cfg.max_tokens, 512);
    }

    #[test]
    fn pending_commit_with_repo_path_deserializes() {
        let json = r#"{"repo_path":"/repo","message":"m","used_llm":false,
            "diff_stats":{"files_changed":0,"insertions":0,"deletions":0,"estimated_tokens":0},
            "diff_preview":"","files_changed_list":[]}"#;
        let p: PendingCommit = serde_json::from_str(json).expect("deser new payload");
        assert_eq!(p.repo_path, "/repo");
    }

    #[test]
    fn tauri_conf_csp_no_null_ni_unsafe_eval_ni_comodines() {
        let conf = include_str!("../tauri.conf.json");
        // csp no es null
        assert!(!conf.contains("\"csp\": null"), "csp no debe ser null");
        // extraer el valor de csp
        let start = conf.find("\"csp\":").expect("csp presente");
        let val = &conf[start..];
        let _q1 = val.find('"').unwrap() + 1; // skip key
                                              // El valor está entre comillas después de "csp":
        let after = &val[val.find(':').unwrap() + 1..].trim_start();
        assert!(after.starts_with('"'), "csp debe ser string");
        let end = after[1..].find('"').unwrap() + 1;
        let csp = &after[1..end + 1];
        assert!(!csp.contains("unsafe-eval"), "sin unsafe-eval: {}", csp);
        // sin comodines '*' sueltos (permitimos data: que no es *)
        assert!(
            !csp.split_whitespace().any(|t| t == "*"),
            "sin comodín *: {}",
            csp
        );
    }

    fn all_llm_providers() -> Vec<LlmProvider> {
        vec![
            LlmProvider::LmStudio,
            LlmProvider::Ollama,
            LlmProvider::LocalAi,
            LlmProvider::Custom,
            LlmProvider::OpenAi,
            LlmProvider::Groq,
            LlmProvider::Gemini,
            LlmProvider::Anthropic,
            LlmProvider::Mistral,
            LlmProvider::Together,
            LlmProvider::OpenRouter,
        ]
    }

    // FIX AUD-014: el select cfg-provider de la UI debe listar las mismas
    // variantes que el enum LlmProvider (identificador serializado snake_case)
    // y en el mismo orden. Si se añade una variante nueva al enum, el match de
    // exhaustividad deja de compilar y obliga a actualizar la lista anterior.
    #[test]
    fn provider_dropdown_matches_llm_provider_enum() {
        fn exhaustive(_p: &LlmProvider) {
            match _p {
                LlmProvider::LmStudio
                | LlmProvider::Ollama
                | LlmProvider::LocalAi
                | LlmProvider::Custom
                | LlmProvider::OpenAi
                | LlmProvider::Groq
                | LlmProvider::Gemini
                | LlmProvider::Anthropic
                | LlmProvider::Mistral
                | LlmProvider::Together
                | LlmProvider::OpenRouter => {}
            }
        }

        let html = include_str!("../../frontend/index.html");
        let start = html
            .rfind("<select id=\"cfg-provider\"")
            .expect("index.html debe contener el select cfg-provider");
        let end = html[start..]
            .find("</select>")
            .expect("el select cfg-provider debe cerrarse");
        let block = &html[start..start + end];

        // values de las <option> en el orden en que aparecen en el HTML
        let mut options: Vec<String> = Vec::new();
        let mut rest = block;
        while let Some(pos) = rest.find("value=\"") {
            rest = &rest[pos + "value=\"".len()..];
            let close = rest.find('"').expect("atributo value cerrado");
            options.push(rest[..close].to_string());
            rest = &rest[close + 1..];
        }

        let expected: Vec<String> = all_llm_providers()
            .iter()
            .map(|p| {
                exhaustive(p); // garantiza que la lista cubra TODAS las variantes
                serde_json::to_string(p)
                    .unwrap()
                    .trim_matches('"')
                    .to_string()
            })
            .collect();

        assert_eq!(
            options, expected,
            "el select de proveedores debe contener los mismos valores y orden que el enum LlmProvider"
        );
    }
}
