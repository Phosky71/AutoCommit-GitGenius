use once_cell::sync::Lazy;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

use crate::config::{LlmProvider, Result};

// AÑADIDO: Configurar un timeout global para el cliente HTTP.
// Si un LLM local se queda colgado, no bloqueará el hilo de Tokio de Tauri indefinidamente.
pub static HTTP_CLIENT: Lazy<Client> = Lazy::new(|| {
    Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .expect("Failed to build HTTP client")
});

pub const SYSTEM_PROMPT: &str = r#"
You are an expert developer and a strict Git commit message generator.
Analyze the diff and generate a comprehensive commit message using the Conventional Commits standard.

RULES:
1. The FIRST LINE must be the title: <type>(<scope>): <description> (under 72 characters).
2. Valid types: feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert.
3. The title description MUST focus on the WHY and the IMPACT of the change.
4. If multiple files/modules are changed, you MUST add a blank line after the title, followed by a bulleted list explaining what was changed in each file/module.
5. NEVER wrap the output in quotes, backticks, code blocks, or markdown (```).
6. NEVER output conversational text like "Here is your message".

EXPECTED OUTPUT FORMAT:
feat(settings): add git PAT input to enable silent background push

- src/config.rs: add git_token field to AppConfig state
- src/git.rs: pass the git token via GIT_CONFIG_* and push by remote name
- js/settings.js: add UI input to securely save and load the token
"#;

// ---------- AUD-022: GUARDA DE SECRETOS ANTES DE UN LLM CLOUD ----------

/// Prefijo estable del error/evento de la guarda. El timer lo usa para avisar
/// al frontend sin confundirlo con un fallo de red.
pub const SECRET_GUARD_PREFIX: &str = "Secret guard:";

/// Hallazgo saneado: solo el tipo de patrón y el fichero. Nunca el valor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretFinding {
    pub pattern: String,
    pub file: String,
}

/// Escanea un diff en busca de secretos verosímiles y de rutas sensibles.
/// No registra ni devuelve el valor encontrado: solo el tipo y el fichero.
/// Se usa únicamente antes de enviar diffs a proveedores que requieren API key.
pub fn scan_diff_for_secrets(diff: &str) -> Vec<SecretFinding> {
    let mut findings = Vec::new();
    let mut current_file = "(unknown)".to_string();

    for line in diff.lines() {
        if let Some(file) = file_from_diff_git_line(line) {
            current_file = file.to_string();
            if let Some(pattern) = sensitive_file_pattern(&current_file) {
                push_finding(&mut findings, pattern, &current_file);
            }
        }
        if let Some(file) = file_from_path_header(line) {
            current_file = file.to_string();
            if let Some(pattern) = sensitive_file_pattern(&current_file) {
                push_finding(&mut findings, pattern, &current_file);
            }
        }

        if let Some(pattern) = secret_pattern_in_line(line) {
            push_finding(&mut findings, pattern, &current_file);
        }
    }

    findings
}

/// Mensaje seguro para UI/log: únicamente tipos y ficheros.
pub fn secret_guard_message(findings: &[SecretFinding]) -> String {
    let detalle = findings
        .iter()
        .map(|f| format!("{} in {}", f.pattern, f.file))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{} diff not sent to cloud LLM ({}). Review or remove the secret before enabling AI.",
        SECRET_GUARD_PREFIX, detalle
    )
}

fn push_finding(findings: &mut Vec<SecretFinding>, pattern: &str, file: &str) {
    if !findings
        .iter()
        .any(|f| f.pattern == pattern && f.file == file)
    {
        findings.push(SecretFinding {
            pattern: pattern.to_string(),
            file: file.to_string(),
        });
    }
}

fn file_from_diff_git_line(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("diff --git ")?;
    let pos = rest.find(" b/")?;
    Some(&rest[pos + 3..])
}

fn file_from_path_header(line: &str) -> Option<&str> {
    line.strip_prefix("+++ b/")
        .or_else(|| line.strip_prefix("--- a/"))
}

fn sensitive_file_pattern(file: &str) -> Option<&'static str> {
    let name = file.rsplit('/').next().unwrap_or(file).to_ascii_lowercase();
    if name == ".env" || name.starts_with(".env.") {
        Some("sensitive .env file")
    } else if name.ends_with(".pem") || name.ends_with(".key") {
        Some("sensitive key file")
    } else if name.starts_with("id_rsa") {
        Some("sensitive id_rsa file")
    } else if name == ".npmrc" {
        Some("sensitive .npmrc file")
    } else {
        None
    }
}

fn secret_pattern_in_line(line: &str) -> Option<&'static str> {
    if line.contains("-----BEGIN") && line.contains("PRIVATE KEY-----") {
        return Some("private key PEM block");
    }
    if prefixed_token(line, "ghp_", 16) {
        return Some("GitHub token (ghp_)");
    }
    if prefixed_token(line, "github_pat_", 16) {
        return Some("GitHub fine-grained token (github_pat_)");
    }
    if prefixed_token(line, "sk-", 16) {
        return Some("API secret key (sk-)");
    }
    if prefixed_token(line, "akia", 12) {
        return Some("AWS access key (AKIA)");
    }
    if prefixed_token(line, "xox", 8) {
        return Some("Slack token (xox)");
    }
    if sensitive_assignment(line) {
        return Some("long secret assignment");
    }
    None
}

fn prefixed_token(line: &str, prefix: &str, min_tail: usize) -> bool {
    let lower = line.to_ascii_lowercase();
    let needle = prefix.to_ascii_lowercase();
    let mut start = 0;
    while let Some(pos) = lower[start..].find(&needle) {
        let at = start + pos;
        let tail = &line[at + needle.len()..];
        let count = tail
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .count();
        if count >= min_tail {
            return true;
        }
        start = at + needle.len();
    }
    false
}

fn sensitive_assignment(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let keys = [
        "api_key", "api-key", "apikey", "secret", "token", "password",
    ];
    for key in keys {
        let mut start = 0;
        while let Some(pos) = lower[start..].find(key) {
            let at = start + pos;
            let boundary_ok = at == 0
                || !matches!(
                    lower.as_bytes()[at - 1],
                    b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'
                );
            if !boundary_ok {
                start = at + key.len();
                continue;
            }
            let mut j = at + key.len();
            while j < line.len() && line.as_bytes()[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < line.len() && line.as_bytes()[j] == b'=' {
                j += 1;
                while j < line.len() && line.as_bytes()[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < line.len() && matches!(line.as_bytes()[j], b'"' | b'\'') {
                    j += 1;
                }
                let mut count = 0;
                while j < line.len() {
                    let b = line.as_bytes()[j];
                    if b.is_ascii_whitespace()
                        || matches!(b, b'"' | b'\'' | b',' | b';' | b'#' | b'}')
                    {
                        break;
                    }
                    count += 1;
                    j += 1;
                }
                if count >= 16 {
                    return true;
                }
            }
            start = at + key.len();
        }
    }
    false
}

// ---------- REQUEST / RESPONSE STRUCTS ----------

#[derive(Serialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Deserialize, Debug)]
pub struct ChatCompletionResponse {
    pub choices: Vec<Choice>,
}

#[derive(Deserialize, Debug)]
pub struct Choice {
    pub message: Message,
}

#[derive(Serialize)]
pub struct AnthropicRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: u32,
    pub system: String,
}

#[derive(Deserialize, Debug)]
pub struct AnthropicResponse {
    pub content: Vec<AnthropicContent>,
}

#[derive(Deserialize, Debug)]
pub struct AnthropicContent {
    pub text: String,
}

// ---------- LLM CALL ----------

/// AUD-021: `Retry-After` se interpreta solo como segundos y se acota a una
/// hora. Un valor no numérico (p. ej. una fecha HTTP) se ignora: no se
/// reintenta en bucle, solo se informa si hay un dato fiable.
fn parse_retry_after(raw: &str) -> Option<u64> {
    let seconds = raw.trim().parse::<u64>().ok()?;
    Some(seconds.min(3600))
}

fn rate_limit_error(service: &str, retry_after: Option<u64>, body: &str, api_key: &str) -> String {
    let retry = retry_after
        .map(|s| format!(" Retry-After: {s}s."))
        .unwrap_or_default();
    format!(
        "{service} rate limited (HTTP 429).{retry} {}",
        truncate_error_body(body, api_key)
    )
}

pub async fn call_llm(
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    max_tokens: u32,
    user_content: &str,
) -> Result<String> {
    call_llm_with_system(
        provider,
        base_url,
        model,
        api_key,
        max_tokens,
        SYSTEM_PROMPT,
        user_content,
    )
    .await
}

pub async fn call_llm_with_system(
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    max_tokens: u32,
    system_prompt: &str,
    user_content: &str,
) -> Result<String> {
    if provider.is_anthropic() {
        let endpoint = format!("{}/messages", base_url.trim_end_matches('/'));
        let body = AnthropicRequest {
            model: model.to_string(),
            system: system_prompt.to_string(),
            max_tokens,
            messages: vec![Message {
                role: "user".to_string(),
                content: user_content.to_string(),
            }],
        };
        let resp = HTTP_CLIENT
            .post(&endpoint)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Anthropic connection failed: {}", e))?;

        if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            let retry = resp
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_retry_after);
            let body = resp.text().await.unwrap_or_default();
            return Err(rate_limit_error("Anthropic", retry, &body, api_key));
        }
        if !resp.status().is_success() {
            return Err(format!(
                "Anthropic error (HTTP {}): {}",
                resp.status(),
                truncate_error_body(&resp.text().await.unwrap_or_default(), api_key)
            ));
        }
        let raw_text = resp
            .text()
            .await
            .map_err(|e| format!("Failed to read Anthropic response: {}", e))?;
        let parsed: AnthropicResponse = serde_json::from_str(&raw_text)
            .map_err(|e| format!("Parse error: {}\nRaw response: {}", e, raw_text))?;

        return parsed
            .content
            .into_iter()
            .next()
            .map(|c| c.text)
            .ok_or_else(|| "Anthropic returned empty content array".to_string());
    }

    let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = ChatCompletionRequest {
        model: model.to_string(),
        temperature: 0.3,
        max_tokens: Some(max_tokens),
        messages: vec![
            Message {
                role: "system".to_string(),
                content: system_prompt.to_string(),
            },
            Message {
                role: "user".to_string(),
                content: user_content.to_string(),
            },
        ],
    };

    let mut req = HTTP_CLIENT.post(&endpoint).json(&body);
    if !api_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {}", api_key));
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Connection to {} failed: {}", base_url, e))?;

    if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
        let retry = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_retry_after);
        let body = resp.text().await.unwrap_or_default();
        return Err(rate_limit_error("LLM API", retry, &body, api_key));
    }
    if !resp.status().is_success() {
        return Err(format!(
            "LLM API error (HTTP {}): {}",
            resp.status(),
            truncate_error_body(&resp.text().await.unwrap_or_default(), api_key)
        ));
    }
    let raw_text = resp
        .text()
        .await
        .map_err(|e| format!("Failed to read LLM response: {}", e))?;
    let parsed: ChatCompletionResponse = serde_json::from_str(&raw_text)
        .map_err(|e| format!("Parse error: {}\nRaw response: {}", e, raw_text))?;

    parsed
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content)
        .ok_or_else(|| "LLM returned no choices".to_string())
}

pub async fn ask_llm_if_ready(
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    max_tokens: u32,
    diff_content: &str,
) -> Result<bool> {
    // AUD-022/AUD-039: un diff con secretos verosímiles NUNCA sale del equipo,
    // sea por API key o por un endpoint remoto (incluido Custom). Se devuelve
    // un error estable (sin valores) para que el timer no persista el hash ni
    // commitee, y avise al frontend.
    if crate::config::sends_diff_off_device(provider, base_url, api_key) {
        let findings = scan_diff_for_secrets(diff_content);
        if !findings.is_empty() {
            return Err(secret_guard_message(&findings));
        }
    }

    let ai_system_prompt = "You are an extremely strict AI Git Assistant. Your ONLY job is to decide if a diff is ready to be committed. \
    Consider it NOT ready if: it has obvious unfinished lines, syntax errors, or is too trivial (e.g., just a console.log). \
    If it is a logical, coherent unit of work, answer strictly with 'YES'. Otherwise, answer strictly with 'NO'. Never explain your reasoning.";

    // Truncar para no quemar tokens con diffs masivos en la evaluación
    let max_diff = 4000;
    let diff_text = if diff_content.len() > max_diff {
        // FIX AUD-001: truncado seguro en frontera de carácter UTF-8
        format!(
            "(Diff truncated)...\n{}",
            crate::utils_diff::truncate_at_char_boundary(diff_content, max_diff)
        )
    } else {
        diff_content.to_string()
    };

    let user_prompt = format!("Analyze this diff:\n{}", diff_text);

    let response = call_llm_with_system(
        provider,
        base_url,
        model,
        api_key,
        max_tokens,
        ai_system_prompt,
        &user_prompt,
    )
    .await?;

    // FIX AUD-034: parseo robusto del veredicto. Un starts_with("YES") daba
    // por buena cualquier respuesta que empezara por "YES…" (p. ej.
    // "YES, but the tests fail" o "YESSIR…"), y las respuestas con
    // markdown/vacías caían en el NO (descarte fingido). Ahora una decisión
    // inequívoca es YES/NO y todo lo demás es FALLO: el hash no se anota y
    // el siguiente tick reintenta.
    match parse_yes_no(&response) {
        Some(veredicto) => Ok(veredicto),
        None => {
            let muestra: String = response.trim().chars().take(120).collect();
            Err(format!(
                "LLM decision not parseable as YES/NO: {:?}",
                muestra
            ))
        }
    }
}

/// FIX AUD-034: parseo robusto del veredicto YES/NO del LLM.
/// Devuelve `Some(true)` para un YES inequívoco, `Some(false)` para un NO
/// inequívoco y `None` cuando la respuesta no es una decisión clara (vacía,
/// con markdown, con explicaciones o texto arbitrario). Un `None` se trata
/// como FALLO, nunca como NO: así no se memoriza un descarte falso y el
/// siguiente tick reintenta la evaluación.
// FIX AUD-020: el body de error de un proveedor LLM puede ser un HTML
// kilométrico de un proxy/CDN. Se recorta a ~500 bytes (con frontera de
// carácter UTF-8, AUD-001) y se enmascara la api_key en el caso (improbable)
// de que la respuesta la reflejara: ni el body completo ni la clave llegan
// nunca a la UI.
/// Normaliza un body de error de proveedor LLM para la UI.
pub fn truncate_error_body(body: &str, api_key: &str) -> String {
    let enmascarado = if !api_key.is_empty() && body.contains(api_key) {
        body.replace(api_key, "[redacted]")
    } else {
        body.to_string()
    };
    crate::utils_diff::truncate_at_char_boundary(&enmascarado, 500).to_string()
}

pub fn parse_yes_no(response: &str) -> Option<bool> {
    let mut t = response.trim();
    // Una valla de código completa por delante y por detrás: "```json\nNO\n```"
    if let Some(rest) = t.strip_prefix("```") {
        // salta el lenguaje de la valla ("```json" / "```python")
        t = if let Some(salto) = rest.find('\n') {
            &rest[salto + 1..]
        } else {
            rest
        };
    }
    if let Some(sin_cierre) = t.strip_suffix("```") {
        t = sin_cierre;
    }
    // y las comillas que puedan envolver el veredicto ("\"YES\"" / "'no'")
    let t = t
        .trim()
        .trim_matches(|c: char| c == '"' || c == '\'')
        .trim();
    // Un ÚNICO token YES/NO, con puntuación final tolerada ("YES!!!" → "YES").
    // "YESSIR" o "NOT READY" no lo pasan: la igualdad exige token exacto.
    let upper = t.to_uppercase();
    let token = upper.trim_end_matches(|c: char| !c.is_alphanumeric());
    match token {
        "YES" => Some(true),
        "NO" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ask_llm_if_ready, parse_retry_after, parse_yes_no, rate_limit_error, scan_diff_for_secrets,
        secret_guard_message, truncate_error_body, AnthropicRequest, ChatCompletionRequest,
        LlmProvider, Message, SECRET_GUARD_PREFIX,
    };

    #[test]
    fn parse_yes_no_acepta_decisiones_inequivocas() {
        assert_eq!(parse_yes_no("YES"), Some(true));
        assert_eq!(parse_yes_no("yes"), Some(true));
        assert_eq!(parse_yes_no("  YES  "), Some(true));
        assert_eq!(parse_yes_no("YES."), Some(true));
        assert_eq!(parse_yes_no("YES!"), Some(true));
        assert_eq!(parse_yes_no("YES!!!"), Some(true));
        assert_eq!(parse_yes_no("NO"), Some(false));
        assert_eq!(parse_yes_no("no."), Some(false));
    }

    #[test]
    fn parse_yes_no_acepta_markdown_y_comillas_que_envuelven_la_decision() {
        assert_eq!(parse_yes_no("```YES```"), Some(true));
        assert_eq!(parse_yes_no("```json\nNO\n```"), Some(false));
        assert_eq!(parse_yes_no("\"YES\""), Some(true));
        assert_eq!(parse_yes_no("'no'"), Some(false));
    }

    #[test]
    fn parse_yes_no_rechaza_lo_que_no_es_una_decision() {
        // Falsos positivos del parseo antiguo (starts_with "YES")
        assert_eq!(parse_yes_no("YESSIR"), None);
        assert_eq!(parse_yes_no("YES, but the tests fail"), None);
        assert_eq!(parse_yes_no("NOT READY"), None);
        assert_eq!(parse_yes_no("yes sir"), None);
        // Markdown, texto largo y vacío: nunca son YES
        assert_eq!(
            parse_yes_no("```python\nthis diff looks fine, let me explain at great length ...```"),
            None
        );
        assert_eq!(parse_yes_no(""), None);
    }

    // FIX AUD-020: bodies de error truncados y api_key nunca expuesta
    #[test]
    fn body_largo_multibyte_se_recorta_a_500_bytes_sin_panico() {
        // '→' son 3 bytes: el corte del body de error cae dentro de un carácter
        let body = "→".repeat(1_000); // 3000 bytes
        let out = truncate_error_body(&body, "");
        assert!(out.len() <= 500, "{} bytes", out.len());
        // el recorte es UTF-8 válido (frontera de carácter, AUD-001)
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        assert!(out.ends_with('→'), "el último carácter completo: {:?}", out);
    }

    #[test]
    fn la_api_key_no_aparece_nunca_en_los_bodies_de_error() {
        let body = "upstream refused: token=st-fake-123 ...".repeat(50);
        let out = truncate_error_body(&body, "st-fake-123");
        assert!(!out.contains("st-fake-123"), "{:?}", out);
        assert!(out.contains("[redacted]"));
    }

    #[test]
    fn body_corto_sin_clave_queda_intacto() {
        assert_eq!(truncate_error_body("rate limited", ""), "rate limited");
    }

    // ---------- AUD-022: guarda de secretos ----------

    #[test]
    fn aud022_detecta_cada_patron_sintetico() {
        let casos = [
            ("-----BEGIN RSA PRIVATE KEY-----", "private key PEM block"),
            ("ghp_abcdefghijklmnopqrst", "GitHub token (ghp_)"),
            (
                "github_pat_abcdefghijklmnopqrst",
                "GitHub fine-grained token (github_pat_)",
            ),
            ("sk-abcdefghijklmnopqrst", "API secret key (sk-)"),
            ("AKIAABCDEFGHIJKLMNOP", "AWS access key (AKIA)"),
            ("xoxb-1234567890", "Slack token (xox)"),
            ("api_key = abcdefghijklmnop", "long secret assignment"),
        ];
        for (linea, patron) in casos {
            let diff = format!(
                "diff --git a/src/app.js b/src/app.js\n+++ b/src/app.js\n@@ -1 +1 @@\n+{}\n",
                linea
            );
            let hallazgos = scan_diff_for_secrets(&diff);
            assert!(
                hallazgos.iter().any(|f| f.pattern == patron),
                "no se detectó {patron} en {linea:?}: {hallazgos:?}"
            );
            assert!(
                hallazgos.iter().all(|f| f.file == "src/app.js"),
                "el fichero debe ser src/app.js: {hallazgos:?}"
            );
        }
    }

    #[test]
    fn aud022_detecta_rutas_sensibles_aunque_el_contenido_sea_inocuo() {
        for (ruta, patron) in [
            (".env", "sensitive .env file"),
            ("config/prod.pem", "sensitive key file"),
            ("certs/server.key", "sensitive key file"),
            ("id_rsa", "sensitive id_rsa file"),
            (".npmrc", "sensitive .npmrc file"),
        ] {
            let diff =
                format!("diff --git a/{ruta} b/{ruta}\n+++ b/{ruta}\n@@ -0,0 +1 @@\n+SAFE=1\n");
            let hallazgos = scan_diff_for_secrets(&diff);
            assert!(
                hallazgos
                    .iter()
                    .any(|f| f.pattern == patron && f.file == ruta),
                "no se detectó {patron} en {ruta}: {hallazgos:?}"
            );
        }
    }

    #[test]
    fn aud022_diff_limpio_y_asignacion_corta_no_se_bloquean() {
        let limpio = "diff --git a/src/app.js b/src/app.js\n+++ b/src/app.js\n@@ -1 +1 @@\n+const nombre = \"hola\";\n";
        assert!(scan_diff_for_secrets(limpio).is_empty());
        assert!(scan_diff_for_secrets("+api_key = short\n").is_empty());
        // 15 caracteres: por debajo del umbral exigido
        assert!(scan_diff_for_secrets("+token = abcdefghijklmno\n").is_empty());
    }

    #[test]
    fn aud022_el_mensaje_no_expone_el_valor() {
        let diff = "+token = abcdefghijklmnop\n";
        let hallazgos = scan_diff_for_secrets(diff);
        let mensaje = secret_guard_message(&hallazgos);
        assert!(mensaje.starts_with(SECRET_GUARD_PREFIX));
        assert!(mensaje.contains("long secret assignment"));
        assert!(mensaje.contains("(unknown)"));
        assert!(!mensaje.contains("abcdefghijklmnop"), "{mensaje}");
    }

    #[tokio::test]
    async fn aud022_ask_llm_cloud_bloquea_antes_de_la_red() {
        let diff = "+api_key = abcdefghijklmnop\n";
        let error = ask_llm_if_ready(
            &LlmProvider::OpenAi,
            "http://127.0.0.1:9/v1",
            "test-model",
            "st-fake-api-key",
            512,
            diff,
        )
        .await
        .unwrap_err();
        assert!(error.starts_with(SECRET_GUARD_PREFIX), "{error}");
        assert!(!error.contains("abcdefghijklmnop"), "{error}");
    }

    // ---------- AUD-021: max_tokens y 429 ----------

    #[test]
    fn aud021_retry_after_es_numerico_y_se_acota() {
        assert_eq!(parse_retry_after("120"), Some(120));
        assert_eq!(parse_retry_after(" 0 "), Some(0));
        assert_eq!(parse_retry_after("99999"), Some(3600));
        assert_eq!(parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT"), None);
        assert_eq!(parse_retry_after(""), None);
    }

    #[test]
    fn aud021_el_error_429_es_propio_y_redacta_la_clave() {
        let mensaje = rate_limit_error(
            "LLM API",
            Some(120),
            "slow down, key st-fake-api-key",
            "st-fake-api-key",
        );
        assert!(mensaje.contains("HTTP 429"), "{mensaje}");
        assert!(mensaje.contains("Retry-After: 120s"), "{mensaje}");
        assert!(!mensaje.contains("st-fake-api-key"), "{mensaje}");
    }

    #[test]
    fn aud021_max_tokens_llega_a_ambos_cuerpos() {
        let openai = ChatCompletionRequest {
            model: "m".into(),
            messages: Vec::new(),
            temperature: 0.3,
            max_tokens: Some(1024),
        };
        let json = serde_json::to_value(&openai).unwrap();
        assert_eq!(json["max_tokens"], 1024);

        let anthropic = AnthropicRequest {
            model: "m".into(),
            messages: vec![Message {
                role: "user".into(),
                content: "hola".into(),
            }],
            max_tokens: 2048,
            system: "s".into(),
        };
        let json = serde_json::to_value(&anthropic).unwrap();
        assert_eq!(json["max_tokens"], 2048);
    }
}
