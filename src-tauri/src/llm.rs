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
- src/git.rs: inject token into git remote url to bypass credential helper
- js/settings.js: add UI input to securely save and load the token
"#;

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

pub async fn call_llm(
    provider: &LlmProvider,
    base_url: &str,
    model: &str,
    api_key: &str,
    user_content: &str,
) -> Result<String> {
    call_llm_with_system(
        provider,
        base_url,
        model,
        api_key,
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
    system_prompt: &str,
    user_content: &str,
) -> Result<String> {
    if provider.is_anthropic() {
        let endpoint = format!("{}/messages", base_url.trim_end_matches('/'));
        let body = AnthropicRequest {
            model: model.to_string(),
            system: system_prompt.to_string(),
            max_tokens: 256,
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
        max_tokens: Some(256),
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
    diff_content: &str,
) -> Result<bool> {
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
    use super::{parse_yes_no, truncate_error_body};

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
}
