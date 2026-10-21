//! Tests de verificación de los hallazgos AUD-011 y AUD-013.
//!
//! Son tests estáticos (lectura de archivos del repo con `include_str!`) que
//! no tocan el `config.json` real ni ejecutan la app.

#[cfg(test)]
mod tests {
    use serde_json::Value;

    fn tiene_handler_inline(html: &str) -> bool {
        let lower = html.to_lowercase();
        let bytes = lower.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let preceded_ok = i == 0
                || bytes[i - 1] == b' '
                || bytes[i - 1] == b'\t'
                || bytes[i - 1] == b'<'
                || bytes[i - 1] == b'\n';
            if preceded_ok && i + 2 < bytes.len() && bytes[i] == b'o' && bytes[i + 1] == b'n' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                if j > i + 2 {
                    let mut k = j;
                    while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] == b'=' {
                        return true;
                    }
                }
            }
            i += 1;
        }
        false
    }

    #[test]
    fn aud_011_csp_minima_sin_unsafe_eval_ni_comodines() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json"))
            .expect("tauri.conf.json válido");
        let csp = conf
            .get("app")
            .and_then(|a| a.get("security"))
            .and_then(|s| s.get("csp"))
            .and_then(|c| c.as_str())
            .expect("csp no debe ser null");
        assert!(
            !csp.contains("unsafe-eval"),
            "CSP no debe permitir unsafe-eval: {}",
            csp
        );
        assert!(
            !csp.contains('*'),
            "CSP no debe contener comodines '*': {}",
            csp
        );
        assert!(csp.contains("default-src"), "CSP debe definir default-src");
    }

    #[test]
    fn aud_011_index_html_sin_handlers_inline() {
        let html = include_str!("../../frontend/index.html");
        // Detector simple de atributos on* inline (onclick=, onload=, ...).
        let lower = html.to_lowercase();
        let bytes = lower.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            // Un handler inline es `on<letras>` precedido por espacio o '<'
            // (así se evita confundir "content=" del meta viewport).
            let preceded_ok = i == 0
                || bytes[i - 1] == b' '
                || bytes[i - 1] == b'\t'
                || bytes[i - 1] == b'<'
                || bytes[i - 1] == b'\n';
            if preceded_ok && i + 2 < bytes.len() && bytes[i] == b'o' && bytes[i + 1] == b'n' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                if j > i + 2 {
                    let mut k = j;
                    while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] == b'=' {
                        panic!(
                            "index.html contiene un atributo on*= inline cerca de: {}",
                            &html[i.saturating_sub(20)..(i + 40).min(html.len())]
                        );
                    }
                }
            }
            i += 1;
        }

        // Autochequeo del detector.
        assert!(tiene_handler_inline(r#"<button onclick="x">"#));
        assert!(!tiene_handler_inline(
            r#"<meta name="viewport" content="width=device-width">"#
        ));
    }

    #[test]
    fn no_hay_mojibake_en_fuentes_rust() {
        // Escapes \u{...} para que este propio test no se detecte a sí mismo.
        let malas = ["\u{00C3}", "\u{00C2}", "\u{00E2}\u{20AC}", "\u{FFFD}"];
        let fuentes = [
            ("audit_checks.rs", include_str!("audit_checks.rs")),
            ("commands.rs", include_str!("commands.rs")),
            ("config.rs", include_str!("config.rs")),
            ("flow_tests.rs", include_str!("flow_tests.rs")),
            ("git.rs", include_str!("git.rs")),
            ("llm.rs", include_str!("llm.rs")),
            ("main.rs", include_str!("main.rs")),
            ("timer.rs", include_str!("timer.rs")),
            ("utils_diff.rs", include_str!("utils_diff.rs")),
        ];
        for (nombre, contenido) in fuentes {
            for (n, linea) in contenido.lines().enumerate() {
                for mala in malas {
                    assert!(
                        !linea.contains(mala),
                        "mojibake en {nombre}:{}: {linea}",
                        n + 1
                    );
                }
            }
        }
    }
}
