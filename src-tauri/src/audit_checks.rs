//! Tests de verificación de los hallazgos AUD-011 y AUD-013.
//!
//! Son tests estáticos (lectura de archivos del repo con `include_str!`) que
//! no tocan el `config.json` real ni ejecutan la app.

#[cfg(test)]
mod tests {
    use serde_json::Value;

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
        let mut i = 0;
        let bytes = lower.as_bytes();
        while i < bytes.len() {
            // busca "on" seguido de letras y luego '=' (con espacios opcionales)
            if i + 2 < bytes.len() && bytes[i] == b'o' && bytes[i + 1] == b'n' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                if j > i + 2 {
                    // saltar espacios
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
    }
}
