// ---------- DIFF TEXT UTILITIES ----------

// FIX AUD-001: `(truncated)[..max]` pánico si `max_bytes` cae dentro de un
// carácter multibyte (non char boundary). Este helper rebota hacia atrás hasta
// la frontera de carácter válida más cercana, garantizando UTF-8 correctness.
pub fn truncate_at_char_boundary(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::truncate_at_char_boundary as t;

    #[test]
    fn empty_string_is_returned_as_is() {
        assert_eq!(t("", 10), "");
    }

    #[test]
    fn limit_greater_than_length_is_noop() {
        assert_eq!(t("abc", 100), "abc");
    }

    #[test]
    fn ascii_truncates_at_exact_limit() {
        assert_eq!(t("abcdef", 3), "abc");
    }

    #[test]
    fn one_byte_chars_truncate_safely() {
        assert_eq!(t("aé𐍈b", 1), "a"); // límite dentro de 'é' -> se rebota
        assert_eq!(t("a", 0), "");
        assert_eq!(t("a", 1), "a");
    }

    #[test]
    fn two_byte_chars_truncate_safely() {
        assert_eq!(t("éé", 1), ""); // 1 es interior de 'é' (2 bytes) -> rebota a 0
        assert_eq!(t("éé", 2), "é"); // frontera exacta entre ambos
        assert_eq!(t("éé", 4), "éé");
        assert_eq!(t("é", 2), "é");
    }

    #[test]
    fn three_byte_chars_truncate_safely() {
        assert_eq!(t("€€", 1), "");
        assert_eq!(t("€€", 2), "");
        assert_eq!(t("€€", 3), "€"); // '€' ocupa bytes 0..3; 1 y 2 son interiores
        assert_eq!(t("€€", 6), "€€");
    }

    #[test]
    fn four_byte_chars_truncate_safely() {
        assert_eq!(t("𐍈𐍈", 1), "");
        assert_eq!(t("𐍈𐍈", 2), "");
        assert_eq!(t("𐍈𐍈", 3), "");
        assert_eq!(t("𐍈𐍈", 4), "𐍈"); // 1..3 interiores; 4 es la frontera
        assert_eq!(t("𐍈𐍈", 8), "𐍈𐍈");
    }

    #[test]
    fn mixed_multibyte_rebounds_to_nearest_boundary() {
        // bytes: a(0) | é(1..3) | 𐍈(3..7) | b(7)
        assert_eq!(t("aé𐍈b", 5), "aé"); // 5 cae dentro de 𐍈 -> rebota a 3
        assert_eq!(t("aé𐍈b", 7), "aé𐍈"); // 7 es frontera exacta (antes de 'b')
        assert_eq!(t("aé𐍈b", 4), "aé");
        assert_eq!(t("aé𐍈b", 2), "a");
    }

    #[test]
    fn truncating_to_full_char_count_keeps_all_bytes() {
        // truncado en frontera == cadena completa cuando max >= len
        assert_eq!(t("完全な文字列", 999), "完全な文字列");
    }
}
