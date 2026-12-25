//! The file and the export of the word memory of the built-in model.

use semantic_llm::BuiltinProvider;

/// What "Verilerimi indir" says about the word memory. The download is not encrypted, so it holds
/// only the words that are kept anyway; what was typed in this session has not been learned yet.
#[must_use]
pub fn export(model: &BuiltinProvider) -> serde_json::Value {
    serde_json::json!({ "kalici_kelimeler": model.memory_snapshot().promoted })
}

#[cfg(test)]
mod tests {
    use core_types::AppCategory;
    use semantic_llm::{test_support, BUILTIN_RULES};

    use super::*;

    fn model() -> BuiltinProvider {
        BuiltinProvider::open(&test_support::tiny_model(), BUILTIN_RULES).unwrap()
    }

    #[test]
    fn the_export_holds_only_words_that_are_kept() {
        let model = model();
        model.pin_word("PoyrazAPI", AppCategory::General).unwrap();
        model.record_word("", None, "GizliProjeAdi", AppCategory::General);
        model.record_word("", Some("GizliProjeAdi"), "PoyrazAPI", AppCategory::General);
        let text = export(&model).to_string().to_lowercase();
        assert!(text.contains("poyrazapi"));
        assert!(!text.contains("gizliprojeadi"), "{text}");
    }
}
