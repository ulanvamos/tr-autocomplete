//! Words found in almost any sentence; sharing them says nothing about the topic.

const COMMON_WORDS: &[&str] = &[
    "ama", "ancak", "bana", "bazı", "ben", "beni", "benim", "bile", "bir", "biraz", "biz", "bizim",
    "böyle", "bugün", "buna", "bunu", "bunun", "çok", "çünkü", "daha", "dahi", "değil", "diye",
    "eğer", "gibi", "göre", "hem", "hep", "her", "hiç", "için", "ile", "ise", "kadar", "karşı",
    "kendi", "mı", "nasıl", "neden", "olan", "olarak", "olduğu", "oldu", "olur", "ona", "onu",
    "onun", "orada", "sadece", "sana", "sen", "seni", "senin", "siz", "sizin", "son", "sonra",
    "şey", "şimdi", "şöyle", "tüm", "var", "veya", "yani", "yine", "yok",
];

/// Whether the lowercase `word` is too common to tell what a text is about.
#[must_use]
pub fn is_common_word(word: &str) -> bool {
    COMMON_WORDS.contains(&word)
}
