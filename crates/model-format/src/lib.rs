//! Zero-copy binary model format (64-bit packed FST lexicon, ASCII deasciifier, and
//! 8-byte-aligned CSR N-gram table) for `tr-autocomplete`.

pub mod error;
pub mod lexicon;
pub mod ngram;
pub mod reader;
pub mod writer;

pub use error::ModelFormatError;
pub use lexicon::{
    pack_ascii_ref, unpack_ascii_ref, AsciiTargetEntry, DeasciifyCandidate, LexiconMeta,
    HAS_APOSTROPHE, IS_PROPER_NOUN, IS_TECH_SYNTHETIC, MAX_ASCII_TARGETS, MAX_PPM_SCORE,
    MAX_WORD_ID, RESERVED,
};
pub use ngram::{
    decode_backoff_q16, decode_ppm_q10, decode_prob_q16, domain_flag_for, encode_backoff_q16,
    encode_prob_q16, AsciiTargetsHeader, BigramEntry, FourgramEntry, NgramHeader, TrigramEntry,
    TrigramKey, ASCII_TARGETS_HEADER_SIZE, ASCII_TARGETS_MAGIC, ASCII_TARGETS_VERSION, DOMAIN_ALL,
    DOMAIN_CHAT, DOMAIN_FORMAL, DOMAIN_GENERAL, DOMAIN_TECH, FILE_ASCII_FST, FILE_ASCII_TARGETS,
    FILE_LEXICON_FST, FILE_NGRAM_BIN, NGRAM_HEADER_SIZE, NGRAM_MAGIC, NGRAM_VERSION,
    NGRAM_VERSION_V1,
};
pub use reader::ModelBundleReader;
pub use writer::{
    BigramInput, FourgramInput, ModelBundleStats, ModelBundleWriter, TrigramInput, VocabEntry,
};

#[cfg(test)]
mod tests {
    use core_types::AppCategory;
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn writer_reader_roundtrip_bigrams_trigrams_fourgrams_and_deasciifier() {
        let dir = tempdir().expect("tempdir");
        let mut writer = ModelBundleWriter::new();

        let id_bugun = writer
            .add_word(VocabEntry {
                word: "bugün".into(),
                general_ppm: 600,
                chat_ppm: 800,
                formal_ppm: 500,
                tech_ppm: 400,
                flags: 0,
            })
            .unwrap();
        let id_hava = writer
            .add_word(VocabEntry {
                word: "hava".into(),
                general_ppm: 550,
                chat_ppm: 500,
                formal_ppm: 450,
                tech_ppm: 200,
                flags: 0,
            })
            .unwrap();
        let id_cok = writer
            .add_word(VocabEntry {
                word: "çok".into(),
                general_ppm: 950,
                chat_ppm: 1000,
                formal_ppm: 850,
                tech_ppm: 700,
                flags: 0,
            })
            .unwrap();
        let id_guzel = writer
            .add_word(VocabEntry {
                word: "güzel".into(),
                general_ppm: 700,
                chat_ppm: 850,
                formal_ppm: 600,
                tech_ppm: 300,
                flags: 0,
            })
            .unwrap();
        let id_istanbul_da = writer
            .add_word(VocabEntry {
                word: "istanbul'da".into(),
                general_ppm: 650,
                chat_ppm: 600,
                formal_ppm: 700,
                tech_ppm: 500,
                flags: IS_PROPER_NOUN | HAS_APOSTROPHE,
            })
            .unwrap();
        let id_cok_alt = writer
            .add_word(VocabEntry {
                word: "çök".into(),
                general_ppm: 80,
                chat_ppm: 50,
                formal_ppm: 60,
                tech_ppm: 100,
                flags: 0,
            })
            .unwrap();

        // Bigrams: bugün -> hava, bugün -> çok
        writer.add_bigram(BigramInput {
            w1: id_bugun,
            next_word: id_cok,
            score_q16: 12_000,
            domain_flags: DOMAIN_GENERAL | DOMAIN_CHAT,
        });
        writer.add_bigram(BigramInput {
            w1: id_bugun,
            next_word: id_hava,
            score_q16: 48_000,
            domain_flags: DOMAIN_ALL,
        });

        // Trigrams: (bugün, hava) -> çok
        writer.add_trigram(TrigramInput {
            w1: id_bugun,
            w2: id_hava,
            next_word: id_cok,
            score_q16: 55_000,
            domain_flags: DOMAIN_ALL,
        });

        // Fourgrams: (bugün, hava, çok) -> güzel (and a secondary continuation)
        writer.add_fourgram(FourgramInput {
            w1: id_bugun,
            w2: id_hava,
            w3: id_cok,
            next_word: id_istanbul_da,
            score_q16: 5_000,
            domain_flags: DOMAIN_GENERAL,
        });
        writer.add_fourgram(FourgramInput {
            w1: id_bugun,
            w2: id_hava,
            w3: id_cok,
            next_word: id_guzel,
            score_q16: 62_000,
            domain_flags: DOMAIN_ALL,
        });

        // Deasciifier mapping: "cok" -> ["çok", "çök"]
        writer.add_ascii_mapping(
            "cok",
            vec![
                AsciiTargetEntry {
                    word_id: id_cok_alt,
                    prior_q16: 4_000,
                    domain_flags: DOMAIN_GENERAL,
                },
                AsciiTargetEntry {
                    word_id: id_cok,
                    prior_q16: 60_000,
                    domain_flags: DOMAIN_ALL,
                },
            ],
        );

        let stats = writer.write_to_dir(dir.path()).expect("write bundle");
        assert_eq!(stats.vocab_size, 6);
        assert_eq!(stats.bigram_count, 2);
        assert_eq!(stats.trigram_key_count, 1);
        assert_eq!(stats.trigram_entry_count, 1);
        assert_eq!(stats.fourgram_count, 2);
        assert_eq!(stats.ascii_key_count, 1);
        assert_eq!(stats.ascii_target_count, 2);

        let reader = ModelBundleReader::open(dir.path()).expect("open bundle");
        assert_eq!(reader.vocab_size(), 6);
        assert_eq!(reader.word(id_istanbul_da), Some("istanbul'da"));
        assert_eq!(reader.word(999), None);

        // Exact lexicon lookup
        let meta = reader.lookup_lexicon("istanbul'da").expect("found");
        assert_eq!(meta.word_id, id_istanbul_da);
        assert!(meta.is_proper_noun());
        assert!(meta.has_apostrophe());
        assert_eq!(meta.score_for(AppCategory::Email), 700);

        // Prefix search
        let pref = reader.prefix_search("ist", 10);
        assert_eq!(pref.len(), 1);
        assert_eq!(pref[0].0, "istanbul'da");

        // Top-K prefix search
        let top_c = reader.prefix_search_top_k("ç", AppCategory::Chat, 2, 100);
        assert_eq!(top_c.len(), 2);
        assert_eq!(top_c[0].0, "çok");
        assert_eq!(top_c[1].0, "çök");

        // Bigrams sorted descending by score_q16
        let bi = reader.bigrams(id_bugun);
        assert_eq!(bi.len(), 2);
        assert_eq!(bi[0].next_word, id_hava);
        assert_eq!(bi[0].score_q16, 48_000);
        assert_eq!(bi[1].next_word, id_cok);

        // Trigrams binary search
        let tri = reader.trigrams(id_bugun, id_hava);
        assert_eq!(tri.len(), 1);
        assert_eq!(tri[0].next_word, id_cok);
        assert!(reader.trigrams(id_hava, id_bugun).is_empty());

        // Fourgrams binary search, ordered descending by score_q16
        let fg = reader.fourgrams(id_bugun, id_hava, id_cok);
        assert_eq!(fg.len(), 2);
        assert_eq!(fg[0].next_word, id_guzel);
        assert_eq!(fg[0].score_q16, 62_000);
        assert_eq!(fg[1].next_word, id_istanbul_da);
        assert!(reader.fourgrams(id_hava, id_cok, id_guzel).is_empty());

        // Deasciifier lookup ordered descending by prior_q16
        let deasc = reader.deasciify_candidates("cok");
        assert_eq!(deasc.len(), 2);
        assert_eq!(deasc[0].word, "çok");
        assert_eq!(deasc[0].prior_q16, 60_000);
        assert_eq!(deasc[1].word, "çök");
    }

    #[test]
    fn writer_rejects_duplicate_and_invalid_word_ids() {
        let dir = tempdir().expect("tempdir");
        let mut writer = ModelBundleWriter::new();
        writer
            .add_word(VocabEntry {
                word: "merhaba".into(),
                general_ppm: 100,
                chat_ppm: 100,
                formal_ppm: 100,
                tech_ppm: 100,
                flags: 0,
            })
            .unwrap();

        let dup = writer.add_word(VocabEntry {
            word: "merhaba".into(),
            general_ppm: 50,
            chat_ppm: 50,
            formal_ppm: 50,
            tech_ppm: 50,
            flags: 0,
        });
        assert!(matches!(dup, Err(ModelFormatError::DuplicateKey(_))));

        writer.add_bigram(BigramInput {
            w1: 0,
            next_word: 42,
            score_q16: 100,
            domain_flags: DOMAIN_GENERAL,
        });
        let err = writer.write_to_dir(dir.path());
        assert!(matches!(err, Err(ModelFormatError::InvalidWordId { .. })));
    }

    #[test]
    fn reader_rejects_corrupted_magic() {
        let dir = tempdir().expect("tempdir");
        let mut writer = ModelBundleWriter::new();
        writer
            .add_word(VocabEntry {
                word: "test".into(),
                general_ppm: 10,
                chat_ppm: 10,
                formal_ppm: 10,
                tech_ppm: 10,
                flags: 0,
            })
            .unwrap();
        writer.write_to_dir(dir.path()).unwrap();

        // Corrupt magic header of tr_ngram.bin
        let ngram_path = dir.path().join(FILE_NGRAM_BIN);
        let mut bytes = std::fs::read(&ngram_path).unwrap();
        bytes[0..4].copy_from_slice(b"XXXX");
        std::fs::write(&ngram_path, bytes).unwrap();

        let res = ModelBundleReader::open(dir.path());
        assert!(matches!(
            res,
            Err(ModelFormatError::InvalidMagic {
                file: FILE_NGRAM_BIN
            })
        ));
    }

    #[test]
    fn writer_reader_v2_kneser_ney_roundtrip() {
        let dir = tempdir().expect("tempdir");
        let mut writer = ModelBundleWriter::new();

        let id_cok = writer
            .add_word(VocabEntry {
                word: "çok".into(),
                general_ppm: 900,
                chat_ppm: 950,
                formal_ppm: 800,
                tech_ppm: 700,
                flags: 0,
            })
            .unwrap();
        let id_tesekkur = writer
            .add_word(VocabEntry {
                word: "teşekkür".into(),
                general_ppm: 750,
                chat_ppm: 850,
                formal_ppm: 900,
                tech_ppm: 400,
                flags: 0,
            })
            .unwrap();
        let id_ederim = writer
            .add_word(VocabEntry {
                word: "ederim".into(),
                general_ppm: 700,
                chat_ppm: 800,
                formal_ppm: 880,
                tech_ppm: 350,
                flags: 0,
            })
            .unwrap();

        writer.add_bigram(BigramInput {
            w1: id_cok,
            next_word: id_tesekkur,
            score_q16: encode_prob_q16(0.25),
            domain_flags: DOMAIN_ALL,
        });
        writer.add_trigram(TrigramInput {
            w1: id_cok,
            w2: id_tesekkur,
            next_word: id_ederim,
            score_q16: encode_prob_q16(0.82),
            domain_flags: DOMAIN_ALL,
        });
        writer.add_fourgram(FourgramInput {
            w1: id_cok,
            w2: id_tesekkur,
            w3: id_ederim,
            next_word: id_cok,
            score_q16: encode_prob_q16(0.15),
            domain_flags: DOMAIN_CHAT,
        });

        writer.set_unigram_kn(id_cok, encode_prob_q16(0.03));
        writer.set_unigram_kn(id_tesekkur, encode_prob_q16(0.01));
        writer.set_unigram_kn(id_ederim, encode_prob_q16(0.008));
        writer.set_bigram_backoff(id_cok, encode_backoff_q16(0.35));
        writer.set_trigram_backoff(id_cok, id_tesekkur, encode_backoff_q16(0.18));
        writer.set_fourgram_backoff(id_cok, id_tesekkur, id_ederim, encode_backoff_q16(0.42));

        writer.write_to_dir(dir.path()).expect("write v2 bundle");
        let reader = ModelBundleReader::open(dir.path()).expect("open v2 bundle");

        assert_eq!(reader.ngram_version(), NGRAM_VERSION);
        assert!((reader.unigram_kn_prob(id_cok) - 0.03).abs() < 1e-3);
        assert!((reader.unigram_kn_prob(id_tesekkur) - 0.01).abs() < 1e-3);
        assert!((reader.bigram_backoff(id_cok) - 0.35).abs() < 1e-3);

        let (tri, tri_bo) = reader.trigrams_with_backoff(id_cok, id_tesekkur);
        assert_eq!(tri.len(), 1);
        assert!((decode_prob_q16(tri[0].score_q16) - 0.82).abs() < 1e-3);
        assert!((tri_bo - 0.18).abs() < 1e-3);

        let (fg, fg_bo) = reader.fourgrams_with_backoff(id_cok, id_tesekkur, id_ederim);
        assert_eq!(fg.len(), 1);
        assert!((decode_prob_q16(fg[0].score_q16) - 0.15).abs() < 1e-3);
        assert!((fg_bo - 0.42).abs() < 1e-3);
    }
}
