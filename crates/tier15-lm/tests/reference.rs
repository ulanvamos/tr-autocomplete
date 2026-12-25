//! Compares the engine with llama.cpp. The model file is not part of the repository; without it
//! (as on the build server) these tests have nothing to check and pass.

use std::path::PathBuf;
use std::sync::Arc;

use tier15_lm::Tier15Model;

fn model() -> Option<Arc<Tier15Model>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let file = "artifacts/tier15/trflow-30m-q8_0.gguf";
    // Also found from a git worktree below the repository.
    let path = root.ancestors().map(|d| d.join(file)).find(|p| p.is_file())?;
    Some(Tier15Model::open(path, 2).expect("the model loads"))
}

#[test]
fn tokens_and_probabilities_match_llama_cpp() {
    let Some(model) = model() else { return };
    // Token ids and the three likeliest next tokens from llama-server b12600 on the same file.
    type Case = (&'static str, &'static [u32], [(usize, f32); 3]);
    let cases: [Case; 3] = [
        ("Çok teşekkür", &[3083, 2256], [(3252, 0.4924), (2727, 0.3324), (6607, 0.0594)]),
        ("Dün akşam eve", &[3219, 3064, 4061], [(7329, 0.1303), (427, 0.1027), (711, 0.0844)]),
        (
            "Toplantı 25.12.2026 tarihinde",
            &[10669, 224, 2376, 17, 1548, 17, 2613, 25, 3012],
            [(1142, 0.0797), (15, 0.0498), (1089, 0.0430)],
        ),
    ];
    let mut state = model.new_state();
    for (text, ids, expected) in cases {
        assert_eq!(model.tokenizer.encode(text, false), ids, "{text}");
        model.eval_prompt_incremental(&mut state, text);
        let max = state.logits().iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = state.logits().iter().map(|l| (l - max).exp()).sum();
        for (id, p) in expected {
            let ours = (state.logits()[id] - max).exp() / sum;
            assert!((ours - p).abs() < 0.01, "{text}: token {id} has {ours}, expected {p}");
        }
    }
}

#[test]
fn typed_letters_narrow_the_answer_down() {
    let Some(model) = model() else { return };
    let mut state = model.new_state();
    let next = model.next_words(&mut state, "Çok teşekkür", 3);
    let all = model.pieces(&next, "", 20);
    assert!(["ederim", "ederiz"].contains(&all.pieces[0].word.as_str()), "{all:?}");
    assert!((all.all - 1.0).abs() < 1e-3 && all.shorter == 0.0);
    let some = model.pieces(&next, "ederi", 20);
    assert!(!some.pieces.is_empty() && some.pieces.iter().all(|p| p.word.starts_with("ederi")));
    assert!(some.all < all.all);

    // Reading on in the same text gives the same answer as reading it afresh.
    let on = model.next_words(&mut state, "Çok teşekkür ederim ama", 3);
    assert!(on.tokens_read < 4);
    let fresh = model.next_words(&mut model.new_state(), "Çok teşekkür ederim ama", 3);
    let word = |n| model.pieces(n, "", 1).pieces[0].clone();
    assert_eq!(word(&on).word, word(&fresh).word);
    assert!((word(&on).prob - word(&fresh).prob).abs() < 1e-3);
}
