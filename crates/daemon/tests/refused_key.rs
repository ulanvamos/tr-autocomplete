//! macOS may refuse the key for the user's data. That must cost nothing but this session. A test
//! program of its own, because the answer about the key counts for the whole process.
#![cfg(target_os = "macos")]

use std::fs;

use daemon::secure_file;
use daemon::snippets::SnippetStore;
use daemon::usage::UsageStore;
use daemon::PersonalNotesStore;

#[test]
fn files_survive_a_session_without_the_key() {
    std::env::set_var("TRFLOW_REFUSE_KEY", "1");
    let dir = tempfile::tempdir().unwrap();
    let sealed = b"TRFLOW-DPAPI-1\nTRK1 only readable with the key";
    let paths = ["personal_notes.dat", "snippets.dat", "usage.dat"].map(|n| dir.path().join(n));
    for path in &paths {
        fs::write(path, sealed).unwrap();
    }

    assert!(style_profile::key_unavailable());
    let mut notes = PersonalNotesStore::open(&paths[0]);
    assert!(notes.is_empty());
    assert!(notes.add("Not", "", "Yeni bir not").is_err());
    let mut snippets = SnippetStore::open(&paths[1]);
    assert!(snippets.set("adres", "Cadde 12").is_err());
    let mut usage = UsageStore::open(&paths[2]);
    usage.flush();
    assert!(secure_file::write_encrypted(&dir.path().join("x_key.dat"), b"k").is_err());

    for path in &paths {
        assert_eq!(fs::read(path).unwrap(), sealed, "{}", path.display());
    }
    // Nothing was set aside, and no half-written file is left.
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 3);
}
