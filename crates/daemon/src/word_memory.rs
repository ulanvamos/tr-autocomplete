//! The file and the export of the word memory of the built-in model.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use core_types::AppCategory;
use semantic_llm::BuiltinProvider;
use style_profile::BackgroundWrite;
use tracing::warn;

use crate::secure_file::{self, ReadError, Stored};

/// A program such as a virus scanner holds a file only for a moment.
const OPEN_ATTEMPTS: u32 = 3;
const ATTEMPT_PAUSE: Duration = Duration::from_millis(60);

/// Why the words on disk cannot be used. The file stays as it is until the user resets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Problem {
    Locked,
    Damaged,
}

/// The encrypted file the word memory is kept in between two starts.
#[derive(Debug)]
pub struct WordMemoryFile {
    path: PathBuf,
    problem: Option<Problem>,
    background: BackgroundWrite,
}

impl WordMemoryFile {
    /// `%LOCALAPPDATA%\TrAutocomplete\tier15_word_memory.dat`
    #[must_use]
    pub fn default_path() -> PathBuf {
        crate::settings::app_data_dir().join("tier15_word_memory.dat")
    }

    /// Reads the file into `model`. If that is not possible, nothing will be written over it.
    #[must_use]
    pub fn open(path: impl Into<PathBuf>, model: &BuiltinProvider) -> Self {
        let path = path.into();
        let problem = match read_patiently(&path) {
            Ok(None) => None,
            Ok(Some(Stored::Encrypted(bytes))) => model.load_memory_bytes(&bytes).err().map(|err| {
                warn!(error = %err, "Word memory file has unknown contents");
                Problem::Damaged
            }),
            Ok(Some(Stored::Plain(_))) => {
                warn!("Word memory file is not encrypted");
                Some(Problem::Damaged)
            }
            Err(err) => {
                warn!(error = %err, "Word memory file could not be read");
                Some(match err {
                    ReadError::Unreadable(_) => Problem::Locked,
                    ReadError::Damaged(_) => Problem::Damaged,
                })
            }
        };
        Self { path, problem, background: BackgroundWrite::default() }
    }

    /// What the user should know and do if the file cannot be used.
    #[must_use]
    pub fn problem(&self) -> Option<&'static str> {
        self.problem.map(|p| match p {
            Problem::Locked => {
                "Kelime hafızası dosyası açılamadı, başka bir program kullanıyor olabilir. Yeni \
                 kelimeler kaydedilmiyor. TR Flow'u yeniden başlat. Düzelmezse Gizlilik \
                 bölümündeki “Yazma stilimi unut” ile sıfırla."
            }
            Problem::Damaged => {
                "Kelime hafızası dosyası bozulmuş. Yeni kelimeler kaydedilmiyor. Gizlilik \
                 bölümündeki “Yazma stilimi unut” ile sıfırlarsan yeniden öğrenmeye başlar."
            }
        })
    }

    /// Writes what has changed. Does nothing while the file cannot be used.
    pub fn save(&self, model: &BuiltinProvider) -> Result<(), String> {
        // A failed write in the background makes the memory dirty again.
        self.background.wait();
        if self.problem.is_some() || !model.is_memory_dirty() {
            return Ok(());
        }
        secure_file::write_encrypted(&self.path, &model.export_memory_bytes()?)?;
        model.mark_memory_clean();
        Ok(())
    }

    /// Like [`Self::save`], but only copies the words now and leaves encrypting and writing to
    /// another thread. If that fails, the next call tries again.
    pub fn save_in_background(&self, model: &Arc<BuiltinProvider>) -> Result<(), String> {
        if self.problem.is_some() || !model.is_memory_dirty() || self.background.is_busy() {
            return Ok(());
        }
        let bytes = model.export_memory_bytes()?;
        model.mark_memory_clean();
        let (path, saved) = (self.path.clone(), Arc::clone(model));
        let started = self.background.start(move || {
            if let Err(err) = secure_file::write_encrypted(&path, &bytes) {
                warn!(error = %err, "Word memory could not be saved; trying again later");
                saved.mark_memory_dirty();
            }
        });
        if !started {
            model.mark_memory_dirty();
        }
        Ok(())
    }

    /// Adds a word the user typed on the page. Refused if it would be gone at the next start.
    pub fn add(&self, model: &BuiltinProvider, word: &str) -> Result<String, String> {
        self.usable()?;
        let word = model.pin_word(word, AppCategory::General)?;
        self.save(model)?;
        Ok(word)
    }

    /// Saves after a word was forgotten. An error means that the file may still hold it.
    pub fn save_forgotten(&self, model: &BuiltinProvider) -> Result<(), String> {
        self.usable()?;
        self.save(model)
    }

    /// Deletes the file and any copies of it, after which it can be used again.
    pub fn delete(&mut self) -> Result<(), String> {
        self.background.wait();
        Self::delete_at(&self.path)?;
        self.problem = None;
        Ok(())
    }

    pub fn delete_at(path: &Path) -> Result<(), String> {
        secure_file::remove(path).and(secure_file::remove_set_aside(path))
    }

    fn usable(&self) -> Result<(), String> {
        self.problem().map_or(Ok(()), |problem| Err(problem.to_string()))
    }
}

fn read_patiently(path: &Path) -> Result<Option<Stored>, ReadError> {
    let mut result = secure_file::read(path);
    for _ in 1..OPEN_ATTEMPTS {
        if !matches!(result, Err(ReadError::Unreadable(_))) {
            break;
        }
        thread::sleep(ATTEMPT_PAUSE);
        result = secure_file::read(path);
    }
    result
}

/// What "Verilerimi indir" says about the word memory. The download is not encrypted, so it holds
/// only the words that are kept anyway; what was typed in this session has not been learned yet.
#[must_use]
pub fn export(model: &BuiltinProvider) -> serde_json::Value {
    serde_json::json!({ "kalici_kelimeler": model.memory_snapshot().promoted })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use semantic_llm::{test_support, BUILTIN_RULES};

    use super::*;

    fn model() -> BuiltinProvider {
        BuiltinProvider::open(&test_support::tiny_model(), BUILTIN_RULES).unwrap()
    }

    fn words(model: &BuiltinProvider) -> Vec<String> {
        model.memory_snapshot().promoted.into_iter().map(|w| w.word).collect()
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

    #[test]
    fn words_survive_a_restart_encrypted_and_only_if_they_are_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("words.dat");
        let first = model();
        let file = WordMemoryFile::open(&path, &first);
        first.record_word("", None, "GeciciKelime", AppCategory::Chat);
        assert_eq!(file.add(&first, "PoyrazAPI").unwrap(), "PoyrazAPI");

        let raw = fs::read(&path).unwrap();
        for word in ["PoyrazAPI", "poyrazap", "GeciciKelime", "gecicikelime"] {
            assert!(!raw.windows(word.len()).any(|w| w == word.as_bytes()), "{word}");
        }
        let second = model();
        let mut file = WordMemoryFile::open(&path, &second);
        assert_eq!(words(&second), ["PoyrazAPI"]);
        assert_eq!(second.memory_snapshot().session_count, 0);
        file.delete().unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn a_damaged_file_is_reported_kept_and_replaced_only_by_a_reset() {
        let encrypted_nonsense = |path: &Path| secure_file::write_encrypted(path, b"??").unwrap();
        let undecryptable = |path: &Path| fs::write(path, b"TRFLOW-DPAPI-1\nbozuk").unwrap();
        let plain = |path: &Path| fs::write(path, b"{}").unwrap();
        for damage in [&encrypted_nonsense as &dyn Fn(&Path), &undecryptable, &plain] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("words.dat");
            damage(&path);
            let before = fs::read(&path).unwrap();

            let model = model();
            let mut file = WordMemoryFile::open(&path, &model);
            assert!(file.problem().unwrap().contains("bozulmuş"));
            assert!(file.add(&model, "PoyrazAPI").is_err());
            assert!(words(&model).is_empty(), "what was not saved must not look saved");
            model.record_word("", None, "zorbukale", AppCategory::General);
            model.forget_word("zorbukale");
            assert!(file.save_forgotten(&model).is_err());
            file.save(&model).unwrap();
            assert_eq!(fs::read(&path).unwrap(), before);
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);

            file.delete().unwrap();
            assert_eq!(file.problem(), None);
            file.add(&model, "PoyrazAPI").unwrap();
            assert!(path.exists());
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_locked_file_is_reported_and_never_written_over() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("words.dat");
        let first = model();
        WordMemoryFile::open(&path, &first).add(&first, "PoyrazAPI").unwrap();

        let lock = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
        let second = model();
        let mut file = WordMemoryFile::open(&path, &second);
        assert!(file.problem().unwrap().contains("açılamadı"));
        assert!(file.delete().is_err());
        assert!(file.problem().is_some(), "a reset that failed repairs nothing");
        drop(lock);
        assert!(file.add(&second, "VadiDB").is_err());
        second.record_word("", None, "zorbukale", AppCategory::General);
        file.save(&second).unwrap();

        let third = model();
        let _ = WordMemoryFile::open(&path, &third);
        assert_eq!(words(&third), ["PoyrazAPI"]);

        // A lock that is gone in a moment is not worth a word.
        let lock = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
        let release = thread::spawn(move || {
            thread::sleep(ATTEMPT_PAUSE / 2);
            drop(lock);
        });
        assert_eq!(WordMemoryFile::open(&path, &model()).problem(), None);
        release.join().unwrap();
    }

    #[test]
    fn a_write_in_the_background_is_not_lost_and_never_overtakes_a_reset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("words.dat");
        let first = Arc::new(model());
        let mut file = WordMemoryFile::open(&path, &first);
        first.pin_word("PoyrazAPI", AppCategory::General).unwrap();
        file.save_in_background(&first).unwrap();
        first.pin_word("VadiDB", AppCategory::General).unwrap();
        file.save(&first).unwrap();
        let second = model();
        let _ = WordMemoryFile::open(&path, &second);
        assert_eq!(second.memory_snapshot().promoted_count, 2);

        first.pin_word("Karsuna", AppCategory::General).unwrap();
        file.save_in_background(&first).unwrap();
        file.delete().unwrap();
        assert!(!path.exists());

        // A folder in place of the file: writing fails and is tried again.
        fs::create_dir(&path).unwrap();
        first.mark_memory_dirty();
        file.save_in_background(&first).unwrap();
        file.background.wait();
        assert!(first.is_memory_dirty());
        fs::remove_dir(&path).unwrap();
        file.save(&first).unwrap();
        assert!(path.exists());
    }
}
