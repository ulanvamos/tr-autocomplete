//! Out-of-process `llama-server.exe` lifecycle manager (`LlamaServerProcess`).
//!
//! Spawns `llama-server.exe -m <gguf> -ngl 99 -c 1024 --host 127.0.0.1 --port <free port>`
//! with `CREATE_NO_WINDOW` (`0x0800_0000`), monitors `/health`, automatically restarts with
//! exponential backoff on unexpected crash, and terminates the child cleanly on drop/shutdown.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use core_types::CoreError;
use tracing::{debug, info, warn};

use crate::client::LlamaHttpClient;

/// Win32 process creation flag suppressing console window allocation (`CREATE_NO_WINDOW`).
pub const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;

/// Default relative path to the prebuilt CUDA `llama-server.exe` binary.
pub const DEFAULT_LLAMA_SERVER_PATH: &str = "./artifacts/llm/llama/llama-server.exe";

/// Default relative path to the fine-tuned TRFlow-Kumru-2B Turkish autocomplete Q8_0 GGUF model file.
pub const DEFAULT_KUMRU_MODEL_PATH: &str = "./artifacts/llm/trflow-kumru-2b-wsp-Q8_0.gguf";

/// Default relative path to the pruned & Deep-SVD-WSP `TRFlow-Bilge-5B-WSP` (`IQ4_XS` Turkish imatrix).
pub const DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-5b-wsp-IQ4_XS-imatrix.gguf";

/// Default relative path to `TRFlow-Bilge-5B-WSP` (`Q4_K_M` Turkish imatrix).
pub const DEFAULT_BILGE_MINI_5B_Q4_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-5b-wsp-Q4_K_M-imatrix.gguf";

/// Default relative path to ultra-compact `TRFlow-Bilge-5B-WSP` (`IQ3_M` Turkish imatrix).
pub const DEFAULT_BILGE_MINI_5B_IQ3_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-5b-wsp-IQ3_M-imatrix.gguf";

/// Default relative path to the compact TRFlow-Kumru-2B WSP (`Q4_K_M` Turkish imatrix, 1.36 GB) GGUF model.
pub const DEFAULT_KUMRU_WSP_V3_MODEL_PATH: &str =
    "./artifacts/llm/trflow-kumru-2b-wsp-Q4_K_M-imatrix.gguf";

/// Default relative path to the structurally pruned 15-layer TRFlow-Kumru-Mini (`IQ4_XS` Turkish imatrix, 1.05 GB) GGUF model.
pub const DEFAULT_KUMRU_MINI_MODEL_PATH: &str =
    "./artifacts/llm/trflow-kumru-mini-15l-wsp-IQ4_XS-imatrix.gguf";

/// Resolves the best available local Turkish autocomplete GGUF model in priority order:
/// 1. `trflow-bilge-5b-wsp-IQ4_XS-imatrix.gguf` (24L x 10240 Deep SVD-WSP, Pro mode)
/// 2. `trflow-bilge-5b-wsp-Q4_K_M-imatrix.gguf`
/// 3. `trflow-bilge-5b-wsp-IQ3_M-imatrix.gguf`
/// 4. `trflow-kumru-2b-wsp-Q4_K_M-imatrix.gguf` (1.36 GB)
/// 5. `trflow-kumru-mini-15l-wsp-IQ4_XS-imatrix.gguf` (1.05 GB, ultra-light)
/// 6. `trflow-kumru-2b-wsp-Q8_0.gguf` (2.35 GB, full Q8_0)
/// 7. Legacy local filenames (`ulanvamos-bilge-*`, `kumru-*`)
#[must_use]
pub fn resolve_default_kumru_model_path() -> PathBuf {
    for candidate in [
        DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH,
        DEFAULT_BILGE_MINI_5B_Q4_MODEL_PATH,
        DEFAULT_BILGE_MINI_5B_IQ3_MODEL_PATH,
        DEFAULT_KUMRU_WSP_V3_MODEL_PATH,
        DEFAULT_KUMRU_MINI_MODEL_PATH,
        DEFAULT_KUMRU_MODEL_PATH,
        "./artifacts/llm/ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
        "./artifacts/llm/ulanvamos-bilge-5b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
        "./artifacts/llm/ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ3_M-imatrix.gguf",
        "./artifacts/llm/kumru-2b-tr-autocomplete-wsp-v3-Q4_K_M-imatrix.gguf",
        "./artifacts/llm/kumru-mini-15l-tr-autocomplete-IQ4_XS-imatrix.gguf",
        "./artifacts/llm/kumru-2b-tr-autocomplete-Q8_0.gguf",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from(DEFAULT_KUMRU_MODEL_PATH)
}

/// Configuration for spawning and supervising `llama-server.exe`.
#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    /// Path to `llama-server.exe`.
    pub server_path: PathBuf,
    /// Path to the `.gguf` model file (`-m <gguf>`).
    pub model_path: PathBuf,
    /// Bind host address (default `"127.0.0.1"`).
    pub host: String,
    /// Bind TCP port (`0` = automatically allocate an ephemeral free port on `127.0.0.1`).
    pub port: u16,
    /// Number of transformer layers offloaded to GPU via CUDA (`-ngl`, default `99`).
    pub n_gpu_layers: u32,
    /// Context length in tokens (`-c`, default `1024`).
    pub ctx_size: u32,
    /// Per-probe `/health` HTTP timeout (default `100 ms`).
    pub health_timeout: Duration,
    /// Maximum time allowed for the newly spawned process to load the GGUF model into VRAM
    /// before being considered wedged (default `180 s`: the first Vulkan launch on a machine can
    /// spend over a minute compiling shaders, later launches take a few seconds).
    pub startup_grace_period: Duration,
    /// Initial backoff delay before restarting after a crash (default `250 ms`).
    pub initial_backoff: Duration,
    /// Maximum exponential backoff delay between restart attempts (default `5 s`).
    pub max_backoff: Duration,
    /// Maximum automatic crash restarts before giving up (default `5`).
    pub max_restarts: u32,
    /// Whether to pass the standard `llama-server` CLI flags (`-m`, `-ngl`, `-c`, `--host`, `--port`).
    /// Can be set to `false` in unit tests that spawn a custom mock executable.
    pub use_standard_llama_args: bool,
    /// Optional additional CLI arguments appended to the process command.
    pub extra_args: Vec<String>,
}

impl Default for LlamaServerConfig {
    fn default() -> Self {
        Self {
            server_path: PathBuf::from(DEFAULT_LLAMA_SERVER_PATH),
            model_path: PathBuf::from(DEFAULT_KUMRU_MODEL_PATH),
            host: "127.0.0.1".into(),
            port: 0,
            n_gpu_layers: 99,
            ctx_size: 1024,
            health_timeout: Duration::from_millis(120),
            startup_grace_period: Duration::from_secs(180),
            initial_backoff: Duration::from_millis(250),
            max_backoff: Duration::from_secs(5),
            max_restarts: 5,
            use_standard_llama_args: true,
            extra_args: Vec::new(),
        }
    }
}

/// Allocates an available localhost TCP port by binding `127.0.0.1:0` and releasing the listener.
pub fn allocate_free_local_port() -> Result<u16, CoreError> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    Ok(port)
}

/// Supervised out-of-process `llama-server.exe` handle.
pub struct LlamaServerProcess {
    config: LlamaServerConfig,
    pub(crate) child: Option<Child>,
    active_port: u16,
    healthy: bool,
    restart_count: u32,
    consecutive_failures: u32,
    spawned_at: Option<Instant>,
    next_restart_allowed_at: Option<Instant>,
}

impl LlamaServerProcess {
    /// Creates an unspawned `LlamaServerProcess` manager.
    ///
    /// Does not block or spawn on construction so daemon startup is never delayed.
    pub fn new(config: LlamaServerConfig) -> Self {
        let active_port = config.port;
        Self {
            config,
            child: None,
            active_port,
            healthy: false,
            restart_count: 0,
            consecutive_failures: 0,
            spawned_at: None,
            next_restart_allowed_at: None,
        }
    }

    /// Returns a reference to the process configuration.
    #[inline]
    pub fn config(&self) -> &LlamaServerConfig {
        &self.config
    }

    /// Returns the currently bound localhost TCP port (`0` if not yet allocated).
    #[inline]
    pub const fn port(&self) -> u16 {
        self.active_port
    }

    /// Returns the last observed `/health` status of the server.
    #[inline]
    pub const fn is_healthy(&self) -> bool {
        self.healthy
    }

    /// Returns the number of times the server process has been automatically restarted after crashing.
    #[inline]
    pub const fn restart_count(&self) -> u32 {
        self.restart_count
    }

    /// Returns the OS process ID (`PID`) of the currently running child, if any.
    #[inline]
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Returns an HTTP client configured for the currently active `host:port`.
    #[inline]
    pub fn http_client(&self) -> LlamaHttpClient {
        LlamaHttpClient::new(self.config.host.clone(), self.active_port)
    }

    /// Spawns `llama-server.exe` with `CREATE_NO_WINDOW` and null stdio.
    pub fn spawn(&mut self) -> Result<u16, CoreError> {
        self.kill();

        let server_abs = resolve_path(&self.config.server_path);
        if !server_abs.exists() {
            return Err(CoreError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("llama-server binary not found at '{}'", server_abs.display()),
            )));
        }

        let model_abs = resolve_path(&self.config.model_path);
        if self.config.use_standard_llama_args && !model_abs.exists() {
            return Err(CoreError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("GGUF model file not found at '{}'", model_abs.display()),
            )));
        }

        let port = if self.config.port != 0 {
            self.config.port
        } else {
            allocate_free_local_port()?
        };

        let server_parent = server_abs.parent().map(Path::to_path_buf);
        let model_arg_for_cmd = server_parent
            .as_deref()
            .and_then(|base| make_ascii_relative_path(base, &model_abs))
            .unwrap_or_else(|| model_abs.clone());

        let mut cmd = Command::new(&server_abs);
        if self.config.use_standard_llama_args {
            cmd.arg("-m")
                .arg(&model_arg_for_cmd)
                .arg("-ngl")
                .arg(self.config.n_gpu_layers.to_string())
                .arg("-c")
                .arg(self.config.ctx_size.to_string())
                .arg("-np")
                .arg("1")
                .arg("-fa")
                .arg("on")
                .arg("-ctk")
                .arg("q8_0")
                .arg("-ctv")
                .arg("q8_0")
                .arg("-b")
                .arg("256")
                .arg("-ub")
                .arg("256")
                .arg("--cache-reuse")
                .arg("16")
                .arg("--no-webui")
                .arg("--host")
                .arg(&self.config.host)
                .arg("--port")
                .arg(port.to_string());
            if self.config.n_gpu_layers == 0 {
                let cpu_threads = std::thread::available_parallelism()
                    .map(|n| (n.get() / 2).clamp(2, 8))
                    .unwrap_or(4);
                cmd.arg("-t").arg(cpu_threads.to_string());
            }
            // Word pieces that end with a space were learned from text that is not split at spaces.
            // The Kumru files name a rule that does split there, which gives the model text it has
            // never seen; this llama.cpp rule leaves the spaces alone.
            if crate::gguf::space_style(&model_abs) == crate::answer::SpaceStyle::Last {
                cmd.arg("--override-kv").arg("tokenizer.ggml.pre=str:superbpe");
            }
        }
        for arg in &self.config.extra_args {
            cmd.arg(arg);
        }

        // Add the directory of llama-server.exe to PATH so sibling CUDA runtime DLLs load cleanly.
        if let Some(parent_dir) = server_abs.parent() {
            if !parent_dir.as_os_str().is_empty() && parent_dir.exists() {
                cmd.current_dir(parent_dir);
                if let Some(existing_path) = std::env::var_os("PATH") {
                    let mut combined = std::ffi::OsString::from(parent_dir.as_os_str());
                    combined.push(";");
                    combined.push(existing_path);
                    cmd.env("PATH", combined);
                }
            }
        }

        // Never log typed prompts or allocate a visible console window.
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW_FLAG);
        }

        let child = cmd.spawn().map_err(|e| {
            CoreError::Platform(format!(
                "failed to spawn llama-server '{}': {e}",
                server_abs.display()
            ))
        })?;

        crate::child_guard::end_with_this_process(&child);
        let pid = child.id();
        self.child = Some(child);
        self.active_port = port;
        self.healthy = false;
        self.spawned_at = Some(Instant::now());

        info!(
            pid,
            port,
            model = %model_abs.display(),
            ngl = self.config.n_gpu_layers,
            ctx = self.config.ctx_size,
            "Spawned out-of-process llama-server"
        );

        Ok(port)
    }

    /// Non-blocking OS check verifying the child is still alive and previously passed `/health`
    /// (zero TCP overhead between periodic health checks).
    pub fn is_child_alive_and_healthy(&mut self) -> bool {
        if !self.healthy || self.active_port == 0 {
            return false;
        }
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(None) => return true,
                _ => {
                    self.child = None;
                    self.healthy = false;
                }
            }
        }
        false
    }

    /// Probes `/health` on the running child without restarting.
    pub fn probe_health(&mut self) -> bool {
        if self.active_port == 0 {
            self.healthy = false;
            return false;
        }
        if let Some(child) = self.child.as_mut() {
            if let Ok(Some(_exit_status)) = child.try_wait() {
                self.child = None;
                self.healthy = false;
                return false;
            }
        } else {
            self.healthy = false;
            return false;
        }

        let ok = self
            .http_client()
            .check_health(self.config.health_timeout);
        self.healthy = ok;
        if ok {
            self.consecutive_failures = 0;
            self.next_restart_allowed_at = None;
        }
        ok
    }

    /// Ensures `llama-server.exe` is spawned and healthy, automatically restarting with
    /// exponential backoff if the child crashed or failed to become healthy within its grace period.
    pub fn ensure_healthy_or_restart(&mut self) -> Result<bool, CoreError> {
        // 1. Check if an existing child process is still alive.
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(Some(status)) => {
                    warn!(
                        ?status,
                        restarts = self.restart_count,
                        "llama-server exited unexpectedly; scheduling backoff restart"
                    );
                    self.child = None;
                    self.healthy = false;
                    self.schedule_backoff();
                }
                Ok(None) => {
                    // Process is alive; probe /health.
                    if self.probe_health() {
                        return Ok(true);
                    }
                    // Still loading GGUF into VRAM? Allow up to startup_grace_period.
                    if let Some(spawned_at) = self.spawned_at {
                        if spawned_at.elapsed() < self.config.startup_grace_period {
                            debug!("llama-server still loading model into VRAM");
                            return Ok(false);
                        }
                    }
                    warn!("llama-server exceeded startup grace period without passing /health; killing and restarting");
                    self.kill();
                    self.schedule_backoff();
                }
                Err(err) => {
                    warn!(error = %err, "try_wait failed on llama-server child");
                    self.kill();
                    self.schedule_backoff();
                }
            }
        }

        // 2. Child is not running. Check restart budget and backoff timer.
        if self.consecutive_failures > self.config.max_restarts {
            return Err(CoreError::Platform(format!(
                "llama-server exceeded max_restarts ({})",
                self.config.max_restarts
            )));
        }

        if let Some(ready_at) = self.next_restart_allowed_at {
            if Instant::now() < ready_at {
                return Ok(false);
            }
        }

        let is_restart = self.spawned_at.is_some();
        self.spawn()?;
        if is_restart {
            self.restart_count = self.restart_count.saturating_add(1);
        }

        Ok(self.probe_health())
    }

    /// Blocks up to `max_wait` waiting for `/health` to return `true` (useful in CLI benchmarks
    /// and integration tests).
    pub fn wait_until_healthy(&mut self, max_wait: Duration) -> Result<(), CoreError> {
        if self.child.is_none() {
            self.spawn()?;
        }
        let deadline = Instant::now() + max_wait;
        while Instant::now() < deadline {
            if self.probe_health() {
                return Ok(());
            }
            if self.child.is_none() {
                return Err(CoreError::Platform(
                    "llama-server process exited before becoming healthy".into(),
                ));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Err(CoreError::Platform(format!(
            "llama-server did not pass /health within {:?}",
            max_wait
        )))
    }

    /// Terminates the running `llama-server.exe` child process immediately if alive.
    pub fn kill(&mut self) {
        self.healthy = false;
        if let Some(mut child) = self.child.take() {
            let pid = child.id();
            let _ = child.kill();
            let _ = child.wait();
            debug!(pid, "Terminated llama-server child process");
        }
    }

    fn schedule_backoff(&mut self) {
        let shift = self.consecutive_failures.min(10);
        let factor = 1_u32.checked_shl(shift).unwrap_or(1024);
        let delay = self
            .config
            .initial_backoff
            .saturating_mul(factor)
            .min(self.config.max_backoff);
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.next_restart_allowed_at = Some(Instant::now() + delay);
    }
}

impl Drop for LlamaServerProcess {
    fn drop(&mut self) {
        self.kill();
    }
}

fn resolve_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

/// Computes a relative path from `base_dir` to `target` so C/C++ binaries like `llama-server.exe`
/// never choke on non-ASCII characters (e.g. Turkish `ı` in user profile directories) in `fopen`.
fn make_ascii_relative_path(base_dir: &Path, target: &Path) -> Option<PathBuf> {
    let base_comps: Vec<_> = base_dir.components().collect();
    let target_comps: Vec<_> = target.components().collect();
    let common = base_comps
        .iter()
        .zip(target_comps.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if common == 0 {
        return None;
    }
    let mut rel = PathBuf::new();
    for _ in common..base_comps.len() {
        rel.push("..");
    }
    for comp in &target_comps[common..] {
        rel.push(comp.as_os_str());
    }
    Some(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_free_local_port_returns_nonzero_ephemeral_port() {
        let p1 = allocate_free_local_port().unwrap();
        let p2 = allocate_free_local_port().unwrap();
        assert!(p1 > 0);
        assert!(p2 > 0);
    }

    #[test]
    fn missing_binary_returns_clean_not_found_error() {
        let cfg = LlamaServerConfig {
            server_path: PathBuf::from("./nonexistent_dir/no_such_llama_server.exe"),
            model_path: PathBuf::from("./nonexistent_dir/no_such_model.gguf"),
            ..LlamaServerConfig::default()
        };
        let mut proc = LlamaServerProcess::new(cfg);
        assert!(proc.spawn().is_err());
        assert!(!proc.is_healthy());
    }
}
