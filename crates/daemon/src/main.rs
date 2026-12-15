//! Console CLI entrypoint (`daemon.exe`) for developers and verbose terminal logs.

use std::process::ExitCode;

fn main() -> ExitCode {
    daemon::app::run_app(false)
}
