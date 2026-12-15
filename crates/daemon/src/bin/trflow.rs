//! Native Windows desktop GUI entrypoint (`TRFlow.exe`) with zero console window,
//! custom embedded waveform icon, PerMonitorV2 DPI manifest, and single-instance wakeup.

#![cfg_attr(windows, windows_subsystem = "windows")]

use std::process::ExitCode;

fn main() -> ExitCode {
    daemon::app::run_app(true)
}
