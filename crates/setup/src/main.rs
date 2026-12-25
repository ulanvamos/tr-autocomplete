//! Single-file installer: unpacks the release zip it carries and lets the TR Flow inside install
//! itself (`TRFlow.exe --install`) for the current user.

#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod steps;
#[cfg(windows)]
mod window;
#[cfg(any(windows, test))]
mod zip;

#[cfg(windows)]
fn main() {
    window::run();
}

#[cfg(not(windows))]
fn main() {
    eprintln!("TR Flow only runs on Windows.");
}
