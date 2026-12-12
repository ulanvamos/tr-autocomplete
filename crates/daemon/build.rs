use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=app.manifest");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if target_os != "windows" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let manifest_path = manifest_dir.join("app.manifest");
    assert!(
        manifest_path.exists(),
        "Windows PerMonitorV2 application manifest is missing at {}",
        manifest_path.display()
    );

    // On MSVC toolchains, link.exe natively embeds the XML manifest without rc.exe.
    // On GNU toolchains (rust-lld), windres/rc.exe may not be installed, so main.rs also
    // unconditionally calls SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
    // at process startup for identical PerMonitorV2 behavior on both GNU and MSVC.
    if target_env == "msvc" {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}",
            manifest_path.display()
        );
    }
}
