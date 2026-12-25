//! Gives the installer TR Flow's icon and packs the release zip into it.
//!
//! `scripts/package.ps1` sets `TRFLOW_PACKAGE`; without it (e.g. in tests) the installer is built
//! empty and says so when started.

#[allow(dead_code)]
#[path = "../daemon/build.rs"]
mod brand;

use std::path::PathBuf;
use std::{env, fs};

fn main() {
    brand::main();
    println!("cargo:rerun-if-env-changed=TRFLOW_PACKAGE");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("package.zip");
    match env::var("TRFLOW_PACKAGE") {
        Ok(zip) if !zip.is_empty() => {
            println!("cargo:rerun-if-changed={zip}");
            fs::copy(&zip, &out).expect("copy TRFLOW_PACKAGE");
        }
        _ => fs::write(&out, b"").expect("write empty package"),
    }
}
