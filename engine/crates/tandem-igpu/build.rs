use std::path::PathBuf;
fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let native = std::env::var("H3_NATIVE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest.join("../../native"));
    println!("cargo:rerun-if-env-changed=H3_NATIVE_DIR");
    println!("cargo:rustc-link-search=native={}", native.display());
    println!("cargo:rustc-link-lib=dylib=tandem_igpu_bridge");
}
