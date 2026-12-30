use std::path::PathBuf;

fn main() {
    let native = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../native")
        .canonicalize()
        .expect("engine/native directory");
    println!("cargo:rustc-link-search=native={}", native.display());
    println!("cargo:rustc-link-lib=dylib=tandem_qwen35");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", native.display());
}
