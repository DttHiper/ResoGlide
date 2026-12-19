fn main() {
    println!(
        "cargo:rustc-env=RESOGLIDE_TARGET={}",
        std::env::var("TARGET").unwrap()
    );
    tauri_build::build()
}
