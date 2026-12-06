fn main() {
    println!("cargo:rerun-if-changed=src/wrapper.cpp");
    println!("cargo:rerun-if-changed=vendor/signalsmith-stretch/signalsmith-stretch.h");
    println!("cargo:rerun-if-changed=vendor/signalsmith-linear/stft.h");
    println!("cargo:rerun-if-changed=vendor/signalsmith-linear/fft.h");
    println!("cargo:rerun-if-changed=vendor/signalsmith-linear/linear.h");
    println!("cargo:rerun-if-changed=vendor/signalsmith-linear/platform/fft-accelerate.h");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++14")
        .file("src/wrapper.cpp")
        .warnings(true);

    // Treat vendored headers as system includes on GCC/Clang so our own wrapper.cpp
    // keeps full compiler warnings while vendored C++ stays noise-free.
    if target_env == "msvc" {
        build
            .include("vendor")
            .include("vendor/signalsmith-stretch");
    } else {
        build
            .flag("-isystem")
            .flag("vendor")
            .flag("-isystem")
            .flag("vendor/signalsmith-stretch");
    }

    if std::env::var_os("CARGO_FEATURE_AUDIT_CPP_ALLOCS").is_some() {
        build.define("STEMFORGE_STRETCH_AUDIT_CPP_ALLOCS", None);
    }

    if target_os == "macos" {
        build.define("SIGNALSMITH_USE_ACCELERATE", None);
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }

    build.compile("stemforge_signalsmith_stretch");
}
