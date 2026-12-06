#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    // Modern WebKitGTK (2.46+) supports hardware-accelerated DMA-BUF compositing on
    // Linux Wayland/X11 for smooth 60-144 fps rendering. Users on older GPUs or legacy
    // WebKitGTK experiencing blank windows can opt into software compositing via
    // `STEMFORGE_DISABLE_DMABUF=1` (or standard `WEBKIT_DISABLE_DMABUF_RENDERER=1`).
    #[cfg(target_os = "linux")]
    if let Some(val) = std::env::var_os("STEMFORGE_DISABLE_DMABUF")
        && !val.is_empty()
        && !val.eq_ignore_ascii_case("0")
        && !val.eq_ignore_ascii_case("false")
        && std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none()
    {
        // SAFETY: Called at process startup on the main thread before any worker
        // threads or WebKitGTK/Tauri runtime threads are spawned.
        unsafe {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }

    stemforge_desktop_lib::run();
}
