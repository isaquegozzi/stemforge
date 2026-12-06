//! First-run HTTP model downloader, OS cache path resolution, SHA-256 checksum
//! verification, and host RAM profile detection.

use crate::manifest::{HTDEMUCS_4S_FP16, ModelManifest};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use stemforge_core::{CoreError, MemoryProfile, ModelDownloadProgress, ModelStore};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const RECV_RESPONSE_TIMEOUT: Duration = Duration::from_secs(30);
const PER_READ_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_CHUNK_BYTES: usize = 256 * 1024;
const HASH_CHUNK_BYTES: usize = 64 * 1024;
#[cfg(any(target_os = "linux", target_os = "macos", test))]
const LOW_RAM_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB in bytes

static PART_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Resolve the default OS cache directory for downloaded ONNX models.
///
/// Lookup precedence:
/// 1. `STEMFORGE_MODEL_DIR`
/// 2. `XDG_CACHE_HOME/stemforge/models`
/// 3. `HOME/.cache/stemforge/models`
/// 4. `LOCALAPPDATA/stemforge/models`
/// 5. `std::env::temp_dir()/stemforge-models`
#[must_use]
pub fn default_model_cache_dir() -> PathBuf {
    if let Some(dir) = non_empty_env_os("STEMFORGE_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    if let Some(xdg) = non_empty_env_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("stemforge").join("models");
    }
    if let Some(home) = non_empty_env_os("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("stemforge")
            .join("models");
    }
    if let Some(local) = non_empty_env_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("stemforge").join("models");
    }
    std::env::temp_dir().join("stemforge-models")
}

fn non_empty_env_os(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key).filter(|v| !v.is_empty())
}

/// Detect the recommended ORT memory profile for this machine.
///
/// - On Linux, parses `MemTotal` from `/proc/meminfo`.
/// - On macOS, queries `sysctl -n hw.memsize`.
/// - Returns [`MemoryProfile::LowRam`] when total RAM is `<= 8 GiB`, otherwise
///   [`MemoryProfile::Balanced`]. On other targets (or if memory detection fails),
///   safely falls back to [`MemoryProfile::Balanced`].
#[must_use]
pub fn detect_recommended_memory_profile() -> MemoryProfile {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = fs::read_to_string("/proc/meminfo")
            && let Some(total_bytes) = parse_meminfo_total_bytes(&content)
        {
            return profile_for_total_ram_bytes(total_bytes);
        }
        MemoryProfile::Balanced
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            && output.status.success()
            && let Ok(stdout) = std::str::from_utf8(&output.stdout)
            && let Some(total_bytes) = parse_sysctl_memsize_bytes(stdout)
        {
            return profile_for_total_ram_bytes(total_bytes);
        }
        MemoryProfile::Balanced
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        MemoryProfile::Balanced
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_total_bytes(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib_str = rest.split_whitespace().next()?;
            let kib = kib_str.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

#[cfg(any(target_os = "macos", test))]
fn parse_sysctl_memsize_bytes(stdout: &str) -> Option<u64> {
    stdout.trim().parse::<u64>().ok()
}

#[cfg(any(target_os = "linux", target_os = "macos", test))]
const fn profile_for_total_ram_bytes(total_bytes: u64) -> MemoryProfile {
    if total_bytes <= LOW_RAM_THRESHOLD_BYTES {
        MemoryProfile::LowRam
    } else {
        MemoryProfile::Balanced
    }
}

/// Stream-hash a file on disk and return its lowercase 64-character hex SHA-256 digest.
pub fn sha256_file(path: &Path) -> Result<String, CoreError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; HASH_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// RAII cleanup guard ensuring temporary `.part` files are deleted on any error,
/// checksum mismatch, or cancellation unless explicitly disarmed after rename.
struct PartFileGuard {
    path: PathBuf,
    armed: bool,
}

impl PartFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PartFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// HTTPS model store with streaming SHA-256 verification, atomic promotion, and cancellation.
#[derive(Debug, Clone)]
pub struct HttpModelStore {
    manifest: ModelManifest,
    cache_dir: PathBuf,
}

impl HttpModelStore {
    /// Create a model store for `manifest` cached under `cache_dir`.
    #[must_use]
    pub fn new(manifest: ModelManifest, cache_dir: PathBuf) -> Self {
        Self {
            manifest,
            cache_dir,
        }
    }

    /// Create the default HTDemucs 4-stem store using [`default_model_cache_dir`].
    #[must_use]
    pub fn default_htdemucs() -> Self {
        Self::new(HTDEMUCS_4S_FP16, default_model_cache_dir())
    }

    #[must_use]
    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    fn make_part_path(&self) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = PART_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        self.cache_dir.join(format!(
            "{}.{}.{nanos}.{seq}.part",
            self.manifest.filename,
            std::process::id(),
        ))
    }
}

impl ModelStore for HttpModelStore {
    fn model_path(&self) -> PathBuf {
        self.cache_dir.join(self.manifest.filename)
    }

    fn is_cached_and_valid(&self) -> Result<bool, CoreError> {
        let path = self.model_path();
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(CoreError::Io(err)),
        };
        if !meta.is_file() {
            return Ok(false);
        }
        let actual = sha256_file(&path)?;
        Ok(actual.eq_ignore_ascii_case(self.manifest.sha256))
    }

    fn ensure_available(
        &self,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(ModelDownloadProgress),
    ) -> Result<PathBuf, CoreError> {
        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        let final_path = self.model_path();
        if self.is_cached_and_valid()? {
            let cached_bytes = fs::metadata(&final_path)?.len();
            on_progress(ModelDownloadProgress {
                downloaded_bytes: cached_bytes,
                total_bytes: Some(cached_bytes),
            });
            return Ok(final_path);
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        fs::create_dir_all(&self.cache_dir)?;

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_recv_response(Some(RECV_RESPONSE_TIMEOUT))
            .timeout_per_read(Some(PER_READ_TIMEOUT))
            .build()
            .into();

        let response = agent.get(self.manifest.url).call().map_err(|err| {
            CoreError::Model(format!(
                "HTTP request failed for '{}': {err}",
                self.manifest.url
            ))
        })?;

        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        let total_bytes: Option<u64> = response
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .or_else(|| (self.manifest.expected_bytes > 0).then_some(self.manifest.expected_bytes));

        let mut part_guard = PartFileGuard::new(self.make_part_path());
        let part_file = File::create(part_guard.path())?;
        let mut writer = BufWriter::new(part_file);
        let mut reader = response.into_body().into_reader();
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; DOWNLOAD_CHUNK_BYTES];
        let mut downloaded_bytes: u64 = 0;

        on_progress(ModelDownloadProgress {
            downloaded_bytes: 0,
            total_bytes,
        });

        loop {
            if cancel.load(Ordering::Relaxed) {
                drop(writer);
                return Err(CoreError::Cancelled);
            }
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                drop(writer);
                return Err(CoreError::Cancelled);
            }
            let chunk = buf.get(..n).ok_or_else(|| {
                CoreError::Model("download read length exceeded buffer capacity".to_owned())
            })?;
            writer.write_all(chunk)?;
            hasher.update(chunk);
            downloaded_bytes = downloaded_bytes.saturating_add(n as u64);
            on_progress(ModelDownloadProgress {
                downloaded_bytes,
                total_bytes,
            });
        }

        writer.flush()?;
        drop(writer);

        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        let actual = hex_lower(&hasher.finalize());
        if !actual.eq_ignore_ascii_case(self.manifest.sha256) {
            return Err(CoreError::Model(format!(
                "SHA-256 mismatch for '{}': expected {}, got {actual}",
                self.manifest.filename, self.manifest.sha256
            )));
        }

        promote_part_file(part_guard.path(), &final_path)?;
        part_guard.disarm();

        Ok(final_path)
    }
}

/// Atomically promote a verified `.part` file into `final_path`.
///
/// Calls `fs::rename` directly first so POSIX platforms preserve atomic replacement
/// of an existing file in a single syscall; only if rename fails and `final_path`
/// already exists (e.g. Windows replace semantics) removes the stale target and retries.
fn promote_part_file(part_path: &Path, final_path: &Path) -> std::io::Result<()> {
    match fs::rename(part_path, final_path) {
        Ok(()) => Ok(()),
        Err(_) if final_path.exists() => {
            fs::remove_file(final_path)?;
            fs::rename(part_path, final_path)
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_threshold_and_os_parsers_select_low_ram_at_or_below_8_gib() {
        let gib = 1024_u64 * 1024 * 1024;
        assert_eq!(profile_for_total_ram_bytes(4 * gib), MemoryProfile::LowRam);
        assert_eq!(profile_for_total_ram_bytes(8 * gib), MemoryProfile::LowRam);
        assert_eq!(
            profile_for_total_ram_bytes(8 * gib + 1),
            MemoryProfile::Balanced
        );
        assert_eq!(
            profile_for_total_ram_bytes(16 * gib),
            MemoryProfile::Balanced
        );

        let mem_4g = "MemTotal:        4194304 kB\nMemFree:         1000000 kB\n";
        let mem_8g_exact = "MemTotal:        8388608 kB\n";
        let mem_16g = "MemTotal:       16384000 kB\n";
        let malformed = "MemFree:         1000000 kB\n";

        assert_eq!(parse_meminfo_total_bytes(mem_4g), Some(4 * gib));
        assert_eq!(
            profile_for_total_ram_bytes(parse_meminfo_total_bytes(mem_4g).unwrap()),
            MemoryProfile::LowRam
        );

        assert_eq!(parse_meminfo_total_bytes(mem_8g_exact), Some(8 * gib));
        assert_eq!(
            profile_for_total_ram_bytes(parse_meminfo_total_bytes(mem_8g_exact).unwrap()),
            MemoryProfile::LowRam
        );

        assert_eq!(
            parse_meminfo_total_bytes(mem_16g),
            Some(16_384_000_u64 * 1024)
        );
        assert_eq!(
            profile_for_total_ram_bytes(parse_meminfo_total_bytes(mem_16g).unwrap()),
            MemoryProfile::Balanced
        );
        assert_eq!(parse_meminfo_total_bytes(malformed), None);

        assert_eq!(parse_sysctl_memsize_bytes("8589934592\n"), Some(8 * gib));
        assert_eq!(
            profile_for_total_ram_bytes(parse_sysctl_memsize_bytes("8589934592\n").unwrap()),
            MemoryProfile::LowRam
        );
        assert_eq!(parse_sysctl_memsize_bytes("17179869184\n"), Some(16 * gib));
        assert_eq!(
            profile_for_total_ram_bytes(parse_sysctl_memsize_bytes("17179869184\n").unwrap()),
            MemoryProfile::Balanced
        );
        assert_eq!(parse_sysctl_memsize_bytes("not-a-number\n"), None);
    }
}
