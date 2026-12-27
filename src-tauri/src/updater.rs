//! Secure cross-platform update infrastructure built on the official Tauri 2 updater.
//!
//! Keeps update endpoints, transport validation, cryptographic signature checks,
//! staging, maintenance admission control, installation and restart authority in Rust.
//! Production endpoints remain disabled until signed distribution is explicitly approved.

use super::{Reply, Workspace, library, media, queue};
use base64::Engine;
use reqwest::redirect::Policy as RedirectPolicy;
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tauri::{
    AppHandle, Emitter, Manager, Runtime,
    utils::{config::BundleType, platform::bundle_type},
};
use tauri_plugin_updater::{RemoteRelease, RemoteReleaseInner, UpdaterExt};
use url::Url;

pub const SUPPORTED_TARGETS: &[&str] = &["darwin-aarch64", "windows-x86_64", "linux-x86_64"];

const STATE_SCHEMA_VERSION: u32 = 1;
const MAX_STATE_BYTES: u64 = 64 * 1024;
const MAX_METADATA_BYTES: u64 = 256 * 1024;
const MAX_NOTES_BYTES: usize = 32 * 1024;
const MAX_SIGNATURE_BYTES: usize = 4 * 1024;
const DEFAULT_MAX_ARTIFACT_BYTES: u64 = 512 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const METADATA_TIMEOUT: Duration = Duration::from_secs(20);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const PROGRESS_STEP_BYTES: u64 = 128 * 1024;
const STAGED_FILENAME: &str = "verified-update.bin";
const STATE_FILENAME: &str = "state.json";
const LOCK_FILENAME: &str = "update.lock";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn host_target() -> Option<&'static str> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some("darwin-aarch64")
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Some("windows-x86_64")
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Some("linux-x86_64")
    } else {
        None
    }
}

pub fn build_profile() -> &'static str {
    if cfg!(feature = "private-media") {
        "private-media"
    } else if cfg!(feature = "packaged") {
        "packaged"
    } else {
        "development"
    }
}

/// Active media, export, batch or model operation categories that block update installation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    Image,
    Export,
    Video,
    Batch,
    Model,
}

#[derive(Default)]
struct GateState {
    sleep: crate::power::Sleep,
    image: usize,
    export: usize,
    video: usize,
    batch: usize,
    model: usize,
    installing: bool,
}

impl GateState {
    fn busy_reason(&self, queue_busy: bool) -> Option<&'static str> {
        if self.installing {
            Some("update_in_progress")
        } else if self.video > 0 {
            Some("video_job")
        } else if self.batch > 0 {
            Some("batch_job")
        } else if self.image > 0 {
            Some("image_job")
        } else if self.export > 0 {
            Some("export_job")
        } else if self.model > 0 {
            Some("model_operation")
        } else if queue_busy {
            Some("pending_queue")
        } else {
            None
        }
    }
}

/// Exclusive native maintenance gate shared across processing, export, queue, model and update paths.
#[derive(Clone, Default)]
pub struct MaintenanceGate {
    state: Arc<Mutex<GateState>>,
}

pub struct JobGuard {
    gate: Arc<Mutex<GateState>>,
    kind: JobKind,
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = self.gate.lock() {
            let slot = match self.kind {
                JobKind::Image => &mut state.image,
                JobKind::Export => &mut state.export,
                JobKind::Video => &mut state.video,
                JobKind::Batch => &mut state.batch,
                JobKind::Model => &mut state.model,
            };
            *slot = slot.saturating_sub(1);
        }
    }
}

pub struct InstallGuard {
    gate: Arc<Mutex<GateState>>,
    active: bool,
}

impl InstallGuard {
    pub fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for InstallGuard {
    fn drop(&mut self) {
        if self.active
            && let Ok(mut state) = self.gate.lock()
        {
            state.installing = false;
        }
    }
}

impl MaintenanceGate {
    pub(crate) fn sleep_state<T>(
        &self,
        f: impl FnOnce(&mut crate::power::Sleep) -> T,
    ) -> Option<T> {
        self.state.lock().ok().map(|mut gate| f(&mut gate.sleep))
    }

    pub fn begin_job(&self, kind: JobKind) -> Reply<JobGuard> {
        let mut state = self.state.lock().map_err(|_| "update_busy:")?;
        if state.installing {
            return Err("update_in_progress:".into());
        }
        state.sleep.interrupt_countdown();
        match kind {
            JobKind::Image => state.image += 1,
            JobKind::Export => state.export += 1,
            JobKind::Video => state.video += 1,
            JobKind::Batch => state.batch += 1,
            JobKind::Model => state.model += 1,
        }
        Ok(JobGuard {
            gate: Arc::clone(&self.state),
            kind,
        })
    }

    pub fn ensure_not_installing(&self) -> Reply<()> {
        let state = self.state.lock().map_err(|_| "update_busy:")?;
        if state.installing {
            return Err("update_in_progress:".into());
        }
        Ok(())
    }

    pub fn busy_reason(&self, queue_busy: bool) -> Option<&'static str> {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.busy_reason(queue_busy))
    }

    pub fn try_begin_install(&self, queue_busy: bool) -> Reply<InstallGuard> {
        let mut state = self.state.lock().map_err(|_| "update_busy:")?;
        if let Some(reason) = state.busy_reason(queue_busy) {
            return Err(if reason == "update_in_progress" {
                "update_in_progress:".into()
            } else {
                format!("update_busy:{reason}")
            });
        }
        state.installing = true;
        Ok(InstallGuard {
            gate: Arc::clone(&self.state),
            active: true,
        })
    }
}

/// Platform and packaging eligibility for self-replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlatformCapability {
    pub target: Option<&'static str>,
    pub installer_kind: Option<&'static str>,
    pub self_update_supported: bool,
    pub disabled_reason: Option<&'static str>,
}

pub fn evaluate_platform_capability(
    target: Option<&'static str>,
    profile: &str,
    bundle: Option<BundleType>,
    appimage_path: Option<&Path>,
) -> PlatformCapability {
    let Some(target) = target.filter(|t| SUPPORTED_TARGETS.contains(t)) else {
        return PlatformCapability {
            target: None,
            installer_kind: None,
            self_update_supported: false,
            disabled_reason: Some("update_unsupported_platform:"),
        };
    };

    if profile == "private-media" {
        return PlatformCapability {
            target: Some(target),
            installer_kind: None,
            self_update_supported: false,
            disabled_reason: Some("update_private_profile:"),
        };
    }

    match target {
        "darwin-aarch64" => match bundle {
            Some(BundleType::App) => PlatformCapability {
                target: Some(target),
                installer_kind: Some("app"),
                self_update_supported: true,
                disabled_reason: None,
            },
            None => PlatformCapability {
                target: Some(target),
                installer_kind: Some("app"),
                self_update_supported: false,
                disabled_reason: Some("update_unbundled_build:"),
            },
            _ => PlatformCapability {
                target: Some(target),
                installer_kind: None,
                self_update_supported: false,
                disabled_reason: Some("update_unsupported_installer:"),
            },
        },
        "windows-x86_64" => match bundle {
            Some(BundleType::Nsis) => PlatformCapability {
                target: Some(target),
                installer_kind: Some("nsis"),
                self_update_supported: true,
                disabled_reason: None,
            },
            Some(BundleType::Msi) => PlatformCapability {
                target: Some(target),
                installer_kind: Some("msi"),
                self_update_supported: false,
                disabled_reason: Some("update_unsupported_installer:"),
            },
            None => PlatformCapability {
                target: Some(target),
                installer_kind: Some("nsis"),
                self_update_supported: false,
                disabled_reason: Some("update_unbundled_build:"),
            },
            _ => PlatformCapability {
                target: Some(target),
                installer_kind: None,
                self_update_supported: false,
                disabled_reason: Some("update_unsupported_installer:"),
            },
        },
        "linux-x86_64" => match bundle {
            Some(BundleType::Deb | BundleType::Rpm) => PlatformCapability {
                target: Some(target),
                installer_kind: None,
                self_update_supported: false,
                disabled_reason: Some("update_package_managed:"),
            },
            Some(BundleType::AppImage) => {
                if appimage_path.is_some_and(is_writable_regular_file) {
                    PlatformCapability {
                        target: Some(target),
                        installer_kind: Some("appimage"),
                        self_update_supported: true,
                        disabled_reason: None,
                    }
                } else {
                    PlatformCapability {
                        target: Some(target),
                        installer_kind: Some("appimage"),
                        self_update_supported: false,
                        disabled_reason: Some("update_readonly_install:"),
                    }
                }
            }
            None => PlatformCapability {
                target: Some(target),
                installer_kind: Some("appimage"),
                self_update_supported: false,
                disabled_reason: Some("update_unbundled_build:"),
            },
            _ => PlatformCapability {
                target: Some(target),
                installer_kind: None,
                self_update_supported: false,
                disabled_reason: Some("update_unsupported_installer:"),
            },
        },
        _ => PlatformCapability {
            target: None,
            installer_kind: None,
            self_update_supported: false,
            disabled_reason: Some("update_unsupported_platform:"),
        },
    }
}

fn is_writable_regular_file(path: &Path) -> bool {
    let Ok(meta) = path.symlink_metadata() else {
        return false;
    };
    if !meta.is_file() || meta.permissions().readonly() {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    parent
        .metadata()
        .is_ok_and(|m| m.is_dir() && !m.permissions().readonly())
}

/// Hardened runtime configuration parsed from `tauri.conf.json` (`plugins.updater`).
#[derive(Clone, Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PluginUpdaterConfig {
    #[serde(default)]
    pub endpoints: Vec<String>,
    #[serde(default)]
    pub pubkey: String,
    #[serde(default)]
    pub require_signed_version: bool,
    #[serde(default)]
    pub allow_downgrades: bool,
    #[serde(default)]
    pub dangerous_insecure_transport_protocol: bool,
    #[serde(default)]
    pub dangerous_accept_invalid_certs: bool,
    #[serde(default)]
    pub dangerous_accept_invalid_hostnames: bool,
}

#[derive(Clone, Debug)]
pub struct RuntimeUpdateConfig {
    pub endpoints: Vec<Url>,
    pub pubkey: String,
    pub max_artifact_bytes: u64,
    #[cfg(test)]
    pub allow_loopback_http: bool,
}

impl RuntimeUpdateConfig {
    pub fn from_plugin_config(cfg: &PluginUpdaterConfig) -> Result<Option<Self>, String> {
        if cfg.dangerous_insecure_transport_protocol
            || cfg.dangerous_accept_invalid_certs
            || cfg.dangerous_accept_invalid_hostnames
            || cfg.allow_downgrades
            || !cfg.require_signed_version
        {
            return Err("update_unsafe_config:".into());
        }
        if cfg.endpoints.is_empty() && cfg.pubkey.trim().is_empty() {
            return Ok(None);
        }
        if cfg.endpoints.is_empty() || cfg.pubkey.trim().is_empty() {
            return Err("update_incomplete_config:".into());
        }
        let mut endpoints = Vec::with_capacity(cfg.endpoints.len());
        for raw in &cfg.endpoints {
            let url = parse_and_validate_url(raw, false)?;
            endpoints.push(url);
        }
        validate_pubkey_encoding(&cfg.pubkey)?;
        Ok(Some(Self {
            endpoints,
            pubkey: cfg.pubkey.clone(),
            max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            #[cfg(test)]
            allow_loopback_http: false,
        }))
    }

    fn allows_loopback_http(&self) -> bool {
        #[cfg(test)]
        {
            self.allow_loopback_http
        }
        #[cfg(not(test))]
        {
            false
        }
    }
}

pub fn parse_and_validate_url(raw: &str, allow_loopback_http: bool) -> Reply<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 2048 || trimmed.chars().any(char::is_control) {
        return Err("update_unsafe_url:".into());
    }
    let url = Url::parse(trimmed).map_err(|_| "update_unsafe_url:")?;
    validate_url(&url, allow_loopback_http)?;
    Ok(url)
}

pub fn validate_url(url: &Url, allow_loopback_http: bool) -> Reply<()> {
    if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
        return Err("update_unsafe_url:".into());
    }
    let Some(host) = url.host() else {
        return Err("update_unsafe_url:".into());
    };
    if url.scheme() == "https" {
        return Ok(());
    }
    #[cfg(test)]
    if allow_loopback_http && url.scheme() == "http" {
        let loopback = match host {
            url::Host::Ipv4(ip) => ip.is_loopback(),
            url::Host::Ipv6(ip) => ip.is_loopback(),
            url::Host::Domain(_) => false,
        };
        if loopback {
            return Ok(());
        }
    }
    let _ = (host, allow_loopback_http);
    Err("update_unsafe_url:".into())
}

fn validate_pubkey_encoding(pubkey_b64: &str) -> Reply<()> {
    if pubkey_b64.is_empty() || pubkey_b64.len() > MAX_SIGNATURE_BYTES {
        return Err("update_invalid_key:".into());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(pubkey_b64.trim())
        .map_err(|_| "update_invalid_key:")?;
    let text = std::str::from_utf8(&decoded).map_err(|_| "update_invalid_key:")?;
    if text.lines().count() < 2 {
        return Err("update_invalid_key:".into());
    }
    Ok(())
}

fn validate_signature_encoding(sig_b64: &str) -> Reply<()> {
    if sig_b64.is_empty() || sig_b64.len() > MAX_SIGNATURE_BYTES {
        return Err("update_invalid_signature:".into());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(sig_b64.trim())
        .map_err(|_| "update_invalid_signature:")?;
    let text = std::str::from_utf8(&decoded).map_err(|_| "update_invalid_signature:")?;
    if !text.lines().any(|l| l.starts_with("trusted comment: ")) {
        return Err("update_invalid_signature:".into());
    }
    Ok(())
}

fn parse_sha256_hex(raw: &str) -> Reply<[u8; 32]> {
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("update_malformed_metadata:".into());
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&raw[i * 2..i * 2 + 2], 16)
            .map_err(|_| "update_malformed_metadata:")?;
    }
    Ok(out)
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Version comparison outcome against the effective floor (`max(current, highest_installed)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionDecision {
    UpdateAvailable,
    UpToDate,
    DowngradeRejected { floor: Version, remote: Version },
    PrereleaseRejected(Version),
}

pub fn compare_versions(
    current: &Version,
    highest_installed: Option<&Version>,
    remote: &Version,
) -> VersionDecision {
    if !remote.pre.is_empty() {
        return VersionDecision::PrereleaseRejected(remote.clone());
    }
    let floor = match highest_installed {
        Some(high) if high > current => high,
        _ => current,
    };
    if remote > floor {
        VersionDecision::UpdateAvailable
    } else if remote == floor {
        VersionDecision::UpToDate
    } else {
        VersionDecision::DowngradeRejected {
            floor: floor.clone(),
            remote: remote.clone(),
        }
    }
}

/// Validated release metadata ready for user presentation or explicit download approval.
#[derive(Clone, Debug, Serialize)]
pub struct AvailableRelease {
    pub version: String,
    pub pub_date: Option<String>,
    pub notes: Option<String>,
    pub video_models: Option<Vec<String>>,
    pub target: String,
    pub download_url: String,
    pub expected_size: Option<u64>,
    pub expected_sha256: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ValidatedRelease {
    pub info: AvailableRelease,
    pub matched_platform_key: String,
    pub download_url: Url,
    pub expected_size: Option<u64>,
    pub expected_sha256: Option<[u8; 32]>,
    pub raw_json: serde_json::Value,
    pub source_endpoint: Url,
}

#[derive(Clone, Copy, Debug)]
pub struct VersionFloor<'a> {
    pub current: &'a Version,
    pub highest_installed: Option<&'a Version>,
}

#[derive(Clone, Copy, Debug)]
pub struct ManifestContext<'a> {
    pub floor: VersionFloor<'a>,
    pub target: &'a str,
    pub installer_kind: Option<&'a str>,
    pub max_artifact_bytes: u64,
    pub allow_loopback_http: bool,
}

#[derive(Clone, Debug)]
pub enum CheckOutcome {
    UpToDate,
    Available(Box<ValidatedRelease>),
}

pub fn parse_and_validate_manifest(
    bytes: &[u8],
    ctx: &ManifestContext<'_>,
    source_endpoint: Url,
) -> Reply<CheckOutcome> {
    if !SUPPORTED_TARGETS.contains(&ctx.target) {
        return Err("update_unsupported_platform:".into());
    }
    if bytes.is_empty() || bytes.len() as u64 > MAX_METADATA_BYTES {
        return Err("update_malformed_metadata:".into());
    }
    let raw_json: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|_| "update_malformed_metadata:")?;
    let obj = raw_json.as_object().ok_or("update_malformed_metadata:")?;

    // Require explicit target-keyed `platforms` map so incompatible platforms cannot slip through.
    let platforms_obj = obj
        .get("platforms")
        .and_then(serde_json::Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or("update_malformed_metadata:")?;

    // Reuse Tauri's official RemoteRelease parser for SemVer and RFC 3339 pub_date validation.
    let release: RemoteRelease =
        serde_json::from_value(raw_json.clone()).map_err(|_| "update_malformed_metadata:")?;

    if release
        .notes
        .as_ref()
        .is_some_and(|n| n.len() > MAX_NOTES_BYTES)
    {
        return Err("update_malformed_metadata:".into());
    }

    match compare_versions(
        ctx.floor.current,
        ctx.floor.highest_installed,
        &release.version,
    ) {
        VersionDecision::UpToDate => return Ok(CheckOutcome::UpToDate),
        VersionDecision::DowngradeRejected { floor, remote } => {
            return Err(format!("update_downgrade:{remote}<{floor}"));
        }
        VersionDecision::PrereleaseRejected(v) => {
            return Err(format!("update_prerelease:{v}"));
        }
        VersionDecision::UpdateAvailable => {}
    }

    let RemoteReleaseInner::Static { platforms } = &release.data else {
        return Err("update_malformed_metadata:".into());
    };

    let mut candidates = Vec::with_capacity(2);
    if let Some(kind) = ctx.installer_kind {
        candidates.push(format!("{}-{kind}", ctx.target));
    }
    candidates.push(ctx.target.to_string());

    let (matched_key, entry) = candidates
        .iter()
        .find_map(|key| platforms.get(key).map(|entry| (key.clone(), entry)))
        .ok_or_else(|| format!("update_incompatible_platform:{}", ctx.target))?;

    validate_url(&entry.url, ctx.allow_loopback_http)?;
    validate_signature_encoding(&entry.signature)?;

    let raw_platform = platforms_obj
        .get(&matched_key)
        .and_then(serde_json::Value::as_object)
        .ok_or("update_malformed_metadata:")?;

    let expected_size = match raw_platform.get("size") {
        None => None,
        Some(v) => {
            let n = v.as_u64().ok_or("update_malformed_metadata:")?;
            if n == 0 || n > ctx.max_artifact_bytes {
                return Err("update_artifact_too_large:".into());
            }
            Some(n)
        }
    };

    let expected_sha256 = match raw_platform.get("sha256") {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or("update_malformed_metadata:")?;
            Some(parse_sha256_hex(s)?)
        }
    };

    let pub_date = obj
        .get("pub_date")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);

    let info = AvailableRelease {
        version: release.version.to_string(),
        pub_date,
        notes: release.notes.clone(),
        video_models: raw_json
            .pointer("/video/models")
            .and_then(|models| models.as_object())
            .map(|models| models.keys().cloned().collect()),
        target: matched_key.clone(),
        download_url: entry.url.to_string(),
        expected_size,
        expected_sha256: expected_sha256.as_ref().map(hex_encode),
    };

    Ok(CheckOutcome::Available(Box::new(ValidatedRelease {
        info,
        matched_platform_key: matched_key,
        download_url: entry.url.clone(),
        expected_size,
        expected_sha256,
        raw_json,
        source_endpoint,
    })))
}

fn build_http_client(
    timeout: Duration,
    allow_loopback_http: bool,
) -> Reply<reqwest::blocking::Client> {
    let policy = RedirectPolicy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_REDIRECTS {
            return attempt.error("too many redirects");
        }
        if validate_url(attempt.url(), allow_loopback_http).is_err() {
            return attempt.error("unsafe redirect URL");
        }
        attempt.follow()
    });
    reqwest::blocking::Client::builder()
        .https_only(!allow_loopback_http)
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(timeout)
        .redirect(policy)
        .user_agent(concat!("ResoGlide-Updater/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|_| "update_network:".into())
}

fn read_bounded(mut reader: impl Read, max_bytes: u64) -> Reply<Vec<u8>> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let n = reader.read(&mut chunk).map_err(|_| "update_network:")?;
        if n == 0 {
            break;
        }
        if out.len() as u64 + n as u64 > max_bytes {
            return Err("update_malformed_metadata:".into());
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

/// Fetches update metadata from configured endpoints sequentially without touching user media.
pub fn fetch_release_metadata(
    config: &RuntimeUpdateConfig,
    current_version: &Version,
    highest_installed: Option<&Version>,
    target: &str,
    installer_kind: Option<&str>,
) -> Reply<CheckOutcome> {
    let allow_loopback = config.allows_loopback_http();
    let client = build_http_client(METADATA_TIMEOUT, allow_loopback)?;
    let mut last_err = "update_endpoint_unavailable:".to_string();

    for endpoint in &config.endpoints {
        validate_url(endpoint, allow_loopback)?;
        let response = match client
            .get(endpoint.clone())
            .header(reqwest::header::ACCEPT, "application/json")
            .send()
        {
            Ok(res) => res,
            Err(err) => {
                if err.is_redirect() {
                    last_err = "update_unsafe_url:".into();
                } else {
                    last_err = "update_network:".into();
                }
                continue;
            }
        };

        let status = response.status();
        if status == reqwest::StatusCode::NO_CONTENT {
            return Ok(CheckOutcome::UpToDate);
        }
        if !status.is_success() {
            last_err = format!("update_endpoint_unavailable:{}", status.as_u16());
            continue;
        }
        if response
            .content_length()
            .is_some_and(|n| n > MAX_METADATA_BYTES)
        {
            last_err = "update_malformed_metadata:".into();
            continue;
        }
        let body = match read_bounded(response, MAX_METADATA_BYTES) {
            Ok(b) => b,
            Err(e) => {
                last_err = e;
                continue;
            }
        };
        let ctx = ManifestContext {
            floor: VersionFloor {
                current: current_version,
                highest_installed,
            },
            target,
            installer_kind,
            max_artifact_bytes: config.max_artifact_bytes,
            allow_loopback_http: allow_loopback,
        };
        return parse_and_validate_manifest(&body, &ctx, endpoint.clone());
    }

    Err(last_err)
}

/// Builds a configured Tauri updater and restores a validated release with `require_signed_version` enforced.
fn restore_tauri_update<R: Runtime>(
    app: &AppHandle<R>,
    release: &ValidatedRelease,
    pubkey: &str,
    current_version: &Version,
    highest_installed: Option<&Version>,
    executable_override: Option<&Path>,
) -> Reply<tauri_plugin_updater::Update> {
    let current = current_version.clone();
    let highest = highest_installed.cloned();
    let mut builder = app
        .updater_builder()
        .pubkey(pubkey)
        .target(release.matched_platform_key.clone())
        .version_comparator(move |_, remote| {
            compare_versions(&current, highest.as_ref(), &remote.version)
                == VersionDecision::UpdateAvailable
        });
    if let Some(exe) = executable_override {
        builder = builder.executable_path(exe);
    }
    // `UpdaterBuilder::endpoints` rejects non-HTTPS in release builds; pass an HTTPS placeholder
    // when restoring from already-fetched metadata (no network request is performed by restore_update).
    let endpoint_for_builder = if release.source_endpoint.scheme() == "https" {
        release.source_endpoint.clone()
    } else {
        Url::parse("https://updates.invalid/restore").expect("valid static URL")
    };
    let updater = builder
        .endpoints(vec![endpoint_for_builder])
        .map_err(map_plugin_error)?
        .build()
        .map_err(map_plugin_error)?;
    updater
        .restore_update(release.raw_json.clone())
        .map_err(map_plugin_error)?
        .ok_or_else(|| "update_not_newer:".into())
}

fn map_plugin_error(err: tauri_plugin_updater::Error) -> String {
    use tauri_plugin_updater::Error;
    match err {
        Error::MissingSignedVersion => "update_missing_signed_version:".into(),
        Error::SignedVersionMismatch { signed, announced } => {
            format!("update_signed_version_mismatch:{signed}!={announced}")
        }
        Error::Minisign(_) | Error::Base64(_) | Error::SignatureUtf8(_) => {
            "update_invalid_signature:".into()
        }
        Error::InsecureTransportProtocol => "update_unsafe_url:".into(),
        Error::TargetNotFound(t) => format!("update_incompatible_platform:{t}"),
        Error::TargetsNotFound(_) => "update_incompatible_platform:".into(),
        Error::InvalidUpdaterFormat | Error::BinaryNotFoundInArchive => {
            "update_invalid_package:".into()
        }
        Error::TempDirNotOnSameMountPoint | Error::TempDirNotFound => {
            "update_staging_error:".into()
        }
        Error::PreviousAppNotRestored(p) => format!("update_restore_required:{}", p.display()),
        Error::EmptyEndpoints => "update_disabled:".into(),
        Error::UnsupportedOs | Error::UnsupportedArch => "update_unsupported_platform:".into(),
        other => format!("update_failed:{other}"),
    }
}

/// Verified artifact persisted in private staging storage, decoupled from installation.
#[derive(Clone, Debug)]
pub struct StagedArtifact {
    pub release: ValidatedRelease,
    pub path: PathBuf,
    pub bytes_len: u64,
    pub sha256: [u8; 32],
}

fn ensure_private_dir(path: &Path) -> Reply<()> {
    if let Ok(meta) = path.symlink_metadata()
        && !meta.is_dir()
    {
        return Err("update_io:".into());
    }
    fs::create_dir_all(path).map_err(|_| "update_io:")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|_| "update_io:")?;
    }
    Ok(())
}

/// Downloads a validated release to private staging with bounded memory/disk, interruption
/// detection, cancellation, optional SHA-256 verification and mandatory Tauri Minisign verification.
pub fn download_and_verify_artifact<R: Runtime>(
    app: &AppHandle<R>,
    store: &UpdateStore,
    config: &RuntimeUpdateConfig,
    release: &ValidatedRelease,
    floor: VersionFloor<'_>,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Reply<StagedArtifact> {
    let allow_loopback = config.allows_loopback_http();
    validate_url(&release.download_url, allow_loopback)?;

    let staging_dir = store.staging_dir();
    ensure_private_dir(store.root())?;
    ensure_private_dir(&staging_dir)?;

    let client = build_http_client(DOWNLOAD_TIMEOUT, allow_loopback)?;
    let mut response = client
        .get(release.download_url.clone())
        .header(reqwest::header::ACCEPT, "application/octet-stream")
        .send()
        .map_err(|e| {
            if e.is_redirect() {
                "update_unsafe_url:".to_string()
            } else {
                "update_network:".to_string()
            }
        })?;

    if !response.status().is_success() {
        return Err(format!(
            "update_download_failed:{}",
            response.status().as_u16()
        ));
    }

    let content_length = response.content_length();
    if let Some(len) = content_length
        && (len == 0 || len > config.max_artifact_bytes)
    {
        return Err("update_artifact_too_large:".into());
    }
    if let (Some(declared), Some(expected)) = (content_length, release.expected_size)
        && declared != expected
    {
        return Err("update_interrupted_download:".into());
    }
    let total = content_length.or(release.expected_size);

    // Dropping `temp` on any early error deletes partial bytes automatically.
    let mut temp = tempfile::NamedTempFile::new_in(&staging_dir).map_err(|_| "update_io:")?;
    let mut hasher = Sha256::new();
    let mut received: u64 = 0;
    let mut last_reported: u64 = 0;
    let mut buf = [0u8; 64 * 1024];

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("update_cancelled:".into());
        }
        let n = response
            .read(&mut buf)
            .map_err(|_| "update_interrupted_download:")?;
        if n == 0 {
            break;
        }
        let next = received
            .checked_add(n as u64)
            .ok_or("update_artifact_too_large:")?;
        if next > config.max_artifact_bytes {
            return Err("update_artifact_too_large:".into());
        }
        temp.write_all(&buf[..n]).map_err(|_| "update_io:")?;
        hasher.update(&buf[..n]);
        received = next;
        if received - last_reported >= PROGRESS_STEP_BYTES || total == Some(received) {
            on_progress(received, total);
            last_reported = received;
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("update_cancelled:".into());
    }
    if received == 0 {
        return Err("update_interrupted_download:".into());
    }
    if content_length.is_some_and(|expected| received != expected) {
        return Err("update_interrupted_download:".into());
    }
    if release
        .expected_size
        .is_some_and(|expected| received != expected)
    {
        return Err("update_interrupted_download:".into());
    }

    let sha256: [u8; 32] = hasher.finalize().into();
    if release
        .expected_sha256
        .is_some_and(|expected| sha256 != expected)
    {
        return Err("update_checksum_mismatch:".into());
    }

    temp.flush().map_err(|_| "update_io:")?;
    temp.as_file().sync_all().map_err(|_| "update_io:")?;

    let bytes = fs::read(temp.path()).map_err(|_| "update_io:")?;
    if bytes.len() as u64 != received {
        return Err("update_interrupted_download:".into());
    }

    // Cryptographically verify the artifact and its signed version using tauri-plugin-updater.
    let tauri_update = restore_tauri_update(
        app,
        release,
        &config.pubkey,
        floor.current,
        floor.highest_installed,
        None,
    )?;
    tauri_update.verify(&bytes).map_err(map_plugin_error)?;

    if received != last_reported {
        on_progress(received, total);
    }

    let dest = staging_dir.join(STAGED_FILENAME);
    if dest.symlink_metadata().is_ok() {
        let _ = fs::remove_file(&dest);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("update_cancelled:".into());
    }
    temp.persist(&dest).map_err(|_| "update_io:")?;

    Ok(StagedArtifact {
        release: release.clone(),
        path: dest,
        bytes_len: received,
        sha256,
    })
}

/// Isolated local persistence for updater preferences, version floor and install recovery markers.
/// Stored in the build's update directory without touching history, models or jobs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PendingInstall {
    pub target_version: String,
    pub previous_version: String,
    pub target_platform: String,
    pub started_at_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct InterruptedInstall {
    pub target_version: String,
    pub previous_version: String,
    pub observed_version: String,
    pub detected_at_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedUpdateState {
    pub schema_version: u32,
    pub auto_check: bool,
    pub highest_installed_version: Option<String>,
    pub pending_install: Option<PendingInstall>,
    pub interrupted_install: Option<InterruptedInstall>,
    pub last_checked_ms: Option<u64>,
    pub last_error: Option<String>,
}

impl Default for PersistedUpdateState {
    fn default() -> Self {
        Self {
            schema_version: STATE_SCHEMA_VERSION,
            auto_check: true,
            highest_installed_version: None,
            pending_install: None,
            interrupted_install: None,
            last_checked_ms: None,
            last_error: None,
        }
    }
}

impl PersistedUpdateState {
    fn valid(&self) -> bool {
        self.schema_version == STATE_SCHEMA_VERSION
            && self
                .highest_installed_version
                .as_deref()
                .is_none_or(|v| Version::parse(v).is_ok())
            && self.pending_install.as_ref().is_none_or(|p| {
                Version::parse(&p.target_version).is_ok()
                    && Version::parse(&p.previous_version).is_ok()
            })
            && self.last_error.as_ref().is_none_or(|e| e.len() <= 512)
    }

    fn record_check(&mut self, error: Option<String>) {
        if error.is_none() {
            self.last_checked_ms = Some(now_ms());
        }
        self.last_error = error;
    }

    pub fn highest_version(&self) -> Option<Version> {
        self.highest_installed_version
            .as_deref()
            .and_then(|v| Version::parse(v).ok())
    }
}

#[derive(Clone, Debug)]
pub struct UpdateStore(pub PathBuf);

impl UpdateStore {
    pub fn local<R: Runtime>(app: &AppHandle<R>) -> Reply<Self> {
        let data = app.path().app_local_data_dir().map_err(|_| "update_io:")?;
        Ok(Self::for_build(&data, current_platform_capability(app)))
    }

    fn for_build(data: &Path, capability: PlatformCapability) -> Self {
        // A loose executable must never advance the install's version floor
        // or clean up an installer staged by the installed application.
        Self(data.join(if capability.self_update_supported {
            "updates"
        } else {
            "updates-local"
        }))
    }

    pub fn root(&self) -> &Path {
        &self.0
    }

    pub fn staging_dir(&self) -> PathBuf {
        self.0.join("staging")
    }

    fn state_path(&self) -> PathBuf {
        self.0.join(STATE_FILENAME)
    }

    pub fn try_lock(&self) -> Reply<File> {
        ensure_private_dir(&self.0)?;
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.0.join(LOCK_FILENAME))
            .map_err(|_| "update_io:")?;
        file.try_lock().map_err(|_| "update_busy:other_instance")?;
        Ok(file)
    }

    fn lock_blocking(&self) -> Reply<File> {
        ensure_private_dir(&self.0)?;
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.0.join(LOCK_FILENAME))
            .map_err(|_| "update_io:")?;
        file.lock().map_err(|_| "update_io:")?;
        Ok(file)
    }

    fn read_unlocked(&self) -> Reply<PersistedUpdateState> {
        let path = self.state_path();
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(PersistedUpdateState::default());
            }
            Ok(meta) if meta.is_file() && meta.len() <= MAX_STATE_BYTES => {}
            _ => return Err("update_state_corrupt:".into()),
        }
        let data =
            resoglide_core::media::bounded(&path, MAX_STATE_BYTES).map_err(|_| "update_io:")?;
        let state: PersistedUpdateState =
            serde_json::from_slice(&data).map_err(|_| "update_state_corrupt:")?;
        if !state.valid() {
            return Err("update_state_corrupt:".into());
        }
        Ok(state)
    }

    fn write_unlocked(&self, state: &PersistedUpdateState) -> Reply<()> {
        if !state.valid() {
            return Err("update_state_corrupt:".into());
        }
        ensure_private_dir(&self.0)?;
        let data = serde_json::to_vec_pretty(state).map_err(|_| "update_io:")?;
        if data.len() as u64 > MAX_STATE_BYTES {
            return Err("update_io:".into());
        }
        let mut tmp = tempfile::NamedTempFile::new_in(&self.0).map_err(|_| "update_io:")?;
        tmp.write_all(&data).map_err(|_| "update_io:")?;
        tmp.as_file().sync_all().map_err(|_| "update_io:")?;
        tmp.persist(self.state_path()).map_err(|_| "update_io:")?;
        Ok(())
    }

    pub fn load(&self) -> Reply<PersistedUpdateState> {
        let _lock = self.lock_blocking()?;
        self.read_unlocked()
    }

    pub fn update<T>(&self, f: impl FnOnce(&mut PersistedUpdateState) -> T) -> Reply<T> {
        let _lock = self.lock_blocking()?;
        let mut state = self.read_unlocked()?;
        let res = f(&mut state);
        self.write_unlocked(&state)?;
        Ok(res)
    }

    /// Removes transient staged downloads left by interrupted downloads or crashes.
    pub fn clean_staging(&self) {
        let dir = self.staging_dir();
        if let Ok(meta) = dir.symlink_metadata()
            && meta.is_dir()
            && let Ok(entries) = fs::read_dir(&dir)
        {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.symlink_metadata().is_ok_and(|m| m.is_file()) {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }

    /// Runs offline on startup: cleans stale staging files, updates the highest installed
    /// version floor, and reconciles any pending install marker without entering restart loops.
    pub fn reconcile_startup(&self, current_version: &Version) -> Reply<PersistedUpdateState> {
        self.clean_staging();
        self.update(|state| {
            let floor_updated = match state.highest_version() {
                Some(prev) if current_version > &prev => true,
                None => true,
                _ => false,
            };
            if floor_updated {
                state.highest_installed_version = Some(current_version.to_string());
            }

            if let Some(pending) = state.pending_install.take() {
                let target_ver = Version::parse(&pending.target_version).ok();
                if target_ver.as_ref().is_some_and(|t| current_version >= t) {
                    state.interrupted_install = None;
                    state.last_error = None;
                } else {
                    state.interrupted_install = Some(InterruptedInstall {
                        target_version: pending.target_version,
                        previous_version: pending.previous_version,
                        observed_version: current_version.to_string(),
                        detected_at_ms: now_ms(),
                    });
                }
            }
            state.clone()
        })
    }
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UpdatePhase {
    Disabled,
    Idle,
    Checking,
    UpToDate,
    Available,
    Downloading,
    Downloaded,
    Installing,
    RestartRequired,
    Error,
}

#[derive(Clone, Debug, Serialize)]
pub struct UpdateSnapshot {
    pub current_version: String,
    pub target: Option<String>,
    pub profile: String,
    pub configured: bool,
    pub self_update_supported: bool,
    pub disabled_reason: Option<String>,
    pub auto_check: bool,
    pub phase: UpdatePhase,
    pub available: Option<AvailableRelease>,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub busy_reason: Option<String>,
    pub last_checked_ms: Option<u64>,
    pub last_error: Option<String>,
    pub interrupted_install: Option<InterruptedInstall>,
}

struct ManagerState {
    phase: UpdatePhase,
    available: Option<ValidatedRelease>,
    staged: Option<StagedArtifact>,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    last_error: Option<String>,
    restart_version: Option<String>,
}

impl Default for ManagerState {
    fn default() -> Self {
        Self {
            phase: UpdatePhase::Idle,
            available: None,
            staged: None,
            downloaded_bytes: 0,
            total_bytes: None,
            last_error: None,
            restart_version: None,
        }
    }
}

#[derive(Default)]
pub struct UpdaterManager {
    operation: Mutex<()>,
    state: Mutex<ManagerState>,
    cancel_download: Arc<AtomicBool>,
}

impl UpdaterManager {
    // Snapshot reads and cancellation stay responsive during blocking work.
    fn begin_operation(&self) -> Reply<std::sync::MutexGuard<'_, ()>> {
        self.operation
            .try_lock()
            .map_err(|_| "update_busy:updater_active".into())
    }

    pub(crate) fn sleep_guard(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        let guard = self.begin_operation().ok()?;
        let state = self.state.lock().ok()?;
        match state.phase {
            UpdatePhase::Checking
            | UpdatePhase::Downloading
            | UpdatePhase::Installing
            | UpdatePhase::RestartRequired => None,
            _ => Some(guard),
        }
    }

    pub fn cancel_download(&self) {
        self.cancel_download.store(true, Ordering::Relaxed);
    }

    fn reset_download_cancel(&self) {
        self.cancel_download.store(false, Ordering::Relaxed);
    }
}

fn read_plugin_config<R: Runtime>(app: &AppHandle<R>) -> PluginUpdaterConfig {
    app.config()
        .plugins
        .0
        .get("updater")
        .and_then(|v| serde_json::from_value::<PluginUpdaterConfig>(v.clone()).ok())
        .unwrap_or_default()
}

fn current_platform_capability<R: Runtime>(app: &AppHandle<R>) -> PlatformCapability {
    #[cfg(target_os = "linux")]
    let appimage = app.env().appimage;
    #[cfg(not(target_os = "linux"))]
    let appimage: Option<std::ffi::OsString> = {
        let _ = app;
        None
    };
    let bundle = bundle_type();
    // Tauri defaults to App even for a loose macOS executable.
    #[cfg(target_os = "macos")]
    let bundle = bundle.filter(|_| {
        std::env::current_exe().ok().is_some_and(|exe| {
            exe.parent()
                .is_some_and(|dir| dir.ends_with("Contents/MacOS"))
                && exe
                    .ancestors()
                    .nth(3)
                    .and_then(Path::extension)
                    .is_some_and(|ext| ext == "app")
        })
    });
    evaluate_platform_capability(
        host_target(),
        build_profile(),
        bundle,
        appimage.as_deref().map(Path::new),
    )
}

fn build_snapshot<R: Runtime>(app: &AppHandle<R>) -> Reply<UpdateSnapshot> {
    let current_version = app.package_info().version.to_string();
    let capability = current_platform_capability(app);
    let plugin_cfg = read_plugin_config(app);
    let config_result = RuntimeUpdateConfig::from_plugin_config(&plugin_cfg);
    let configured = matches!(config_result, Ok(Some(_)));

    let disabled_reason = match (&capability.disabled_reason, &config_result) {
        (Some(reason), _) => Some((*reason).to_string()),
        (None, Err(err)) => Some(err.clone()),
        (None, Ok(None)) => Some("update_disabled:".into()),
        (None, Ok(Some(_))) => None,
    };

    let persisted = UpdateStore::local(app)?.load()?;
    let queue_busy = app
        .try_state::<Mutex<queue::Queue>>()
        .and_then(|q| q.lock().ok().map(|g| g.has_active_or_pending()))
        .unwrap_or(false);
    let busy_reason = app
        .try_state::<MaintenanceGate>()
        .and_then(|g| g.busy_reason(queue_busy))
        .map(str::to_owned);

    let mgr = app.state::<UpdaterManager>();
    let state = mgr.state.lock().map_err(|_| "update_busy:")?;

    let phase = if !configured && matches!(state.phase, UpdatePhase::Idle | UpdatePhase::Disabled) {
        UpdatePhase::Disabled
    } else {
        state.phase.clone()
    };

    Ok(UpdateSnapshot {
        current_version,
        target: capability.target.map(str::to_owned),
        profile: build_profile().into(),
        configured,
        self_update_supported: capability.self_update_supported,
        disabled_reason,
        auto_check: persisted.auto_check,
        phase,
        available: state.available.as_ref().map(|r| r.info.clone()),
        downloaded_bytes: state.downloaded_bytes,
        total_bytes: state.total_bytes,
        busy_reason,
        last_checked_ms: persisted.last_checked_ms,
        last_error: state.last_error.clone().or(persisted.last_error),
        interrupted_install: persisted.interrupted_install,
    })
}

/// Runs strictly offline during application startup to clean stale staging artifacts and
/// reconcile version history / interrupted installation markers.
pub fn reconcile_startup<R: Runtime>(app: &AppHandle<R>) {
    if let Ok(store) = UpdateStore::local(app) {
        let _ = store.reconcile_startup(&app.package_info().version);
    }
}

/// Read-only local status snapshot. Never contacts the network.
#[tauri::command]
pub async fn update_status(app: AppHandle) -> Reply<UpdateSnapshot> {
    tauri::async_runtime::spawn_blocking(move || build_snapshot(&app))
        .await
        .map_err(|e| e.to_string())?
}

/// Updates persisted local updater preferences (`auto_check`). Never contacts the network.
#[tauri::command]
pub async fn update_preferences(app: AppHandle, auto_check: bool) -> Reply<UpdateSnapshot> {
    tauri::async_runtime::spawn_blocking(move || {
        let store = UpdateStore::local(&app)?;
        store.update(|s| {
            s.auto_check = auto_check;
        })?;
        build_snapshot(&app)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Explicit update check against configured HTTPS endpoints.
/// When production endpoints are disabled, returns cleanly without network activity.
#[tauri::command]
pub async fn check_for_updates(app: AppHandle) -> Reply<UpdateSnapshot> {
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<UpdaterManager>();
        crate::power::cancel(&app);
        let _operation = manager.begin_operation()?;
        let capability = current_platform_capability(&app);
        if !capability.self_update_supported {
            return build_snapshot(&app);
        }
        let Some(target) = capability.target else {
            return Err("update_unsupported_platform:".into());
        };
        let plugin_cfg = read_plugin_config(&app);
        let Some(config) = RuntimeUpdateConfig::from_plugin_config(&plugin_cfg)? else {
            return build_snapshot(&app);
        };

        let store = UpdateStore::local(&app)?;
        let persisted = store.load()?;
        {
            let mgr = app.state::<UpdaterManager>();
            let mut st = mgr.state.lock().map_err(|_| "update_busy:")?;
            if !matches!(
                st.phase,
                UpdatePhase::Idle
                    | UpdatePhase::UpToDate
                    | UpdatePhase::Error
                    | UpdatePhase::Available
            ) {
                return Err("update_busy:updater_active".into());
            }
            st.phase = UpdatePhase::Checking;
            st.last_error = None;
        }

        let current_version = app.package_info().version.clone();

        let result = fetch_release_metadata(
            &config,
            &current_version,
            persisted.highest_version().as_ref(),
            target,
            capability.installer_kind,
        );

        let mut st = manager.state.lock().map_err(|_| "update_busy:")?;
        st.available = None;
        st.staged = None;
        st.downloaded_bytes = 0;
        st.total_bytes = None;
        match result {
            Ok(CheckOutcome::UpToDate) => st.phase = UpdatePhase::UpToDate,
            Ok(CheckOutcome::Available(release)) => {
                st.total_bytes = release.expected_size;
                st.phase = UpdatePhase::Available;
                st.available = Some(*release);
            }
            Err(err) => {
                st.phase = UpdatePhase::Error;
                st.last_error = Some(err);
            }
        }
        store.update(|s| s.record_check(st.last_error.clone()))?;
        drop(st);
        build_snapshot(&app)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Downloads and cryptographically verifies the explicitly approved release version.
#[tauri::command]
pub async fn download_update(app: AppHandle, version: String) -> Reply<UpdateSnapshot> {
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<UpdaterManager>();
        crate::power::cancel(&app);
        let _operation = manager.begin_operation()?;
        if let Some(reason) = current_platform_capability(&app).disabled_reason {
            return Err(reason.into());
        }
        let plugin_cfg = read_plugin_config(&app);
        let Some(config) = RuntimeUpdateConfig::from_plugin_config(&plugin_cfg)? else {
            return Err("update_disabled:".into());
        };
        let store = UpdateStore::local(&app)?;
        let persisted = store.load()?;
        let release = {
            let mgr = app.state::<UpdaterManager>();
            let mut st = mgr.state.lock().map_err(|_| "update_busy:")?;
            if st.phase != UpdatePhase::Available {
                return Err("update_busy:updater_active".into());
            }
            let release = st
                .available
                .clone()
                .filter(|r| r.info.version == version)
                .ok_or("update_version_mismatch:")?;
            mgr.reset_download_cancel();
            st.phase = UpdatePhase::Downloading;
            st.downloaded_bytes = 0;
            st.total_bytes = release.expected_size;
            st.last_error = None;
            release
        };

        let current_version = app.package_info().version.clone();
        let cancel = Arc::clone(&app.state::<UpdaterManager>().cancel_download);

        let result = download_and_verify_artifact(
            &app,
            &store,
            &config,
            &release,
            VersionFloor {
                current: &current_version,
                highest_installed: persisted.highest_version().as_ref(),
            },
            &cancel,
            |received, total| {
                if let Ok(mut st) = app.state::<UpdaterManager>().state.lock() {
                    st.downloaded_bytes = received;
                    st.total_bytes = total;
                }
                let _ = app.emit("update-progress", (received, total, "downloading"));
            },
        );

        let mgr = app.state::<UpdaterManager>();
        let mut st = mgr.state.lock().map_err(|_| "update_busy:")?;
        match result {
            Ok(staged) => {
                st.downloaded_bytes = staged.bytes_len;
                st.total_bytes = Some(staged.bytes_len);
                st.staged = Some(staged);
                st.phase = UpdatePhase::Downloaded;
                st.last_error = None;
                let _ = app.emit(
                    "update-progress",
                    (st.downloaded_bytes, st.total_bytes, "verified"),
                );
            }
            Err(err) => {
                st.staged = None;
                st.downloaded_bytes = 0;
                st.phase = if err == "update_cancelled:" {
                    UpdatePhase::Available
                } else {
                    UpdatePhase::Error
                };
                st.last_error = (err != "update_cancelled:").then_some(err.clone());
                let _ = store.update(|s| {
                    s.last_error = st.last_error.clone();
                });
                drop(st);
                return Err(err);
            }
        }
        drop(st);
        build_snapshot(&app)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn cancel_update_download(app: AppHandle) {
    app.state::<UpdaterManager>().cancel_download();
}

/// Acquires the exclusive maintenance gate, re-verifies the staged artifact, persists an
/// install recovery marker, closes open media handles, and installs via `tauri-plugin-updater`.
#[tauri::command]
pub async fn install_update(app: AppHandle, version: String) -> Reply<UpdateSnapshot> {
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<UpdaterManager>();
        crate::power::cancel(&app);
        let _operation = manager.begin_operation()?;
        let capability = current_platform_capability(&app);
        if !capability.self_update_supported {
            return Err(capability
                .disabled_reason
                .unwrap_or("update_unsupported_platform:")
                .into());
        }
        let plugin_cfg = read_plugin_config(&app);
        let Some(config) = RuntimeUpdateConfig::from_plugin_config(&plugin_cfg)? else {
            return Err("update_disabled:".into());
        };

        let staged = {
            let mgr = app.state::<UpdaterManager>();
            let st = mgr.state.lock().map_err(|_| "update_busy:")?;
            if st.phase != UpdatePhase::Downloaded {
                return Err("update_not_downloaded:".into());
            }
            st.staged
                .clone()
                .filter(|s| s.release.info.version == version)
                .ok_or("update_not_downloaded:")?
        };

        // Check queue state and acquire the exclusive maintenance gate without cancelling any job.
        let queue_busy = app
            .state::<Mutex<queue::Queue>>()
            .lock()
            .map_err(|_| "update_busy:queue")?
            .has_active_or_pending();
        let _install_guard = app
            .state::<MaintenanceGate>()
            .try_begin_install(queue_busy)?;

        // Re-check workspace mutex, queue state and cross-instance model & update locks under gate.
        let ws_state = app.state::<Mutex<Workspace>>();
        let mut ws = ws_state.try_lock().map_err(|_| "update_busy:workspace")?;
        if app
            .state::<Mutex<queue::Queue>>()
            .lock()
            .map_err(|_| "update_busy:queue")?
            .has_active_or_pending()
        {
            return Err("update_busy:pending_queue".into());
        }
        let lib = library::Library::new(&app)?;
        let lib_lease = lib.lease().map_err(|_| "update_busy:model_operation")?;

        let store = UpdateStore::local(&app)?;
        let update_lock = store.try_lock()?;
        let persisted = store.read_unlocked()?;
        if persisted.pending_install.is_some() {
            return Err("update_busy:other_instance".into());
        }
        let current_version = app.package_info().version.clone();

        // Re-read and cryptographically re-verify staged bytes before touching the installation.
        let verified = (|| -> Reply<_> {
            let bytes = resoglide_core::media::bounded(&staged.path, staged.bytes_len)
                .map_err(|_| "update_not_downloaded:")?;
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            if bytes.len() as u64 != staged.bytes_len || digest != staged.sha256 {
                let _ = fs::remove_file(&staged.path);
                return Err("update_checksum_mismatch:".into());
            }

            let tauri_update = restore_tauri_update(
                &app,
                &staged.release,
                &config.pubkey,
                &current_version,
                persisted.highest_version().as_ref(),
                None,
            )?;
            tauri_update.verify(&bytes).map_err(map_plugin_error)?;

            Ok((bytes, tauri_update))
        })();
        let (bytes, tauri_update) = verified.inspect_err(|err| {
            if let Ok(mut st) = manager.state.lock() {
                st.phase = UpdatePhase::Error;
                st.staged = None;
                st.last_error = Some(err.clone());
            }
        })?;

        // Persist pending install marker and close open media preview handles / ONNX runner
        // before handing off to the native installer (Windows exits inside `install`).
        let mut next_state = persisted.clone();
        next_state.pending_install = Some(PendingInstall {
            target_version: staged.release.info.version.clone(),
            previous_version: current_version.to_string(),
            target_platform: staged.release.matched_platform_key.clone(),
            started_at_ms: now_ms(),
        });
        next_state.last_error = None;
        store.write_unlocked(&next_state)?;

        {
            let mgr = app.state::<UpdaterManager>();
            let mut st = mgr.state.lock().map_err(|_| "update_busy:")?;
            st.phase = UpdatePhase::Installing;
            st.last_error = None;
        }

        ws.runner = None;
        library::Warmup::discard(&app);
        app.state::<media::Media>().clear();
        drop(ws);

        if let Err(err) = tauri_update.install(&bytes) {
            let msg = map_plugin_error(err);
            next_state.pending_install = None;
            next_state.last_error = Some(msg.clone());
            let _ = store.write_unlocked(&next_state);
            if let Ok(mut st) = app.state::<UpdaterManager>().state.lock() {
                st.phase = UpdatePhase::Error;
                st.last_error = Some(msg.clone());
            }
            return Err(msg);
        }

        // On macOS and Linux, replacement succeeded and the app awaits a safe restart.
        let _ = fs::remove_file(&staged.path);
        {
            let mgr = app.state::<UpdaterManager>();
            let mut st = mgr.state.lock().map_err(|_| "update_busy:")?;
            st.staged = None;
            st.phase = UpdatePhase::RestartRequired;
            st.restart_version = Some(staged.release.info.version.clone());
            st.last_error = None;
        }
        // Release the exclusive install lock until restart is requested so the snapshot reports
        // `restart_required` cleanly; restart itself re-acquires the gate.
        drop(update_lock);
        drop(lib_lease);
        drop(_install_guard);
        build_snapshot(&app)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Safely restarts the application after a verified update has been installed.
#[tauri::command]
pub async fn restart_for_update(app: AppHandle) -> Reply<()> {
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<UpdaterManager>();
        crate::power::cancel(&app);
        let _operation = manager.begin_operation()?;
        {
            let mgr = app.state::<UpdaterManager>();
            let st = mgr.state.lock().map_err(|_| "update_busy:")?;
            if st.phase != UpdatePhase::RestartRequired || st.restart_version.is_none() {
                return Err("update_not_installed:".into());
            }
        }
        let queue_busy = app
            .state::<Mutex<queue::Queue>>()
            .lock()
            .map_err(|_| "update_busy:queue")?
            .has_active_or_pending();
        let mut guard = app
            .state::<MaintenanceGate>()
            .try_begin_install(queue_busy)?;
        let ws_state = app.state::<Mutex<Workspace>>();
        let mut ws = ws_state.try_lock().map_err(|_| "update_busy:workspace")?;
        if app
            .state::<Mutex<queue::Queue>>()
            .lock()
            .map_err(|_| "update_busy:queue")?
            .has_active_or_pending()
        {
            return Err("update_busy:pending_queue".into());
        }
        let lib = library::Library::new(&app)?;
        let _lease = lib.lease().map_err(|_| "update_busy:model_operation")?;
        let _lock = UpdateStore::local(&app)?.try_lock()?;
        ws.runner = None;
        library::Warmup::discard(&app);
        app.state::<media::Media>().clear();
        drop(ws);
        guard.disarm();
        app.restart();
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests;
