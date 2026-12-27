use super::*;
use base64::engine::general_purpose::STANDARD as B64;
use ed25519_compact::KeyPair;
use serde_json::json;
use std::{
    io::{BufRead, BufReader},
    net::{SocketAddr, TcpListener},
    sync::atomic::AtomicBool,
    thread,
};

/// Ephemeral in-memory Minisign Ed25519 test keypair. Never persisted or committed.
struct EphemeralMinisignKey {
    key_id: [u8; 8],
    pair: KeyPair,
}

impl EphemeralMinisignKey {
    fn generate() -> Self {
        let pair = KeyPair::generate();
        let mut key_id = [0u8; 8];
        let digest = Sha256::digest(pair.pk.as_ref());
        key_id.copy_from_slice(&digest[..8]);
        Self { key_id, pair }
    }

    /// Base64-encoded Minisign public key text, matching `tauri.conf.json` / `tauri signer`.
    fn pubkey_b64(&self) -> String {
        let mut raw = Vec::with_capacity(42);
        raw.extend_from_slice(b"Ed");
        raw.extend_from_slice(&self.key_id);
        raw.extend_from_slice(self.pair.pk.as_ref());
        let id_hex = self
            .key_id
            .iter()
            .rev()
            .map(|b| format!("{b:02X}"))
            .collect::<String>();
        let pub_text = format!(
            "untrusted comment: minisign public key: {id_hex}\n{}",
            B64.encode(&raw)
        );
        B64.encode(pub_text.as_bytes())
    }

    /// Produces a real Minisign legacy Ed25519 signature accepted by `tauri-plugin-updater`.
    fn sign_b64(&self, data: &[u8], trusted_comment: &str) -> String {
        let sig = self.pair.sk.sign(data, None);
        let mut line2 = Vec::with_capacity(74);
        line2.extend_from_slice(b"Ed");
        line2.extend_from_slice(&self.key_id);
        line2.extend_from_slice(sig.as_ref());

        let mut global_msg = Vec::with_capacity(64 + trusted_comment.len());
        global_msg.extend_from_slice(sig.as_ref());
        global_msg.extend_from_slice(trusted_comment.as_bytes());
        let global_sig = self.pair.sk.sign(&global_msg, None);

        let sig_text = format!(
            "untrusted comment: signature from ephemeral test key\n{}\ntrusted comment: {}\n{}",
            B64.encode(&line2),
            trusted_comment,
            B64.encode(global_sig.as_ref())
        );
        B64.encode(sig_text.as_bytes())
    }
}

fn mock_app() -> tauri::App<tauri::test::MockRuntime> {
    let mut context = tauri::test::mock_context(tauri::test::noop_assets());
    context.config_mut().plugins.0.insert(
        "updater".into(),
        json!({
            "pubkey": "",
            "endpoints": [],
            "requireSignedVersion": true,
            "allowDowngrades": false,
            "dangerousInsecureTransportProtocol": false,
            "windows": { "installMode": "passive" }
        }),
    );
    tauri::test::mock_builder()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(MaintenanceGate::default())
        .manage(UpdaterManager::default())
        .manage(Mutex::new(Workspace::default()))
        .manage(Mutex::new(queue::Queue::default()))
        .manage(media::Media::default())
        .build(context)
        .expect("mock tauri app")
}

fn manifest_json(
    version: &str,
    target: &str,
    download_url: &str,
    signature_b64: &str,
    sha256: Option<&str>,
    size: Option<u64>,
) -> Vec<u8> {
    let mut entry = serde_json::Map::new();
    entry.insert("url".into(), json!(download_url));
    entry.insert("signature".into(), json!(signature_b64));
    if let Some(h) = sha256 {
        entry.insert("sha256".into(), json!(h));
    }
    if let Some(n) = size {
        entry.insert("size".into(), json!(n));
    }
    let mut platforms = serde_json::Map::new();
    platforms.insert(target.into(), serde_json::Value::Object(entry));
    serde_json::to_vec(&json!({
        "version": version,
        "pub_date": "2026-12-17T00:00:00Z",
        "notes": "Isolated test release",
        "platforms": platforms,
    }))
    .unwrap()
}

fn spawn_single_response(raw_response: Vec<u8>) -> (SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        if let Ok((mut socket, _)) = listener.accept() {
            let _ = socket.set_read_timeout(Some(Duration::from_secs(5)));
            let mut reader = BufReader::new(&mut socket);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if line == "\r\n" => break,
                    Ok(_) => {}
                }
            }
            let _ = socket.write_all(&raw_response);
            let _ = socket.flush();
        }
    });
    (addr, handle)
}

fn http_ok(content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    resp.extend_from_slice(body);
    resp
}

#[test]
fn production_release_configuration_is_hardened() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let version = env!("CARGO_PKG_VERSION");
    let workspace = root.parent().unwrap();
    let core = fs::read_to_string(workspace.join("Cargo.toml")).unwrap();
    assert!(
        core.lines()
            .any(|line| line == format!("version = \"{version}\""))
    );
    let package: serde_json::Value =
        serde_json::from_slice(&fs::read(workspace.join("package.json")).unwrap()).unwrap();
    assert_eq!(package["version"], version);

    let conf_raw = fs::read_to_string(root.join("tauri.conf.json")).unwrap();
    let conf: serde_json::Value = serde_json::from_str(&conf_raw).unwrap();
    assert!(conf.get("version").is_none());
    assert_eq!(conf["bundle"]["active"], json!(false));
    assert_eq!(conf["bundle"]["createUpdaterArtifacts"], json!(false));

    let updater_val = &conf["plugins"]["updater"];
    let plugin_cfg: PluginUpdaterConfig = serde_json::from_value(updater_val.clone()).unwrap();
    assert_eq!(
        plugin_cfg.endpoints,
        vec!["https://github.com/DttHiper/ResoGlide/releases/latest/download/latest.json"]
    );
    assert!(!plugin_cfg.pubkey.is_empty());
    assert!(plugin_cfg.require_signed_version);
    assert!(!plugin_cfg.allow_downgrades);
    assert!(!plugin_cfg.dangerous_insecure_transport_protocol);
    assert!(!plugin_cfg.dangerous_accept_invalid_certs);
    assert!(!plugin_cfg.dangerous_accept_invalid_hostnames);
    assert!(
        RuntimeUpdateConfig::from_plugin_config(&plugin_cfg)
            .unwrap()
            .is_some()
    );

    // Webview capabilities must never expose generic updater or process restart permissions.
    let caps = conf["app"]["security"]["capabilities"].as_array().unwrap();
    for cap in caps {
        for perm in cap["permissions"].as_array().unwrap() {
            let s = perm.as_str().unwrap();
            assert!(!s.starts_with("updater:"), "unexpected capability {s}");
            assert!(!s.starts_with("process:"), "unexpected capability {s}");
        }
    }

    // Unsafe configuration toggles must fail closed.
    let mut unsafe_cfg = plugin_cfg.clone();
    unsafe_cfg.allow_downgrades = true;
    assert_eq!(
        RuntimeUpdateConfig::from_plugin_config(&unsafe_cfg).unwrap_err(),
        "update_unsafe_config:"
    );

    let mut unverified_ver = plugin_cfg.clone();
    unverified_ver.require_signed_version = false;
    assert_eq!(
        RuntimeUpdateConfig::from_plugin_config(&unverified_ver).unwrap_err(),
        "update_unsafe_config:"
    );

    let mut insecure_proto = plugin_cfg.clone();
    insecure_proto.dangerous_insecure_transport_protocol = true;
    assert_eq!(
        RuntimeUpdateConfig::from_plugin_config(&insecure_proto).unwrap_err(),
        "update_unsafe_config:"
    );

    let key = EphemeralMinisignKey::generate();
    let http_endpoint = PluginUpdaterConfig {
        endpoints: vec!["http://updates.example.invalid/latest.json".into()],
        pubkey: key.pubkey_b64(),
        require_signed_version: true,
        ..Default::default()
    };
    assert_eq!(
        RuntimeUpdateConfig::from_plugin_config(&http_endpoint).unwrap_err(),
        "update_unsafe_url:"
    );

    let missing_key = PluginUpdaterConfig {
        endpoints: vec!["https://updates.example.invalid/latest.json".into()],
        pubkey: String::new(),
        require_signed_version: true,
        ..Default::default()
    };
    assert_eq!(
        RuntimeUpdateConfig::from_plugin_config(&missing_key).unwrap_err(),
        "update_incomplete_config:"
    );
}

#[test]
fn url_policy_rejects_non_https_and_unsafe_urls() {
    assert!(parse_and_validate_url("https://updates.example.invalid/latest.json", false).is_ok());
    for bad in [
        "",
        "http://updates.example.invalid/latest.json",
        "http://127.0.0.1:8080/latest.json",
        "file:///tmp/update.tar.gz",
        "ftp://updates.example.invalid/latest.json",
        "javascript:alert(1)",
        "https://user:pass@updates.example.invalid/latest.json",
        "https://user@updates.example.invalid/latest.json",
        "https://updates.example.invalid/latest.json#frag",
        "https://updates.example.invalid/a\nb",
    ] {
        assert_eq!(
            parse_and_validate_url(bad, false).unwrap_err(),
            "update_unsafe_url:",
            "expected rejection for {bad:?}"
        );
    }
    // Even in test loopback mode, non-loopback HTTP remains rejected.
    assert!(parse_and_validate_url("http://127.0.0.1:12345/latest.json", true).is_ok());
    assert!(parse_and_validate_url("http://example.invalid/latest.json", true).is_err());

    // Release-mode tauri-plugin-updater itself rejects HTTP endpoints.
    #[cfg(not(debug_assertions))]
    {
        let app = mock_app();
        let err = app
            .updater_builder()
            .endpoints(vec![
                "http://updates.example.invalid/latest.json"
                    .parse()
                    .unwrap(),
            ])
            .err()
            .expect("release updater must reject http");
        assert!(matches!(
            err,
            tauri_plugin_updater::Error::InsecureTransportProtocol
        ));
    }
}

#[test]
fn metadata_parsing_and_validation() {
    let key = EphemeralMinisignKey::generate();
    let payload = b"sample-update-payload";
    let digest = hex_encode(&Sha256::digest(payload).into());
    let sig = key.sign_b64(
        payload,
        "timestamp:1765929600\tfile:app.tar.gz\tversion:1.2.0",
    );
    let source = Url::parse("https://updates.example.invalid/latest.json").unwrap();
    let current = Version::new(1, 0, 0);

    let valid = manifest_json(
        "1.2.0",
        "darwin-aarch64",
        "https://updates.example.invalid/1.2.0/ResoGlide.app.tar.gz",
        &sig,
        Some(&digest),
        Some(payload.len() as u64),
    );
    let ctx = ManifestContext {
        floor: VersionFloor {
            current: &current,
            highest_installed: None,
        },
        target: "darwin-aarch64",
        installer_kind: Some("app"),
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: false,
    };
    let CheckOutcome::Available(parsed) =
        parse_and_validate_manifest(&valid, &ctx, source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    assert_eq!(parsed.info.version, "1.2.0");
    assert_eq!(parsed.info.target, "darwin-aarch64");
    assert_eq!(parsed.expected_size, Some(payload.len() as u64));
    assert_eq!(
        parsed.info.expected_sha256.as_deref(),
        Some(digest.as_str())
    );

    // Malformed cases
    for bad_body in [
        b"".to_vec(),
        b"{not json".to_vec(),
        serde_json::to_vec(&json!({"version": "1.2.0"})).unwrap(),
        serde_json::to_vec(&json!({
            "version": "1.2.0",
            "url": "https://updates.example.invalid/dynamic.tar.gz",
            "signature": sig,
        }))
        .unwrap(),
        serde_json::to_vec(&json!({
            "version": "not-semver",
            "platforms": {"darwin-aarch64": {"url": "https://updates.example.invalid/a", "signature": sig}},
        }))
        .unwrap(),
        serde_json::to_vec(&json!({
            "version": "1.2.0",
            "pub_date": "not-a-date",
            "platforms": {"darwin-aarch64": {"url": "https://updates.example.invalid/a", "signature": sig}},
        }))
        .unwrap(),
        manifest_json(
            "1.2.0",
            "darwin-aarch64",
            "https://updates.example.invalid/a",
            &sig,
            Some("not-hex"),
            None,
        ),
        vec![b' '; (MAX_METADATA_BYTES + 1) as usize],
    ] {
        assert_eq!(
            parse_and_validate_manifest(&bad_body, &ctx, source.clone()).unwrap_err(),
            "update_malformed_metadata:"
        );
    }

    // Plaintext HTTP download URL inside an HTTPS manifest is rejected.
    let bad_dl = manifest_json(
        "1.2.0",
        "darwin-aarch64",
        "http://updates.example.invalid/1.2.0/ResoGlide.app.tar.gz",
        &sig,
        None,
        None,
    );
    assert_eq!(
        parse_and_validate_manifest(&bad_dl, &ctx, source.clone()).unwrap_err(),
        "update_unsafe_url:"
    );

    // Zero or oversized declared artifact size is rejected.
    let huge = manifest_json(
        "1.2.0",
        "darwin-aarch64",
        "https://updates.example.invalid/1.2.0/ResoGlide.app.tar.gz",
        &sig,
        None,
        Some(DEFAULT_MAX_ARTIFACT_BYTES + 1),
    );
    assert_eq!(
        parse_and_validate_manifest(&huge, &ctx, source).unwrap_err(),
        "update_artifact_too_large:"
    );
}

#[test]
fn version_comparison_and_downgrade_rejection() {
    let v100 = Version::new(1, 0, 0);
    let v110 = Version::new(1, 1, 0);
    let v150 = Version::new(1, 5, 0);
    let v090 = Version::new(0, 9, 0);
    let v120_beta = Version::parse("1.2.0-beta.1").unwrap();

    assert_eq!(
        compare_versions(&v100, None, &v110),
        VersionDecision::UpdateAvailable
    );
    assert_eq!(
        compare_versions(&v100, None, &v100),
        VersionDecision::UpToDate
    );
    assert_eq!(
        compare_versions(&v100, None, &v090),
        VersionDecision::DowngradeRejected {
            floor: v100.clone(),
            remote: v090.clone(),
        }
    );
    assert_eq!(
        compare_versions(&v100, None, &v120_beta),
        VersionDecision::PrereleaseRejected(v120_beta.clone())
    );
    // Persisted highest installed version prevents rollback even if running version is lower.
    assert_eq!(
        compare_versions(&v100, Some(&v150), &v110),
        VersionDecision::DowngradeRejected {
            floor: v150.clone(),
            remote: v110.clone(),
        }
    );
    assert_eq!(
        compare_versions(&v100, Some(&v150), &v150),
        VersionDecision::UpToDate
    );

    let key = EphemeralMinisignKey::generate();
    let sig = key.sign_b64(b"x", "timestamp:1\tfile:a\tversion:0.9.0");
    let source = Url::parse("https://updates.example.invalid/latest.json").unwrap();
    let downgrade_manifest = manifest_json(
        "0.9.0",
        "darwin-aarch64",
        "https://updates.example.invalid/0.9.0/app.tar.gz",
        &sig,
        None,
        None,
    );
    let ctx = ManifestContext {
        floor: VersionFloor {
            current: &v100,
            highest_installed: None,
        },
        target: "darwin-aarch64",
        installer_kind: Some("app"),
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: false,
    };
    assert!(
        parse_and_validate_manifest(&downgrade_manifest, &ctx, source.clone())
            .unwrap_err()
            .starts_with("update_downgrade:")
    );

    let pre_manifest = manifest_json(
        "1.2.0-beta.1",
        "darwin-aarch64",
        "https://updates.example.invalid/1.2.0-beta.1/app.tar.gz",
        &sig,
        None,
        None,
    );
    assert!(
        parse_and_validate_manifest(&pre_manifest, &ctx, source)
            .unwrap_err()
            .starts_with("update_prerelease:")
    );
}

#[test]
fn platform_compatibility_and_profile_gates() {
    // Discontinued Intel macOS and unknown targets are rejected.
    let intel = evaluate_platform_capability(
        Some("darwin-x86_64"),
        "packaged",
        Some(BundleType::App),
        None,
    );
    assert!(!intel.self_update_supported);
    assert_eq!(intel.disabled_reason, Some("update_unsupported_platform:"));

    // Private-media profile disables self-updates.
    let private_mac = evaluate_platform_capability(
        Some("darwin-aarch64"),
        "private-media",
        Some(BundleType::App),
        None,
    );
    assert!(!private_mac.self_update_supported);
    assert_eq!(private_mac.disabled_reason, Some("update_private_profile:"));

    // macOS arm64 App bundle supported; unbundled dev build not self-updatable.
    let mac_app = evaluate_platform_capability(
        Some("darwin-aarch64"),
        "packaged",
        Some(BundleType::App),
        None,
    );
    assert!(mac_app.self_update_supported);
    assert_eq!(mac_app.installer_kind, Some("app"));
    let mac_dev = evaluate_platform_capability(Some("darwin-aarch64"), "development", None, None);
    assert!(!mac_dev.self_update_supported);
    assert_eq!(mac_dev.disabled_reason, Some("update_unbundled_build:"));

    // Windows x64 NSIS supported; MSI explicitly kept off NSIS feed.
    let win_nsis = evaluate_platform_capability(
        Some("windows-x86_64"),
        "packaged",
        Some(BundleType::Nsis),
        None,
    );
    assert!(win_nsis.self_update_supported);
    let win_msi = evaluate_platform_capability(
        Some("windows-x86_64"),
        "packaged",
        Some(BundleType::Msi),
        None,
    );
    assert!(!win_msi.self_update_supported);
    assert_eq!(
        win_msi.disabled_reason,
        Some("update_unsupported_installer:")
    );

    // Linux x64 AppImage supported only when writable; Deb/Rpm package-managed installs rejected.
    let tmp = tempfile::tempdir().unwrap();
    let appimage = tmp.path().join("ResoGlide.AppImage");
    fs::write(&appimage, b"\x7fELFappimage").unwrap();
    let linux_ok = evaluate_platform_capability(
        Some("linux-x86_64"),
        "packaged",
        Some(BundleType::AppImage),
        Some(&appimage),
    );
    assert!(linux_ok.self_update_supported);
    assert_eq!(linux_ok.installer_kind, Some("appimage"));

    let linux_no_file = evaluate_platform_capability(
        Some("linux-x86_64"),
        "packaged",
        Some(BundleType::AppImage),
        Some(&tmp.path().join("missing.AppImage")),
    );
    assert!(!linux_no_file.self_update_supported);
    assert_eq!(
        linux_no_file.disabled_reason,
        Some("update_readonly_install:")
    );

    for pkg in [BundleType::Deb, BundleType::Rpm] {
        let managed =
            evaluate_platform_capability(Some("linux-x86_64"), "packaged", Some(pkg), None);
        assert!(!managed.self_update_supported);
        assert_eq!(managed.disabled_reason, Some("update_package_managed:"));
    }

    // Manifest missing the running platform is rejected.
    let key = EphemeralMinisignKey::generate();
    let sig = key.sign_b64(b"win", "timestamp:1\tfile:setup.exe\tversion:1.1.0");
    let win_only = manifest_json(
        "1.1.0",
        "windows-x86_64",
        "https://updates.example.invalid/1.1.0/ResoGlide-setup.exe",
        &sig,
        None,
        None,
    );
    let source = Url::parse("https://updates.example.invalid/latest.json").unwrap();
    let v100 = Version::new(1, 0, 0);
    let ctx = ManifestContext {
        floor: VersionFloor {
            current: &v100,
            highest_installed: None,
        },
        target: "darwin-aarch64",
        installer_kind: Some("app"),
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: false,
    };
    assert_eq!(
        parse_and_validate_manifest(&win_only, &ctx, source).unwrap_err(),
        "update_incompatible_platform:darwin-aarch64"
    );
}

#[test]
fn signature_verification_and_replay_protection() {
    let app = mock_app();
    let tmp = tempfile::tempdir().unwrap();
    let store = UpdateStore(tmp.path().join("updates"));
    let target = host_target().unwrap_or("darwin-aarch64");
    let current = Version::new(1, 0, 0);
    let payload = b"resoglide-verified-update-fixture-v2.0.0";
    let digest = hex_encode(&Sha256::digest(payload).into());

    let trusted_key = EphemeralMinisignKey::generate();
    let other_key = EphemeralMinisignKey::generate();

    // 1. Valid ephemeral key + signed version matches announced version -> passes.
    let valid_sig = trusted_key.sign_b64(
        payload,
        "timestamp:1765929600\tfile:ResoGlide.app.tar.gz\tversion:2.0.0",
    );
    let (dl_addr, dl_srv) = spawn_single_response(http_ok("application/octet-stream", payload));
    let dl_url = format!("http://{dl_addr}/pkg.bin");
    let manifest_bytes = manifest_json(
        "2.0.0",
        target,
        &dl_url,
        &valid_sig,
        Some(&digest),
        Some(payload.len() as u64),
    );
    let source = Url::parse(&format!("http://{dl_addr}/latest.json")).unwrap();
    let floor = VersionFloor {
        current: &current,
        highest_installed: None,
    };
    let ctx = ManifestContext {
        floor,
        target,
        installer_kind: None,
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: true,
    };
    let CheckOutcome::Available(release) =
        parse_and_validate_manifest(&manifest_bytes, &ctx, source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let config = RuntimeUpdateConfig {
        endpoints: vec![source.clone()],
        pubkey: trusted_key.pubkey_b64(),
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: true,
    };
    let cancel = AtomicBool::new(false);
    let mut progress_points = Vec::new();
    let staged = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &release,
        floor,
        &cancel,
        |got, total| progress_points.push((got, total)),
    )
    .unwrap();
    dl_srv.join().unwrap();
    assert_eq!(staged.bytes_len, payload.len() as u64);
    assert_eq!(fs::read(&staged.path).unwrap(), payload);
    assert_eq!(
        progress_points.last(),
        Some(&(payload.len() as u64, Some(payload.len() as u64)))
    );

    // Direct plugin install path also rejects tampered bytes before touching disk.
    let restored =
        restore_tauri_update(app.handle(), &release, &config.pubkey, &current, None, None).unwrap();
    assert!(matches!(
        restored.install(b"tampered-install-bytes"),
        Err(tauri_plugin_updater::Error::Minisign(_))
    ));

    // 2. Wrong public key -> rejected and staging stays clean.
    store.clean_staging();
    let wrong_key_cfg = RuntimeUpdateConfig {
        pubkey: other_key.pubkey_b64(),
        ..config.clone()
    };
    let (dl_addr2, dl_srv2) = spawn_single_response(http_ok("application/octet-stream", payload));
    let mut rel_wrong = (*release).clone();
    rel_wrong.download_url = Url::parse(&format!("http://{dl_addr2}/pkg.bin")).unwrap();
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &wrong_key_cfg,
        &rel_wrong,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    dl_srv2.join().unwrap();
    assert_eq!(err, "update_invalid_signature:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());

    // 3. Replay / version-inflation attack (signed for 1.5.0, manifest announces 2.0.0) -> rejected.
    let replayed_sig = trusted_key.sign_b64(
        payload,
        "timestamp:1765929600\tfile:ResoGlide.app.tar.gz\tversion:1.5.0",
    );
    let (dl_addr3, dl_srv3) = spawn_single_response(http_ok("application/octet-stream", payload));
    let replay_manifest = manifest_json(
        "2.0.0",
        target,
        &format!("http://{dl_addr3}/pkg.bin"),
        &replayed_sig,
        None,
        None,
    );
    let CheckOutcome::Available(replay_rel) =
        parse_and_validate_manifest(&replay_manifest, &ctx, source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &replay_rel,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    dl_srv3.join().unwrap();
    assert!(err.starts_with("update_signed_version_mismatch:"));
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());

    // 4. Unversioned signature (no `version:` in trusted comment) -> rejected.
    let unversioned_sig =
        trusted_key.sign_b64(payload, "timestamp:1765929600\tfile:ResoGlide.app.tar.gz");
    let (dl_addr4, dl_srv4) = spawn_single_response(http_ok("application/octet-stream", payload));
    let unv_manifest = manifest_json(
        "2.0.0",
        target,
        &format!("http://{dl_addr4}/pkg.bin"),
        &unversioned_sig,
        None,
        None,
    );
    let CheckOutcome::Available(unv_rel) =
        parse_and_validate_manifest(&unv_manifest, &ctx, source).unwrap()
    else {
        panic!("expected Available");
    };
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &unv_rel,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    dl_srv4.join().unwrap();
    assert_eq!(err, "update_missing_signed_version:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());
}

#[test]
fn corrupted_interrupted_and_cancelled_downloads() {
    let app = mock_app();
    let tmp = tempfile::tempdir().unwrap();
    let store = UpdateStore(tmp.path().join("updates"));
    let target = host_target().unwrap_or("darwin-aarch64");
    let current = Version::new(1, 0, 0);
    let key = EphemeralMinisignKey::generate();
    let payload = vec![0x5Au8; 1024];
    let sig = key.sign_b64(&payload, "timestamp:1\tfile:pkg\tversion:1.1.0");
    let digest = hex_encode(&Sha256::digest(&payload).into());
    let base_source = Url::parse("https://updates.example.invalid/latest.json").unwrap();
    let config = RuntimeUpdateConfig {
        endpoints: vec![base_source.clone()],
        pubkey: key.pubkey_b64(),
        max_artifact_bytes: 2048,
        allow_loopback_http: true,
    };

    let floor = VersionFloor {
        current: &current,
        highest_installed: None,
    };
    let ctx = ManifestContext {
        floor,
        target,
        installer_kind: None,
        max_artifact_bytes: config.max_artifact_bytes,
        allow_loopback_http: true,
    };

    // 1. Interrupted / truncated download (server claims 1024 bytes, sends 256 and closes).
    let mut truncated =
        b"HTTP/1.1 200 OK\r\nContent-Length: 1024\r\nConnection: close\r\n\r\n".to_vec();
    truncated.extend_from_slice(&payload[..256]);
    let (addr, srv) = spawn_single_response(truncated);
    let m = manifest_json(
        "1.1.0",
        target,
        &format!("http://{addr}/pkg"),
        &sig,
        None,
        None,
    );
    let CheckOutcome::Available(rel) =
        parse_and_validate_manifest(&m, &ctx, base_source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let cancel = AtomicBool::new(false);
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &rel,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    srv.join().unwrap();
    assert_eq!(err, "update_interrupted_download:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());

    // Retry from byte zero in the same staging directory after interruption.
    let (retry_addr, retry_server) =
        spawn_single_response(http_ok("application/octet-stream", &payload));
    let retry_manifest = manifest_json(
        "1.1.0",
        target,
        &format!("http://{retry_addr}/pkg"),
        &sig,
        None,
        None,
    );
    let CheckOutcome::Available(retry) =
        parse_and_validate_manifest(&retry_manifest, &ctx, base_source.clone()).unwrap()
    else {
        panic!("expected retry release")
    };
    let recovered = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &retry,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap();
    retry_server.join().unwrap();
    assert_eq!(fs::read(&recovered.path).unwrap(), payload);
    fs::remove_file(recovered.path).unwrap();

    // 2. Corrupted download (single flipped byte, no sha256 -> caught by Minisign).
    let mut corrupted = payload.clone();
    corrupted[500] ^= 0xFF;
    let (addr2, srv2) = spawn_single_response(http_ok("application/octet-stream", &corrupted));
    let m2 = manifest_json(
        "1.1.0",
        target,
        &format!("http://{addr2}/pkg"),
        &sig,
        None,
        None,
    );
    let CheckOutcome::Available(rel2) =
        parse_and_validate_manifest(&m2, &ctx, base_source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &rel2,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    srv2.join().unwrap();
    assert_eq!(err, "update_invalid_signature:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());

    // 3. Corrupted download with manifest SHA-256 -> caught by checksum check.
    let (addr3, srv3) = spawn_single_response(http_ok("application/octet-stream", &corrupted));
    let m3 = manifest_json(
        "1.1.0",
        target,
        &format!("http://{addr3}/pkg"),
        &sig,
        Some(&digest),
        Some(payload.len() as u64),
    );
    let CheckOutcome::Available(rel3) =
        parse_and_validate_manifest(&m3, &ctx, base_source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &rel3,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    srv3.join().unwrap();
    assert_eq!(err, "update_checksum_mismatch:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());

    // 4. Oversized artifact exceeding configured cap -> rejected before writing full payload.
    let big = vec![0x11u8; 4096];
    let (addr4, srv4) = spawn_single_response(http_ok("application/octet-stream", &big));
    let m4 = manifest_json(
        "1.1.0",
        target,
        &format!("http://{addr4}/pkg"),
        &sig,
        None,
        None,
    );
    let CheckOutcome::Available(rel4) =
        parse_and_validate_manifest(&m4, &ctx, base_source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &rel4,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    srv4.join().unwrap();
    assert_eq!(err, "update_artifact_too_large:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());

    // 5. Unsafe redirect to non-loopback HTTP -> rejected.
    let redirect_resp =
        b"HTTP/1.1 302 Found\r\nLocation: http://example.invalid/evil.bin\r\nConnection: close\r\n\r\n"
            .to_vec();
    let (addr5, srv5) = spawn_single_response(redirect_resp);
    let m5 = manifest_json(
        "1.1.0",
        target,
        &format!("http://{addr5}/pkg"),
        &sig,
        None,
        None,
    );
    let CheckOutcome::Available(rel5) =
        parse_and_validate_manifest(&m5, &ctx, base_source.clone()).unwrap()
    else {
        panic!("expected Available");
    };
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &rel5,
        floor,
        &cancel,
        |_, _| {},
    )
    .unwrap_err();
    srv5.join().unwrap();
    assert_eq!(err, "update_unsafe_url:");

    // 6. Cancelled download -> rejected cleanly with no leftover staging file.
    let (addr6, srv6) = spawn_single_response(http_ok("application/octet-stream", &payload));
    let m6 = manifest_json(
        "1.1.0",
        target,
        &format!("http://{addr6}/pkg"),
        &sig,
        None,
        None,
    );
    let CheckOutcome::Available(rel6) =
        parse_and_validate_manifest(&m6, &ctx, base_source).unwrap()
    else {
        panic!("expected Available");
    };
    let cancelled = AtomicBool::new(true);
    let err = download_and_verify_artifact(
        app.handle(),
        &store,
        &config,
        &rel6,
        floor,
        &cancelled,
        |_, _| {},
    )
    .unwrap_err();
    srv6.join().unwrap();
    assert_eq!(err, "update_cancelled:");
    assert!(fs::read_dir(store.staging_dir()).unwrap().next().is_none());
}

#[test]
fn unavailable_endpoints_and_offline_behavior() {
    let key = EphemeralMinisignKey::generate();
    let current = Version::new(1, 0, 0);

    // 1. Unreachable / closed local port fails with network error (never UpToDate).
    let closed_port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let offline_cfg = RuntimeUpdateConfig {
        endpoints: vec![
            Url::parse(&format!("http://127.0.0.1:{closed_port}/latest.json")).unwrap(),
        ],
        pubkey: key.pubkey_b64(),
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: true,
    };
    assert_eq!(
        fetch_release_metadata(&offline_cfg, &current, None, "darwin-aarch64", Some("app"))
            .unwrap_err(),
        "update_network:"
    );

    // 2. HTTP 404 returns endpoint unavailable (never UpToDate).
    let (addr404, srv404) = spawn_single_response(
        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
    );
    let cfg404 = RuntimeUpdateConfig {
        endpoints: vec![Url::parse(&format!("http://{addr404}/latest.json")).unwrap()],
        ..offline_cfg.clone()
    };
    let err =
        fetch_release_metadata(&cfg404, &current, None, "darwin-aarch64", Some("app")).unwrap_err();
    srv404.join().unwrap();
    assert_eq!(err, "update_endpoint_unavailable:404");

    // 3. HTTP 204 No Content means UpToDate.
    let (addr204, srv204) =
        spawn_single_response(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n".to_vec());
    let cfg204 = RuntimeUpdateConfig {
        endpoints: vec![Url::parse(&format!("http://{addr204}/latest.json")).unwrap()],
        ..offline_cfg.clone()
    };
    let res =
        fetch_release_metadata(&cfg204, &current, None, "darwin-aarch64", Some("app")).unwrap();
    srv204.join().unwrap();
    assert!(matches!(res, CheckOutcome::UpToDate));

    // 4. Fallback: first endpoint returns 503, second returns valid release manifest.
    let sig = key.sign_b64(b"ok", "timestamp:1\tfile:a\tversion:1.1.0");
    let body = manifest_json(
        "1.1.0",
        "darwin-aarch64",
        "https://updates.example.invalid/1.1.0/ResoGlide.app.tar.gz",
        &sig,
        None,
        None,
    );
    let (addr503, srv503) = spawn_single_response(
        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec(),
    );
    let (addr200, srv200) = spawn_single_response(http_ok("application/json", &body));
    let fallback_cfg = RuntimeUpdateConfig {
        endpoints: vec![
            Url::parse(&format!("http://{addr503}/latest.json")).unwrap(),
            Url::parse(&format!("http://{addr200}/latest.json")).unwrap(),
        ],
        ..offline_cfg
    };
    let CheckOutcome::Available(found) =
        fetch_release_metadata(&fallback_cfg, &current, None, "darwin-aarch64", Some("app"))
            .unwrap()
    else {
        panic!("expected Available from fallback endpoint");
    };
    srv503.join().unwrap();
    srv200.join().unwrap();
    assert_eq!(found.info.version, "1.1.0");

    // 5. Offline app startup & snapshot require zero network access.
    let app = mock_app();
    reconcile_startup(app.handle());
    let snap = build_snapshot(app.handle()).unwrap();
    assert!(!snap.configured);
    assert_eq!(snap.phase, UpdatePhase::Disabled);
}

#[test]
fn local_build_does_not_hide_an_available_windows_update() {
    let tmp = tempfile::tempdir().unwrap();
    let store = |bundle| {
        UpdateStore::for_build(
            tmp.path(),
            evaluate_platform_capability(Some("windows-x86_64"), "packaged", bundle, None),
        )
    };
    let installed = store(Some(BundleType::Nsis));
    let local = store(None);
    let old = Version::new(1, 3, 2);
    let new = Version::new(1, 3, 3);
    assert_eq!(installed.root(), tmp.path().join("updates"));
    installed.reconcile_startup(&old).unwrap();
    local.reconcile_startup(&new).unwrap();
    assert_eq!(local.load().unwrap().highest_version(), Some(new.clone()));
    let floor = installed.load().unwrap().highest_version();
    assert_eq!(floor.as_ref(), Some(&old));
    assert_eq!(
        compare_versions(&old, floor.as_ref(), &new),
        VersionDecision::UpdateAvailable
    );
}

#[test]
fn fresh_installs_check_at_launch_and_upgrades_preserve_opt_out() {
    let tmp = tempfile::tempdir().unwrap();
    let store = UpdateStore(tmp.path().join("updates"));
    let first = Version::new(1, 0, 0);
    assert!(store.reconcile_startup(&first).unwrap().auto_check);
    store.update(|s| s.auto_check = false).unwrap();
    assert!(
        !store
            .reconcile_startup(&Version::new(1, 1, 0))
            .unwrap()
            .auto_check
    );
}

#[test]
fn sleep_rejects_active_updater_or_pending_restart() {
    let manager = UpdaterManager::default();
    for phase in [
        UpdatePhase::Checking,
        UpdatePhase::Downloading,
        UpdatePhase::Installing,
        UpdatePhase::RestartRequired,
    ] {
        manager.state.lock().unwrap().phase = phase;
        assert!(manager.sleep_guard().is_none());
    }
    manager.state.lock().unwrap().phase = UpdatePhase::Idle;
    let guard = manager.sleep_guard().unwrap();
    assert!(manager.begin_operation().is_err());
    drop(guard);
    assert!(manager.begin_operation().is_ok());
}

#[test]
fn active_jobs_and_export_block_update_install() {
    let gate = MaintenanceGate::default();

    for (kind, expected_reason) in [
        (JobKind::Image, "update_busy:image_job"),
        (JobKind::Export, "update_busy:export_job"),
        (JobKind::Video, "update_busy:video_job"),
        (JobKind::Batch, "update_busy:batch_job"),
        (JobKind::Model, "update_busy:model_operation"),
    ] {
        let job = gate.begin_job(kind).unwrap();
        assert_eq!(
            gate.try_begin_install(false).err().as_deref(),
            Some(expected_reason)
        );
        drop(job);
    }

    // Pending queue items block installation even when no worker is currently executing.
    assert_eq!(
        gate.try_begin_install(true).err().as_deref(),
        Some("update_busy:pending_queue")
    );

    // Once idle, installation acquires exclusive maintenance mode and blocks all new jobs.
    let install = gate.try_begin_install(false).unwrap();
    assert_eq!(
        gate.ensure_not_installing().unwrap_err(),
        "update_in_progress:"
    );
    for kind in [
        JobKind::Image,
        JobKind::Export,
        JobKind::Video,
        JobKind::Batch,
        JobKind::Model,
    ] {
        assert_eq!(
            gate.begin_job(kind).err().as_deref(),
            Some("update_in_progress:")
        );
    }
    assert_eq!(
        gate.try_begin_install(false).err().as_deref(),
        Some("update_in_progress:")
    );

    // Releasing the install guard (e.g. after a pre-install failure) restores normal job admission.
    drop(install);
    let _job = gate.begin_job(JobKind::Video).unwrap();

    // Snapshot reflects active jobs without making any network requests.
    let app = mock_app();
    let active_video = app
        .state::<MaintenanceGate>()
        .begin_job(JobKind::Video)
        .unwrap();
    assert_eq!(
        build_snapshot(app.handle()).unwrap().busy_reason.as_deref(),
        Some("video_job")
    );
    drop(active_video);
    assert!(build_snapshot(app.handle()).unwrap().busy_reason.is_none());

    // Cross-instance exclusive file lock prevents concurrent update installs.
    let tmp = tempfile::tempdir().unwrap();
    let store = UpdateStore(tmp.path().join("updates"));
    let lock = store.try_lock().unwrap();
    assert_eq!(store.try_lock().unwrap_err(), "update_busy:other_instance");
    drop(lock);
    let _relocked = store.try_lock().unwrap();
}

#[test]
fn user_data_preservation_and_startup_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let data_root = tmp.path();

    // Populate simulated user data: history, managed model + selection, video checkpoints, prefs.
    let queue_file = data_root.join("batch/queue.json");
    fs::create_dir_all(queue_file.parent().unwrap()).unwrap();
    fs::write(&queue_file, b"saved queue snapshot").unwrap();
    let history_dir = data_root.join("history");
    let models_dir = data_root.join("inference/models");
    let video_dir = data_root.join("video-jobs/job-1");
    fs::create_dir_all(&history_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    fs::create_dir_all(&video_dir).unwrap();

    let history_file = history_dir.join("v1.json");
    let model_selection = models_dir.join("selection");
    let model_weights = models_dir.join("model.onnx");
    let video_marker = data_root.join("video-jobs/.resoglide-video-workspace-v1");
    let video_manifest = video_dir.join("manifest.json");
    let prefs_file = data_root.join("preferences.json");

    fs::write(
        &history_file,
        br#"{"limit":100,"enabled":true,"records":[]}"#,
    )
    .unwrap();
    fs::write(&model_selection, b"anime").unwrap();
    fs::write(&model_weights, b"simulated-verified-onnx-weights").unwrap();
    fs::write(&video_marker, b"resoglide-video-workspace-v1").unwrap();
    fs::write(
        &video_manifest,
        br#"{"schema_version":1,"state":"Resumable"}"#,
    )
    .unwrap();
    fs::write(&prefs_file, br#"{"theme":"dark","lang":"tr"}"#).unwrap();

    let protected_files = [
        &queue_file,
        &history_file,
        &model_selection,
        &model_weights,
        &video_marker,
        &video_manifest,
        &prefs_file,
    ];
    let before_hashes: Vec<[u8; 32]> = protected_files
        .iter()
        .map(|p| Sha256::digest(fs::read(p).unwrap()).into())
        .collect();

    let store = UpdateStore(data_root.join("updates"));
    let v100 = Version::new(1, 0, 0);
    let v120 = Version::new(1, 2, 0);

    // Leave a stale temporary file in staging and simulate an interrupted install.
    ensure_private_dir(&store.staging_dir()).unwrap();
    let stale = store.staging_dir().join("stale.partial");
    fs::write(&stale, b"interrupted bytes").unwrap();

    store
        .update(|s| {
            s.auto_check = true;
            s.highest_installed_version = Some("1.0.0".into());
            s.pending_install = Some(PendingInstall {
                target_version: "1.2.0".into(),
                previous_version: "1.0.0".into(),
                target_platform: "darwin-aarch64".into(),
                started_at_ms: 1000,
            });
        })
        .unwrap();

    // Launch still at 1.0.0: staging cleaned, interrupted install reported, no restart loop.
    let after_interrupted = store.reconcile_startup(&v100).unwrap();
    assert!(!stale.exists());
    assert!(after_interrupted.auto_check);
    assert!(after_interrupted.pending_install.is_none());
    assert_eq!(
        after_interrupted
            .interrupted_install
            .as_ref()
            .map(|i| i.target_version.as_str()),
        Some("1.2.0")
    );

    // Retry succeeds and next launch starts at 1.2.0: floor advances, markers clear cleanly.
    store
        .update(|s| {
            s.pending_install = Some(PendingInstall {
                target_version: "1.2.0".into(),
                previous_version: "1.0.0".into(),
                target_platform: "darwin-aarch64".into(),
                started_at_ms: 2000,
            });
        })
        .unwrap();
    let after_upgrade = store.reconcile_startup(&v120).unwrap();
    assert!(after_upgrade.auto_check);
    assert!(after_upgrade.pending_install.is_none());
    assert!(after_upgrade.interrupted_install.is_none());
    assert_eq!(
        after_upgrade.highest_installed_version.as_deref(),
        Some("1.2.0")
    );

    // Every user data file outside `updates/` must remain byte-for-byte intact.
    for (path, expected_hash) in protected_files.iter().zip(before_hashes.iter()) {
        let actual: [u8; 32] = Sha256::digest(fs::read(path).unwrap()).into();
        assert_eq!(
            &actual,
            expected_hash,
            "user data changed: {}",
            path.display()
        );
    }
}

#[test]
fn updater_operations_are_exclusive_but_cancellation_remains_available() {
    let manager = UpdaterManager::default();
    let guard = manager.begin_operation().unwrap();
    assert_eq!(
        manager.begin_operation().unwrap_err(),
        "update_busy:updater_active"
    );
    manager.cancel_download();
    assert!(manager.cancel_download.load(Ordering::Relaxed));
    drop(guard);
    assert!(manager.begin_operation().is_ok());
}

#[test]
fn failures_preserve_last_success_and_corrupt_state_is_not_reset() {
    let tmp = tempfile::tempdir().unwrap();
    let store = UpdateStore(tmp.path().join("updates"));
    store.update(|s| s.record_check(None)).unwrap();
    let checked = store.load().unwrap().last_checked_ms.unwrap();
    store
        .update(|s| s.record_check(Some("update_network:".into())))
        .unwrap();
    let state = store.load().unwrap();
    assert_eq!(state.last_checked_ms, Some(checked));
    assert_eq!(state.last_error.as_deref(), Some("update_network:"));
    fs::write(store.state_path(), b"broken").unwrap();
    assert_eq!(
        store.update(|s| s.auto_check = true).unwrap_err(),
        "update_state_corrupt:"
    );
    assert_eq!(fs::read(store.state_path()).unwrap(), b"broken");
}

#[test]
fn private_package_signature_rehearsal() {
    let mut bytes = match std::env::var_os("RESOGLIDE_TEST_UPDATE_FILE") {
        Some(path) => {
            let path = Path::new(&path);
            assert!((1..=DEFAULT_MAX_ARTIFACT_BYTES).contains(&path.metadata().unwrap().len()));
            std::fs::read(path).unwrap()
        }
        None => b"offline updater fixture".to_vec(),
    };
    let app = mock_app();
    let key = EphemeralMinisignKey::generate();
    // Synthetic version for comparison only. No update or signing material leaves this test.
    let signature = key.sign_b64(&bytes, "timestamp:1\tfile:fixture\tversion:1.0.0");
    let current = Version::new(0, 0, 0);
    let ctx = ManifestContext {
        floor: VersionFloor {
            current: &current,
            highest_installed: None,
        },
        target: host_target().unwrap(),
        installer_kind: None,
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        allow_loopback_http: false,
    };
    let manifest = manifest_json(
        "1.0.0",
        ctx.target,
        "https://example.invalid/fixture",
        &signature,
        Some(&hex_encode(&Sha256::digest(&bytes).into())),
        Some(bytes.len() as u64),
    );
    let source = Url::parse("https://example.invalid/latest.json").unwrap();
    let CheckOutcome::Available(release) =
        parse_and_validate_manifest(&manifest, &ctx, source).unwrap()
    else {
        panic!("expected available fixture");
    };
    let restore = |public_key: &str| {
        restore_tauri_update(app.handle(), &release, public_key, &current, None, None)
    };
    assert!(
        restore("")
            .and_then(|u| u.verify(&bytes).map_err(map_plugin_error))
            .is_err()
    );
    let update = restore(&key.pubkey_b64()).unwrap();
    update.verify(&bytes).unwrap();
    bytes[0] ^= 1;
    assert!(update.verify(&bytes).is_err());
}
