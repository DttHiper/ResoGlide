"""Offline public release packaging and manifest invariants."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import package_release as package


class ReleaseTests(unittest.TestCase):
    def test_release_config_invariants(self):
        for target in package.TARGET_FORMATS:
            package.validate_release_config(target)

        updater = package.CONFIG["plugins"]["updater"]
        for obj, key, value in (
            (package.POLICY, "publicDistribution", False),
            (package.POLICY, "commercialDistribution", True),
            (package.CONFIG["bundle"], "license", "MIT"),
            (updater, "pubkey", ""),
            (updater, "endpoints", []),
            (updater, "requireSignedVersion", False),
            (updater, "allowDowngrades", True),
            (updater, "dangerousInsecureTransportProtocol", True),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: value}):
                with self.assertRaises(ValueError):
                    package.validate_release_config("aarch64-apple-darwin")

    def test_native_installer_settings(self):
        bundle = package.CONFIG["bundle"]
        for obj, key, value in (
            (bundle["windows"], "webviewInstallMode", {"type": "offlineInstaller"}),
            (bundle["windows"]["nsis"], "installMode", "both"),
            (bundle["linux"]["appimage"], "bundleMediaFramework", True),
            (bundle, "externalBin", ["ffmpeg"]),
            (bundle, "resources", ["unknown"]),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: value}):
                with self.assertRaisesRegex(ValueError, "Unexpected native"):
                    package.validate_release_config("aarch64-apple-darwin")

    def test_no_evergreen_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "resoglide.exe").write_bytes(b"ok")
            package.verify_no_evergreen(root)
            (root / "MicrosoftEdgeWebView2RuntimeInstallerX64.exe").write_bytes(b"leaked")
            with self.assertRaisesRegex(ValueError, "Unexpected bundled WebView2"):
                package.verify_no_evergreen(root)

    def test_manifest_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "release-meta-aarch64-apple-darwin.json").write_text(json.dumps({
                "target": "aarch64-apple-darwin",
                "version": "1.0.0",
                "files": {},
                "updater": {
                    "platform": "darwin-aarch64",
                    "file": "ResoGlide.app.tar.gz",
                    "signature": "sig-mac",
                    "sha256": "a" * 64,
                    "size": 1234,
                },
            }))
            (root / "release-meta-x86_64-pc-windows-msvc.json").write_text(json.dumps({
                "target": "x86_64-pc-windows-msvc",
                "version": "1.0.0",
                "files": {},
                "updater": {
                    "platform": "windows-x86_64",
                    "file": "ResoGlide-Windows-x64-setup.exe",
                    "signature": "sig-win",
                    "sha256": "b" * 64,
                    "size": 5678,
                },
            }))
            out = root / "latest.json"
            package.build_manifest(root, "v1.0.0", "DttHiper/ResoGlide", out)
            manifest = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], "1.0.0")
            self.assertEqual(
                manifest["platforms"]["darwin-aarch64"]["url"],
                "https://github.com/DttHiper/ResoGlide/releases/download/v1.0.0/ResoGlide.app.tar.gz",
            )
            self.assertEqual(
                manifest["platforms"]["windows-x86_64"]["url"],
                "https://github.com/DttHiper/ResoGlide/releases/download/v1.0.0/ResoGlide-Windows-x64-setup.exe",
            )

    def test_release_workflow(self):
        flow = (package.ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        self.assertIn("tags:\n      - 'v*'", flow)
        self.assertIn("scripts/package_release.py build target/ort.archive --out release-out --require-signature", flow)
        self.assertIn("ResoGlide-macOS-arm64.dmg", flow)
        self.assertIn("ResoGlide-Windows-x64-setup.exe", flow)
        self.assertIn("ResoGlide-Linux-x64.deb", flow)
        self.assertIn("ResoGlide-Linux-x64.rpm", flow)
        self.assertIn("ResoGlide.app.tar.gz", flow)
        self.assertIn("latest.json", flow)


if __name__ == "__main__":
    unittest.main()
