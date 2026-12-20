"""Offline public release packaging and manifest invariants."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import package_release as package


def sample_signature(fields):
    text = f"untrusted comment: sample\ndata\ntrusted comment: timestamp:1\t{fields}\nsignature\n"
    return base64.b64encode(text.encode()).decode()


class ReleaseTests(unittest.TestCase):
    def test_directml_only_in_windows_payload(self):
        target = "x86_64-pc-windows-msvc"
        pins = package.PINS[target]
        self.assertEqual(pins["version"], "1.23.0")
        self.assertEqual({i["name"] for i in pins["companions"]},
                         {"DirectML.dll", "onnxruntime_providers_shared.dll"})
        for other, spec in package.PINS.items():
            if other != target:
                self.assertNotIn("companions", spec)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inference/lib").mkdir(parents=True)
            for item in pins["companions"]:
                path = root / "inference/lib" / item["name"]
                path.write_bytes(b"untrusted")
                with self.assertRaisesRegex(ValueError, "Unapproved"):
                    package.scan(root, target=target)
                path.unlink()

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

    def test_signer_binds_version(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(package, "run") as invoke:
            path = Path(tmp) / "test.bin"
            sig = sample_signature("version:1.1.0")
            Path(str(path) + ".sig").write_text(sig)
            self.assertEqual(package.sign_file(path, "sample", "1.1.0"), sig)
            self.assertEqual(invoke.call_args.args[-3:], ("--app-version", "1.1.0", str(path)))
        for fields in ("file:test", "version:1.0.0", "version:1.1.0\tversion:1.0.0"):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                package.check_signed_version(sample_signature(fields), "1.1.0")

    def test_manifest_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mac = root / "ResoGlide.app.tar.gz"
            win = root / "ResoGlide-Windows-x64-setup.exe"
            mac.write_bytes(b"mac")
            win.write_bytes(b"win")
            (root / "release-meta-aarch64-apple-darwin.json").write_text(json.dumps({
                "target": "aarch64-apple-darwin",
                "version": "1.1.0",
                "files": {},
                "updater": {
                    "platform": "darwin-aarch64",
                    "file": "ResoGlide.app.tar.gz",
                    "signature": sample_signature("version:1.1.0"),
                    "sha256": package.file_record(mac)["sha256"],
                    "size": mac.stat().st_size,
                },
            }))
            (root / "release-meta-x86_64-pc-windows-msvc.json").write_text(json.dumps({
                "target": "x86_64-pc-windows-msvc",
                "version": "1.1.0",
                "files": {},
                "updater": {
                    "platform": "windows-x86_64",
                    "file": "ResoGlide-Windows-x64-setup.exe",
                    "signature": sample_signature("version:1.1.0"),
                    "sha256": package.file_record(win)["sha256"],
                    "size": win.stat().st_size,
                },
            }))
            out = root / "latest.json"
            notes = root / "release-notes.md"
            body = "## What's new\r\n\r\n- **Önizleme** ve ayarlar\r\n\r\n```text\r\nSHA-256\r\n```\r\n"
            notes.write_bytes(body.encode("utf-8"))
            package.build_manifest(root, "v1.1.0", "DttHiper/ResoGlide", out, notes)
            manifest = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], "1.1.0")
            self.assertEqual(manifest["notes"], body)
            self.assertEqual(
                manifest["platforms"]["darwin-aarch64"]["url"],
                "https://github.com/DttHiper/ResoGlide/releases/download/v1.1.0/ResoGlide.app.tar.gz",
            )
            self.assertEqual(
                manifest["platforms"]["windows-x86_64"]["url"],
                "https://github.com/DttHiper/ResoGlide/releases/download/v1.1.0/ResoGlide-Windows-x64-setup.exe",
            )
            win.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Updater file mismatch"):
                package.build_manifest(root, "v1.1.0", "DttHiper/ResoGlide", out, notes)

    def test_updater_notes_must_fit_the_client_utf8_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "release-notes.md"
            limit = "ş" * (16 * 1024)
            notes.write_bytes(limit.encode("utf-8"))
            self.assertEqual(package.read_release_notes(notes), limit)
            for body in (" \n", limit + "x"):
                notes.write_bytes(body.encode("utf-8"))
                with self.assertRaisesRegex(ValueError, "Release notes"):
                    package.read_release_notes(notes)

    def test_parallel_release_requires_successful_native_matrix(self):
        workflows = package.ROOT / ".github/workflows"
        native = (workflows / "native.yml").read_text(encoding="utf-8")
        release = (workflows / "release.yml").read_text(encoding="utf-8")
        tests, rest = release.split("\n  tests:\n", 1)[1].split("\n  build:\n", 1)
        build, publish = rest.split("\n  publish:\n", 1)
        self.assertNotIn("needs:", tests + build)
        self.assertIn("uses: ./.github/workflows/native.yml", tests)
        self.assertIn("release: true", tests)
        self.assertNotIn("secrets:", tests)
        self.assertIn("if: inputs.release || needs.checks.outputs.native == 'true'", native)
        self.assertIn("value: ${{ jobs.desktop.result }}", native)
        self.assertIn("needs: [tests, build]", publish)
        self.assertIn("if: needs.tests.result == 'success' && "
                      "needs.tests.outputs.desktop_result == 'success' && "
                      "needs.build.result == 'success'\n", publish)
        self.assertNotIn("contents: write", tests + build)
        self.assertIn("contents: write", publish)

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
