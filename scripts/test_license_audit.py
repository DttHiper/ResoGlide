"""Automated unit and integration checks for dependency license and redistribution safeguards."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import license_audit as audit


def host_target():
    out = subprocess.check_output(["rustc", "-vV"], text=True)
    for line in out.splitlines():
        if line.startswith("host: "):
            return line.split("host: ", 1)[1].strip()
    raise RuntimeError("Could not determine Rust host target")


class LicenseAuditTests(unittest.TestCase):
    def test_spdx_expression_parser_and_allowlist(self):
        self.assertEqual(audit.choose("MIT"), frozenset(["MIT"]))
        self.assertEqual(audit.choose("MIT OR Apache-2.0"), frozenset(["MIT"]))
        self.assertEqual(audit.choose("Apache-2.0 / MIT"), frozenset(["MIT"]))
        self.assertEqual(
            audit.choose("(MIT OR Apache-2.0) AND Unicode-3.0"),
            frozenset(["MIT", "Unicode-3.0"]),
        )
        self.assertEqual(
            audit.choose("Apache-2.0 WITH LLVM-exception"),
            frozenset(["Apache-2.0 WITH LLVM-exception"]),
        )
        self.assertEqual(audit.choose("MPL-2.0"), frozenset(["MPL-2.0"]))
        for rejected in (
            "",
            None,
            "GPL-2.0-only",
            "GPL-3.0-or-later",
            "LGPL-2.1-only",
            "AGPL-3.0-only",
            "MIT AND GPL-3.0-only",
            "Proprietary",
            "(MIT OR",
            "MIT OR )",
            "AND MIT",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {rejected!r}"):
                audit.choose(rejected)

    def test_public_release_policy_and_commercial_gate(self):
        self.assertTrue(audit.POLICY["publicDistribution"])
        self.assertFalse(audit.POLICY["commercialDistribution"])
        for fmt in ("dmg", "nsis", "deb", "rpm"):
            self.assertEqual(audit.public_blockers((fmt,)), [])
            self.assertEqual(audit.technical_blockers((fmt,)), [])
            commercial = "\n".join(audit.public_blockers((fmt,), commercial=True))
            self.assertIn("Commercial distribution is not approved.", commercial)
        appimage_blocked = "\n".join(audit.public_blockers(("appimage",)))
        self.assertIn("appimage-bundled-libraries", appimage_blocked)
        self.assertNotIn("webview2-standalone-installer", "\n".join(audit.public_blockers()))

    def test_changed_review_inputs(self):
        pins = audit.POLICY["reviewedInputs"]
        for name in audit.REVIEW_INPUTS:
            with patch.dict(pins, {name: "0" * 64}), self.assertRaisesRegex(ValueError, name):
                audit.validate_policy()
        with patch.dict(pins, {}, clear=True), self.assertRaises(ValueError):
            audit.validate_policy()

    def test_full_inventory(self):
        if not ALL_TARGETS:
            self.skipTest("Full metadata requires --all-targets")
        rows = {r["name"]: r for r in audit.inventory()}
        for name in ("typescript", "ed25519-compact"):
            self.assertTrue(rows[name]["direct"])
            self.assertEqual(rows[name]["noticeTargets"], [])
        self.assertFalse(rows["scheduler"]["direct"])
        self.assertEqual(rows["react"]["noticeTargets"], list(audit.TARGETS))
        self.assertEqual(rows["selectors"]["selected"], ["MPL-2.0"])
        self.assertTrue(rows["selectors"]["integrity"].startswith("sha256:"))
        self.assertTrue(rows["react"]["integrity"].startswith("sha512-"))
        self.assertTrue(all(row["obligations"] and row["terms"] and row["evidence"] for row in rows.values()))

    def test_changed_loader(self):
        loader = audit.component("windows-native")["loader"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = root / loader["file"]
            lib.parent.mkdir()
            lib.write_bytes(b"changed")
            crate = dict(name=loader["crate"], version=loader["version"], dir=root)
            with patch.object(audit, "rust_packages", return_value=[crate]), self.assertRaisesRegex(
                    ValueError, "SDK loader"):
                audit.entries("x86_64-pc-windows-msvc")

    def test_wrong_installed_npm_version(self):
        entry = next(p for p in audit.npm_packages() if p["name"] == "vite")
        with patch.dict(entry, version="changed"), self.assertRaisesRegex(ValueError, "lockfile"):
            audit.texts(entry)

    def test_missing_or_bypassed_review(self):
        row = audit.component("appimage-bundled-libraries")
        with patch.dict(audit.POLICY, publicDistribution=True, commercialDistribution=True):
            self.assertTrue(audit.public_blockers(["appimage"]))
            for change in (dict(public=True), dict(packages=[]), dict(id="removed")):
                with patch.dict(row, change), self.assertRaises(ValueError):
                    audit.public_blockers()

    def test_scan_rejects_unapproved_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inference/lib").mkdir(parents=True)
            (root / "inference/lib/libonnxruntime.1.23.2.dylib").write_bytes(b"ok")
            (root / "licenses").mkdir()
            (root / "licenses/THIRD-PARTY-NOTICES.txt").write_bytes(b"ok")
            listing = audit.scan(root, media=False)
            self.assertEqual(len(listing), 2)

            forbidden_samples = [
                "inference/models/model.onnx", ".git/config", ".env", "signing.key", "local-setup.sh",
                "weights/RealESRGAN_x4plus.pth",
                "weights/model.safetensors",
                "weights/model.ORT",
                "weights/model.onnx.data",
                "libopenvino_intel_gpu_plugin.so",
                "libonnxruntime_providers_migraphx.so",
                "cublas64_12.dll",
                "libSvtAv1Enc.4.dylib",
                "ffmpeg",
                "ffprobe.exe",
                "media/libavcodec.63.dylib",
                "media/libx264.165.dylib",
                "media/libx265.215.dylib",
                "media/libfdk-aac.2.dylib",
                "media/libopenh264.7.so",
                "inference/lib/DirectML.dll",
                "inference/lib/cudart64_12.dll",
                "inference/lib/cudnn64_9.dll",
                "inference/lib/nvinfer_10.dll",
                "inference/lib/libmigraphx.so",
                "inference/lib/libamdhip64.so",
                "inference/lib/onnxruntime_providers_openvino_plugin.dll",
            ]
            for rel in forbidden_samples:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"blocked")
                with self.assertRaisesRegex(ValueError, "Unapproved components", msg=rel):
                    audit.scan(root, media=False)
                path.unlink()

            # Private media mode permits media/ FFmpeg binaries only under media/.
            ffmpeg = root / "media/ffmpeg"
            ffmpeg.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg.write_bytes(b"private")
            audit.scan(root, media=True)
            with self.assertRaisesRegex(ValueError, "Unapproved components"):
                audit.scan(root, media=False)
            # Even in private-media mode, models and nonfree/GPU libraries stay rejected everywhere.
            for always_bad in ("media/model.onnx", "media/libfdk-aac.2.dylib", "inference/model.onnx"):
                bad_path = root / always_bad
                bad_path.parent.mkdir(parents=True, exist_ok=True)
                bad_path.write_bytes(b"blocked")
                with self.assertRaisesRegex(ValueError, "Unapproved components", msg=always_bad):
                    audit.scan(root, media=True)
                bad_path.unlink()

    def test_notices_generation_and_determinism(self):
        targets = audit.TARGETS if ALL_TARGETS else (host_target(),)
        for target in targets:
            with self.subTest(target=target):
                first, entries_first = audit.render(target)
                second, entries_second = audit.render(target)
                self.assertEqual(first, second)
                self.assertEqual(len(entries_first), len(entries_second))
                self.assertGreater(len(entries_first), 250)
                names = {e["name"] for e in entries_first}
                # Production npm and Rust dependencies must appear; dev-only tools must not.
                for required in ("react", "react-dom", "scheduler", "lucide-react", "@tauri-apps/api", "tauri", "ort", "vite"):
                    self.assertIn(required, names)
                for dev_only in ("@biomejs/biome", "typescript", "ed25519-compact"):
                    self.assertNotIn(dev_only, names)
                # Key license notices and MPL source pointers must appear in generated output.
                self.assertIn("Real-ESRGAN © 2021 Xintao Wang", first)
                self.assertIn("Optional AnimeVideo-v3 and General-x4v3", first)
                self.assertIn("Practical-RIFE © Megvii / hzwer", first)
                self.assertEqual("Microsoft WebView2 SDK 1.0.3800.47" in first, "windows" in target)
                for snippet in (
                    "Mozilla Public License Version 2.0",
                    "BSD-3-Clause",
                    "UNICODE LICENSE V3",
                    "ISC",
                    "MPL-2.0 components are unmodified",
                    "https://crates.io/crates/selectors/",
                    "MPL-2.0 | MPL-2.0 |",
                    "Cole Bemis",
                    "VoidZero Inc. and Vite contributors",
                ):
                    self.assertIn(snippet, first)


ALL_TARGETS = False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-targets", action="store_true", help="Audit all three official targets")
    args, remaining = parser.parse_known_args()
    ALL_TARGETS = args.all_targets
    unittest.main(argv=[sys.argv[0], *remaining])
