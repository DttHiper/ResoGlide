"""Build and verify native public release installers and Tauri v2 updater metadata."""
import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tarfile
import tempfile

from license_audit import POLICY, file_record, mpl_sources, public_blockers, scan, write_notices
from prepare_payload import PINS, ROOT, digest, prepare, verified

CONFIG = json.loads((ROOT / "src-tauri/tauri.conf.json").read_text(encoding="utf-8"))
TARGET_FORMATS = {
    "aarch64-apple-darwin": ("dmg",),
    "x86_64-pc-windows-msvc": ("nsis",),
    "x86_64-unknown-linux-gnu": ("deb", "rpm"),
}
UPDATER_TARGET = {
    "aarch64-apple-darwin": "darwin-aarch64",
    "x86_64-pc-windows-msvc": "windows-x86_64",
}


def run(*args, cwd=ROOT, **kwargs):
    return subprocess.run(args, cwd=cwd, check=True, **kwargs)


def verify_no_evergreen(root):
    leaked = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".exe" and "webview2" in p.name.lower()
    ]
    if leaked:
        raise ValueError(f"Unexpected bundled WebView2 installer: {[p.name for p in leaked]}")


def validate_release_config(target):
    if POLICY["publicDistribution"] is not True or POLICY["commercialDistribution"] is not False:
        raise ValueError("Public non-commercial distribution policy required")
    if CONFIG["bundle"]["license"] != "LicenseRef-ResoGlide-Source-Available":
        raise ValueError("Unexpected bundle license")
    updater = CONFIG["plugins"]["updater"]
    if (
        not updater["endpoints"]
        or not updater["pubkey"].strip()
        or updater["requireSignedVersion"] is not True
        or updater["allowDowngrades"] is not False
        or updater["dangerousInsecureTransportProtocol"] is not False
    ):
        raise ValueError("Hardened updater configuration required for public release")
    bundle = CONFIG["bundle"]
    if (
        bundle["windows"]["nsis"]["installMode"] != "currentUser"
        or bundle["windows"]["webviewInstallMode"] != {"type": "downloadBootstrapper"}
        or bundle["linux"]["appimage"]["bundleMediaFramework"] is not False
        or bundle.get("resources")
        or bundle.get("externalBin")
    ):
        raise ValueError("Unexpected native installer configuration")
    if PINS[target]["media"] is not None:
        raise ValueError("Public releases require external media tools")
    blockers = public_blockers(TARGET_FORMATS[target])
    if blockers:
        raise ValueError("Unresolved public release blockers: " + "; ".join(blockers))


def stage(target, archive, work, version):
    validate_release_config(target)
    payload = prepare(target, archive, None, work)
    overlay = payload / "tauri.conf.json"
    config = json.loads(overlay.read_text(encoding="utf-8"))
    config["version"] = version
    config["bundle"].update(active=True, targets=list(TARGET_FORMATS[target]), createUpdaterArtifacts=False)
    notices = payload / "THIRD-PARTY-NOTICES.txt"
    sources = payload / "MPL-SOURCES.zip"
    mpl_sources(write_notices(target, notices), sources)
    resources = config["bundle"]["resources"]
    for source in (ROOT / "LICENSE", ROOT / "docs/NOTICES.md", notices, sources):
        resources[str(source)] = "licenses/" + source.name
    scan(payload, media=False, target=target)
    overlay.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return overlay, resources


def verify_resources(root, resources):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Linked resource root")
    for directory in ("inference", "licenses", "media"):
        base = root / directory
        if base.is_symlink() or (base.exists() and not base.is_dir()):
            raise ValueError(f"Invalid package directory: {directory}")
        paths = list(base.rglob("*"))
        actual = {p.relative_to(root).as_posix() for p in paths if not p.is_dir()}
        expected = {name for name in resources.values() if name.startswith(directory + "/")}
        if any(p.is_symlink() for p in paths) or actual != expected:
            raise ValueError(f"Unexpected package contents: {directory}")
    for source, relative in resources.items():
        verified(root / relative, digest(Path(source).read_bytes()))


def tauri_cmd(*args):
    if shutil.which("cargo-tauri"):
        return ["cargo", "tauri", *args]
    npx = "npx.cmd" if os.name == "nt" else "npx"
    return [npx, "--yes", "@tauri-apps/cli@2.13.1", *args]


def check_signed_version(signature, version):
    # Preflight the CLI output. The updater verifies the signature and its trusted comment.
    lines = base64.b64decode(signature, validate=True).decode("utf-8").splitlines()
    if len(lines) != 4 or not lines[2].startswith("trusted comment: "):
        raise ValueError("Missing updater signature comment")
    fields = lines[2].removeprefix("trusted comment: ").split("\t")
    if [f for f in fields if f.startswith("version:")] != [f"version:{version}"]:
        raise ValueError("Updater signature must include the release version")


def sign_file(path, private_key, version):
    if not private_key or not private_key.strip():
        raise ValueError("TAURI_SIGNING_PRIVATE_KEY is required to sign updater artifacts")
    env = dict(os.environ, TAURI_SIGNING_PRIVATE_KEY=private_key.strip())
    env.setdefault("TAURI_SIGNING_PRIVATE_KEY_PASSWORD", "")
    run(*tauri_cmd("signer", "sign", "--app-version", version, str(path)), env=env)
    sig_path = Path(str(path) + ".sig")
    if not sig_path.is_file():
        raise ValueError(f"Expected signature file was not created: {sig_path}")
    signature = sig_path.read_text(encoding="utf-8").strip()
    sig_path.unlink()
    check_signed_version(signature, version)
    return signature


def build_macos(work, resources, version, config, out_dir, private_key):
    feature, = config["build"]["features"]
    run("cargo", "build", "--workspace", "--release", "--locked", "--offline",
        "--features", "resoglide/" + feature)
    name = CONFIG["productName"]
    image = work / "image"
    app = image / f"{name}.app"
    contents = app / "Contents"
    res = contents / "Resources"
    (contents / "MacOS").mkdir(parents=True)
    shutil.copy2(ROOT / "target/release/resoglide", contents / "MacOS/resoglide")
    for source, relative in resources.items():
        (res / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, res / relative)
    shutil.copy2(ROOT / "src-tauri/icons/icon.icns", res / "ResoGlide.icns")
    info = dict(
        CFBundleName=name,
        CFBundleDisplayName=name,
        CFBundleExecutable="resoglide",
        CFBundleIdentifier=CONFIG["identifier"],
        CFBundlePackageType="APPL",
        CFBundleIconFile="ResoGlide.icns",
        CFBundleShortVersionString=version,
        CFBundleVersion=version,
        NSHighResolutionCapable=True,
        LSApplicationCategoryType="public.app-category.photography",
        LSMinimumSystemVersion=CONFIG["bundle"]["macOS"]["minimumSystemVersion"],
    )
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--strict", app)
    verify_resources(res, resources)
    scan(app, media=False)
    (image / "Applications").symlink_to("/Applications")

    dmg = out_dir / "ResoGlide-macOS-arm64.dmg"
    run("hdiutil", "create", "-srcfolder", image, "-volname", name, "-format", "UDZO", dmg)
    run("hdiutil", "verify", dmg)

    updater_archive = out_dir / "ResoGlide.app.tar.gz"
    with tarfile.open(updater_archive, "w:gz") as tar:
        tar.add(app, arcname=app.name)

    signature = sign_file(updater_archive, private_key, version) if private_key else None
    return [dmg, updater_archive], (updater_archive, signature)


def extract_linux_pkg(fmt, installer, work):
    extracted_root = work / fmt
    extracted_root.mkdir()
    if fmt == "deb":
        run("dpkg-deb", "-x", installer, extracted_root)
    else:
        run("bsdtar", "-xf", str(installer), "-C", str(extracted_root))
    product_dir = extracted_root / "usr/lib" / CONFIG["productName"]
    if not product_dir.is_dir():
        product_dir = extracted_root / "usr/lib/resoglide"
    return product_dir


def build_target(archive, out_dir, require_signature=False):
    host = subprocess.check_output(["rustc", "-vV"], text=True).split("host: ")[1].splitlines()[0]
    if host not in TARGET_FORMATS or os.getenv("CARGO_BUILD_TARGET", host) != host:
        raise ValueError(f"Unsupported native Rust host: {host}")
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=ROOT
    ))
    version = next(p["version"] for p in metadata["packages"] if p["name"] == "resoglide")
    private_key = os.environ.pop("TAURI_SIGNING_PRIVATE_KEY", "").strip()
    if require_signature and host in UPDATER_TARGET and not private_key:
        raise ValueError("TAURI_SIGNING_PRIVATE_KEY is required for signed release builds")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = ROOT / "target/release-tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        work = Path(tmp)
        overlay, resources = stage(host, archive, work, version)
        run("npm.cmd" if os.name == "nt" else "npm", "run", "build")
        updater_info = None
        if host == "aarch64-apple-darwin":
            artifacts, updater_info = build_macos(
                work, resources, version, json.loads(overlay.read_text(encoding="utf-8")), out_dir, private_key
            )
        elif host == "x86_64-pc-windows-msvc":
            run(*tauri_cmd("build", "--ci", "--target", host, "--config", str(overlay),
                           "--bundles", "nsis", "--", "--locked"))
            bundle = ROOT / "target" / host / "release/bundle/nsis"
            installer, = bundle.glob("*-setup.exe")
            extracted = work / "nsis"
            run("7z", "x", installer, "-o" + str(extracted), stdout=subprocess.DEVNULL)
            scan(extracted, target=host)
            verify_no_evergreen(extracted)
            verify_resources(extracted, resources)
            dest = out_dir / "ResoGlide-Windows-x64-setup.exe"
            shutil.copy2(installer, dest)
            signature = sign_file(dest, private_key, version) if private_key else None
            artifacts = [dest]
            updater_info = (dest, signature)
        else:
            run(*tauri_cmd("build", "--ci", "--target", host, "--config", str(overlay),
                           "--bundles", "deb,rpm", "--", "--locked"),
                env=dict(os.environ, NO_STRIP="true"))
            artifacts = []
            for fmt, clean_name in (("deb", "ResoGlide-Linux-x64.deb"), ("rpm", "ResoGlide-Linux-x64.rpm")):
                bundle = ROOT / "target" / host / "release/bundle" / fmt
                installer, = bundle.glob(f"*.{fmt}")
                extracted = extract_linux_pkg(fmt, installer, work)
                scan(extracted, media=False)
                verify_resources(extracted, resources)
                dest = out_dir / clean_name
                shutil.copy2(installer, dest)
                artifacts.append(dest)

        meta = {
            "target": host,
            "version": version,
            "files": {a.name: file_record(a) for a in artifacts},
        }
        if updater_info and updater_info[1]:
            u_file, u_sig = updater_info
            rec = file_record(u_file)
            meta["updater"] = {
                "platform": UPDATER_TARGET[host],
                "file": u_file.name,
                "signature": u_sig,
                "sha256": rec["sha256"],
                "size": rec["bytes"],
            }
        meta_path = out_dir / f"release-meta-{host}.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Built {host} release artifacts in {out_dir}: {[a.name for a in artifacts]}")


def read_release_notes(path):
    data = Path(path).read_bytes()
    notes = data.decode("utf-8")
    # Match the desktop updater's UTF-8 byte limit without truncating the release.
    if len(data) > 32 * 1024 or not notes.strip():
        raise ValueError("Release notes must be non-empty and at most 32 KiB")
    return notes


def build_manifest(meta_dir, tag, repo, output, notes_file):
    version = tag.lstrip("v")
    platforms = {}
    for meta_path in sorted(Path(meta_dir).glob("release-meta-*.json")):
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if data["version"] != version:
            raise ValueError(f"Version mismatch in {meta_path.name}: {data['version']} != {version}")
        updater = data.get("updater")
        if not updater:
            continue
        check_signed_version(updater["signature"], version)
        if file_record(Path(meta_dir) / updater["file"]) != {
            "bytes": updater["size"], "sha256": updater["sha256"]
        }:
            raise ValueError(f"Updater file mismatch for {updater['platform']}")
        platforms[updater["platform"]] = {
            "signature": updater["signature"],
            "url": f"https://github.com/{repo}/releases/download/{tag}/{updater['file']}",
            "sha256": updater["sha256"],
            "size": updater["size"],
        }
    for required in ("darwin-aarch64", "windows-x86_64"):
        if required not in platforms:
            raise ValueError(f"Missing signed updater platform in manifest: {required}")
    manifest = {
        "version": version,
        "notes": read_release_notes(notes_file),
        "video": json.loads((ROOT / "assets/video.json").read_text(encoding="utf-8")),
        "pub_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platforms": platforms,
    }
    Path(output).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote updater manifest {output} for {sorted(platforms)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("archive", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--require-signature", action="store_true")
    m = sub.add_parser("manifest")
    m.add_argument("--meta-dir", type=Path, required=True)
    m.add_argument("--tag", required=True)
    m.add_argument("--repo", required=True)
    m.add_argument("--notes-file", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build_target(args.archive, args.out, args.require_signature)
    else:
        build_manifest(args.meta_dir, args.tag, args.repo, args.out, args.notes_file)
