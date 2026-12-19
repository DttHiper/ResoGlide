"""Prepare a fresh offline Tauri resource overlay from reviewed local inputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "src-tauri/payload.json").read_text())
REVISION = "a83fc4d58cb48eb68890dd689f94f28288cf2278"


def digest(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verified(path, pin):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != pin["bytes"]:
        raise ValueError(f"Missing or invalid size: {path}")
    data = path.read_bytes()
    if digest(data)["sha256"] != pin["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def architecture(data, target):
    if target.startswith("aarch64"):
        return data[:8] == bytes.fromhex("cffaedfe0c000001")
    if "linux" in target:
        return data[:6] == b"\x7fELF\x02\x01" and data[18:20] == b"\x3e\0"
    offset = int.from_bytes(data[60:64], "little")
    return data[:2] == b"MZ" and data[offset:offset+6] == b"PE\0\0\x64\x86"


def members(data, source, names):
    # Never materialize archive paths, symlink aliases or unrequested members.
    prefix = Path(source).stem + "/"
    stream = io.BytesIO(data)
    if source.endswith(".zip"):
        with zipfile.ZipFile(stream) as archive:
            for name in names:
                info = archive.getinfo(prefix + name)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(name)
                yield name, archive.read(info)
    else:
        with tarfile.open(fileobj=stream, mode="r:gz") as archive:
            if "./" + prefix + "VERSION_NUMBER" in archive.getnames():
                prefix = "./" + prefix
            for name in names:
                info = archive.getmember(prefix + name)
                if not info.isfile():
                    raise ValueError(name)
                yield name, archive.extractfile(info).read()


def windows_files(archive, pin):
    native = "runtimes/win-x64/native/"
    with zipfile.ZipFile(io.BytesIO(verified(archive, pin["archive"]))) as ort:
        files = {name: ort.read(name) for name in ("LICENSE", "ThirdPartyNotices.txt")}
        for name in ("onnxruntime.dll", "onnxruntime_providers_shared.dll"):
            files["lib/" + name] = ort.read(native + name)
        spec = ort.read("Microsoft.ML.OnnxRuntime.DirectML.nuspec")
        if pin["revision"].encode() not in spec or pin["version"].encode() not in spec:
            raise ValueError("Unexpected DirectML runtime")
    directml = verified(archive.with_name("directml.nupkg"), pin["directml"]["archive"])
    with zipfile.ZipFile(io.BytesIO(directml)) as dml:
        files["lib/DirectML.dll"] = dml.read("bin/x64-win/DirectML.dll")
        for name in ("LICENSE.txt", "ThirdPartyNotices.txt", "LICENSE-CODE.txt"):
            files["DirectML/" + name] = dml.read(name)
    return files


def prepare(target, archive, media_dir, base=ROOT / "target/payload"):
    pin = PINS[target]
    library = pin["library"]
    lib = "lib/" + library["name"]
    inputs = [lib, "LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER", "GIT_COMMIT_ID"]
    version = pin.get("version", "1.23.2")
    revision = pin.get("revision", REVISION)
    if "directml" in pin:
        files = windows_files(archive, pin)
    else:
        files = dict(members(verified(archive, pin["archive"]), pin["source"], inputs))
        if (files["VERSION_NUMBER"].decode().strip() != version
                or files["GIT_COMMIT_ID"].decode().strip() != revision):
            raise ValueError("Unexpected ORT version or revision")
    for item in [library, *pin.get("companions", [])]:
        binary = files["lib/" + item["name"]]
        if not architecture(binary, target) or digest(binary) != {k: item[k] for k in ("bytes", "sha256")}:
            raise ValueError("Unexpected ORT architecture or library")
    build = "RelWithDebInfo" if "windows" in target else "Release"
    if f"git-commit-id={revision[:10]}, build type={build}".encode() not in files[lib]:
        raise ValueError("Unexpected ORT build configuration")
    media = pin["media"]
    if bool(media_dir) != bool(media):
        raise ValueError("Supply a media directory only for a reviewed pair")
    base.mkdir(parents=True, exist_ok=True)
    dest = base / target
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Use a fresh staging directory: {dest}")
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp)
        bundle = {"resources": {}}
        inventory = {
            "target": target, "revision": revision, "version": version,
            "build": build, "pins": pin, "files": {},
        }
        for name, data in files.items():
            relative = "inference/" + name
            out = stage / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            inventory["files"][relative] = digest(data)
            bundle["resources"][str(dest / relative)] = relative
        if media:
            bundle["externalBin"] = []
            ext = ".exe" if "windows" in target else ""
            for tool in ("ffmpeg", "ffprobe"):
                data = verified(media_dir / (tool + ext), media[tool])
                if not architecture(data, target):
                    raise ValueError(tool)
                out = stage / f"{tool}-{target}{ext}"
                out.write_bytes(data)
                out.chmod(0o755)
                inventory["files"][tool + ext] = digest(data)
                bundle["externalBin"].append(str(dest / tool))
        overlay = {"build": {"features": ["packaged"]}, "bundle": bundle}
        for name, value in [("inventory.json", inventory), ("tauri.conf.json", overlay)]:
            (stage / name).write_text(json.dumps(value, indent=2) + "\n")
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=PINS)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--media-dir", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "target/payload",
                        help="Parent of the fresh target-specific staging directory")
    args = parser.parse_args()
    print(prepare(args.target, args.archive, args.media_dir, args.base.resolve()))
