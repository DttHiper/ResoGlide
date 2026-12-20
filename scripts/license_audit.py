"""Audit third-party licenses and generate offline notices for packaged builds."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "licenses/policy.json").read_text(encoding="utf-8"))
TARGETS = ("aarch64-apple-darwin", "x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")
FORMATS = ("dmg", "nsis", "deb", "rpm", "appimage")
UPSTREAM = json.loads((ROOT / "licenses/upstream.json").read_text(encoding="utf-8"))
REVIEW_INPUTS = (
    "Cargo.lock",
    "package-lock.json",
    "src-tauri/payload.json",
    "src-tauri/gpu.json",
    "src-tauri/src/gpu/installer.rs",
    "src-tauri/src/gpu/installer/releases.rs",
    "src-tauri/src/gpu/installer/signature.rs",
    "src-tauri/src/gpu/tensorrt.rs",
    "src-tauri/src/gpu/tensorrt/wheel.rs",
    "src/models.rs",
    "licenses/WebView2-LICENSE.txt",
    "licenses/WebView2-NOTICE.txt",
    ".github/workflows/native.yml",
    "licenses/objc2-LICENSE.md",
    "licenses/upstream.json",
    "scripts/check-linux.sh",
    "scripts/check-windows.ps1",
    "licenses/MIT.txt",
    "licenses/MPL-2.0.txt",
)
NOTICE_FILES = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|UNLICENSE|COPYRIGHT)", re.I)
# Only explicitly pinned Windows companions may pass the GPU filter.
FORBIDDEN_ALWAYS = re.compile(
    r"(\.(onnx|ort|pth|pt|ckpt|safetensors|gguf|mlmodel|tflite)(\.|$)"
    r"|^(lib)?(fdk-aac|directml|cuda|cudart|cudnn|cublas|nvinfer|migraphx|amdhip64"
    r"|openvino|onnxruntime_providers_[a-z]+)([-.0-9_]|$))", re.I)
# FFmpeg tools, libraries and video encoders never belong in standard packages.
FORBIDDEN_MEDIA = re.compile(
    r"(^(ffmpeg|ffprobe|ffplay)([-._0-9]|$)"
    r"|^(lib)?(avcodec|avformat|avutil|avfilter|avdevice|swscale|swresample|postproc"
    r"|x264|x265|openh264|svtav1enc|dav1d|vpx|aom)([-._0-9]|$))", re.I)


def alternatives(expression):
    """Return the license sets that each satisfy an SPDX expression."""
    tokens = re.findall(r"\(|\)|[^\s()]+", expression.replace("/", " OR "))
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        token = peek()
        if token is None:
            raise ValueError(f"Invalid license expression: {expression!r}")
        position += 1
        return token

    def term():
        if peek() == "(":
            take()
            value = either()
            if take() != ")":
                raise ValueError(f"Invalid license expression: {expression!r}")
            return value
        name = take()
        if name in (")", "AND", "OR", "WITH"):
            raise ValueError(f"Invalid license expression: {expression!r}")
        if peek() == "WITH":
            take()
            name += " WITH " + take()
        return [frozenset([name])]

    def both():
        value = term()
        while peek() == "AND":
            take()
            right = term()
            value = [a | b for a in value for b in right]
        return value

    def either():
        value = both()
        while peek() == "OR":
            take()
            value = value + both()
        return value

    result = either()
    if position != len(tokens):
        raise ValueError(f"Invalid license expression: {expression!r}")
    return result


def choose(expression):
    """Pick the preferred allowlisted license set or fail closed."""
    allowed = POLICY["allowedLicenses"]
    options = [s for s in alternatives(expression or "") if s <= set(allowed)]
    if not options:
        raise ValueError(f"License not approved for distribution: {expression!r}")
    return min(options, key=lambda s: sorted(allowed.index(name) for name in s))


def rust_packages(target):
    args = ["cargo", "metadata", "--locked", "--format-version", "1"]
    if target:
        args.extend(["--filter-platform", target])
    meta = json.loads(subprocess.check_output(args, cwd=ROOT))
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    members = set(meta["workspace_members"])
    for member in members:
        p = packages[member]
        if p.get("license") is not None or not str(p.get("license_file") or "").endswith("LICENSE"):
            raise ValueError(f"Workspace member must reference LICENSE file: {p['name']}")
    direct = {d["pkg"] for member in members for d in nodes[member]["deps"]}
    # The full inventory also covers dev dependencies and other platforms.
    pending = [next(i for i in members if packages[i]["name"] == "resoglide")] if target else []
    seen = set() if target else set(packages)
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        pending += [d["pkg"] for d in nodes[node]["deps"]
                    if any(k["kind"] in (None, "build") for k in d["dep_kinds"])]
    # Cargo.lock checksums are the source archive identities (including build-only crates).
    chunks = (ROOT / "Cargo.lock").read_text(encoding="utf-8").split("[[package]]")
    checksums = {}
    for chunk in chunks:
        fields = dict(re.findall(r'^(name|version|checksum) = "([^"]+)"', chunk, re.M))
        if "checksum" in fields:
            checksums[fields["name"], fields["version"]] = fields["checksum"]
    entries = []
    for node in seen - members:
        p = packages[node]
        directory = Path(p["manifest_path"]).parent
        extra = [directory / p["license_file"]] if p.get("license_file") else []
        entries.append(dict(
            name=p["name"], version=p["version"], license=p["license"], dir=directory,
            integrity="sha256:" + checksums[p["name"], p["version"]], authors=p["authors"], extra=extra, ecosystem="cargo", direct=node in direct,
            url=f"https://crates.io/crates/{p['name']}/{p['version']}" if p["source"] else p["repository"]))
    return entries


def npm_packages(include_dev=False):
    manifest = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    if manifest.get("license") != "SEE LICENSE IN LICENSE":
        raise ValueError("Root package.json must declare SEE LICENSE IN LICENSE")
    lock = json.loads((ROOT / "package-lock.json").read_text(encoding="utf-8"))
    direct = set(manifest["dependencies"]) | set(manifest["devDependencies"])
    entries = []
    for key, p in lock["packages"].items():
        # Vite injects its modulepreload polyfill into the production entry.
        if not key.startswith("node_modules/"):
            continue
        if p.get("dev") and not include_dev and key != "node_modules/vite":
            continue
        name = key.split("node_modules/")[-1]
        entries.append(dict(
            name=name, version=p["version"], license=p.get("license"), dir=ROOT / key,
            ecosystem="npm", integrity=p["integrity"], direct=name in direct and key == "node_modules/" + name,
            authors=[], extra=[], url=f"https://www.npmjs.com/package/{name}/v/{p['version']}"))
    return entries


def entries(target):
    found = rust_packages(target) + npm_packages()
    if target == "x86_64-pc-windows-msvc":
        loader = component("windows-native")["loader"]
        crate, = [e for e in found if e["name"] == loader["crate"]]
        if (crate["version"] != loader["version"]
                or file_record(crate["dir"] / loader["file"])["sha256"] != loader["sha256"]):
            raise ValueError("Review changed WebView2 SDK loader")
    for entry in found:
        entry["chosen"] = choose(entry["license"])
    return sorted(found, key=lambda e: (e["name"], e["version"]))


def texts(entry):
    if not entry["dir"].is_dir():
        raise ValueError(f"Package sources unavailable: {entry['name']} {entry['version']}")
    if entry["ecosystem"] == "npm":
        installed = json.loads((entry["dir"] / "package.json").read_text(encoding="utf-8"))
        if any(installed.get(k) != entry[k] for k in ("name", "version", "license")):
            raise ValueError(f"Installed package differs from lockfile: {entry['name']}")
    files = sorted(p for p in entry["dir"].iterdir() if p.is_file() and NOTICE_FILES.match(p.name))
    files += [p for p in entry["extra"] if p.is_file() and p not in files]
    if files:
        return [(p.name, p.read_text(encoding="utf-8", errors="replace")) for p in files]
    # Crates sometimes omit the workspace license. Verify the exact source revision.
    package = f"{entry['name']}-{entry['version']}"
    supplied = []
    for record in UPSTREAM:
        if package in record["packages"]:
            commit = json.loads((entry["dir"] / ".cargo_vcs_info.json").read_text())["git"]["sha1"]
            if f"/{commit}/" not in record["url"]:
                raise ValueError(f"Upstream license revision mismatch: {package}")
            if "text" in record:
                return [(record["url"], record["text"])]
            supplied.append((record["url"], (ROOT / "licenses" / record["supplement"]).read_text(encoding="utf-8")))
    if not supplied and entry["name"] != "selectors":
        raise ValueError(f"Missing supplier attribution: {package}")
    # objc2 specifies MIT by reference. selectors carries the MPL header in source.

    authors = ", ".join(a.split(" <")[0] for a in entry["authors"]) or f"The {entry['name']} authors"
    for name in sorted(entry["chosen"]):
        template = ROOT / "licenses" / f"{name}.txt"
        if not template.is_file():
            raise ValueError(f"No license text for {entry['name']} {entry['version']}: {name}")
        text = template.read_text(encoding="utf-8").replace("{copyright}", "Copyright (c) " + authors)
        supplied.append((f"{name} (package ships no license file)", text))
    return supplied


def render(target):
    found = entries(target)
    groups = {}
    for entry in found:
        for name, text in texts(entry):
            text = text.replace("\r\n", "\n").strip() + "\n"
            key = hashlib.sha256(text.encode()).hexdigest()
            groups.setdefault(key, [name, text, []])[2].append(f"{entry['name']} {entry['version']}")
    lines = [
        f"Third-party software notices for ResoGlide ({target})", "",
        "ResoGlide is source-available (All Rights Reserved); see LICENSE. This file covers the Rust crates and",
        "frontend packages in the target dependency graph, generated from Cargo.lock and",
        "package-lock.json. Vite supplies the injected modulepreload polyfill.",
        "ONNX Runtime notices are in inference/LICENSE and",
        "inference/ThirdPartyNotices.txt. Standard packages include no model weights",
        "and no FFmpeg. MPL-2.0 components are unmodified; their source code is",
        "included in licenses/MPL-SOURCES.zip as original .crate (tar.gz) files.", "",
        "Optional Real-ESRGAN models (separately obtained):",
        "Real-ESRGAN © 2021 Xintao Wang (BSD-3-Clause); FP32 ONNX exports by SkillSafe.",
        "Optional RealBasicVSR REDS 150k checkpoint (separately obtained from OpenMMLab).",
        "RealBasicVSR by Chan, Zhou, Xu and Loy (CVPR 2022). Reference code under Apache-2.0.",
        "Optional RIFE v4.25 Lite model (separately obtained):",
        "Practical-RIFE © Megvii / hzwer (MIT); ONNX export by latentdivergence/fixflix-rife-lite.",
        "",
    ]
    if "windows" in target:
        lines.extend(["Microsoft WebView2 SDK 1.0.3800.47 x64 static loader",
                      *((ROOT / f"licenses/WebView2-{name}.txt").read_text(encoding="utf-8")
                        for name in ("LICENSE", "NOTICE"))])
    lines.extend(["Package index (declared expression | selected terms | source):", ""])
    lines += [f"{e['name']} {e['version']} | {e['license']} | {' AND '.join(sorted(e['chosen']))} | {e['url']}"
              for e in found]
    for name, text, users in sorted(groups.values(), key=lambda g: (g[2][0], g[0])):
        lines += ["", "=" * 78, f"{name}", "Applies to: " + ", ".join(users), "=" * 78, "", text]
    return "\n".join(lines).rstrip() + "\n", found


def mpl_sources(found, output):
    """Deliver the exact locked sources offline. Never fetch on a packaging host."""
    with zipfile.ZipFile(output, "x") as bundle:
        for entry in found:
            if "MPL-2.0" not in entry["chosen"]:
                continue
            directory = entry["dir"]
            name = f"{entry['name']}-{entry['version']}.crate"
            archive = directory.parents[2] / "cache" / directory.parent.name / name
            if entry["ecosystem"] != "cargo" or archive.is_symlink():
                raise ValueError(f"Unsupported source: {name}")
            data = archive.read_bytes()
            if "sha256:" + hashlib.sha256(data).hexdigest() != entry["integrity"]:
                raise ValueError(f"Changed MPL source: {name}")
            bundle.writestr(zipfile.ZipInfo(name), data)
        if not bundle.namelist():
            raise ValueError("Expected MPL sources")


def write_notices(target, path):
    text, found = render(target)
    Path(path).write_bytes(text.encode("utf-8"))
    return found


def file_record(path, *, allow_empty=False):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid release file: {path}")
    size = path.stat().st_size
    if size >= 2**31 or (not size and not allow_empty):
        raise ValueError(f"Invalid release file size: {path}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return {"bytes": size, "sha256": sha.hexdigest()}


def scan(root, media=False, target=None):
    """List packaged files and reject components that standard packages must not contain."""
    root = Path(root)
    allowed = {}
    if target == "x86_64-pc-windows-msvc":
        pins = json.loads((ROOT / "src-tauri/payload.json").read_text())[target]
        allowed = {"inference/lib/" + item["name"]: {k: item[k] for k in ("bytes", "sha256")}
                   for item in pins["companions"]}
    listing, rejected = [], []
    for path in sorted(root.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        relative = path.relative_to(root)
        listing.append(f"{relative.as_posix()}\t{path.lstat().st_size}")
        if relative.as_posix() in allowed and not path.is_symlink() and path.is_file():
            if file_record(path) == allowed[relative.as_posix()]:
                continue
        if (FORBIDDEN_ALWAYS.search(path.name)
                or any(part.startswith(".") for part in relative.parts)
                or path.suffix.lower() in {".key", ".pem", ".p12"}
                or path.name.lower() in {"local-setup.sh", ".ds_store"}):
            rejected.append(relative.as_posix())
        elif FORBIDDEN_MEDIA.search(path.name) and not (media and "media" in relative.parts[:-1]):
            rejected.append(relative.as_posix())
    if rejected:
        raise ValueError("Unapproved components in package: " + ", ".join(rejected))
    return listing


def component(name):
    matches = [c for c in POLICY["components"] if c["id"] == name]
    if len(matches) != 1:
        raise ValueError(f"Missing or duplicate license evidence: {name}")
    return matches[0]


def validate_policy():
    # CRLF checkouts must match the same reviewed text on all three hosts.
    if POLICY["schema"] != 3 or set(POLICY["reviewedInputs"]) != set(REVIEW_INPUTS):
        raise ValueError("Incomplete commercial review inputs")
    for name, expected in POLICY["reviewedInputs"].items():
        path = ROOT / name
        if path.is_symlink() or hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() != expected:
            raise ValueError(f"Dependency review required for {name}")
    models_src = (ROOT / "src/models.rs").read_text().lower()
    if (component("webview2-sdk-loader")["license"] != "BSD-3-Clause"
            or "realesrgan" not in models_src or "realbasicvsr" not in models_src or "rife" not in models_src):
        raise ValueError("Review model and loader rights")
    # Explicit release engineering work is required to resolve each review.
    scopes = {
        "resoglide": FORMATS, "rust-crates": FORMATS, "frontend-npm": FORMATS,
        "onnxruntime-1.23": FORMATS, "ffmpeg-private-media": FORMATS,
        "realesrgan-weights": FORMATS, "rife-weights": FORMATS, "realbasicvsr-external": FORMATS,
        "webview2-sdk-loader": ["nsis"], "gpu-vendor-runtimes": FORMATS,
        "commercial-product": [], "codec-patents": FORMATS,
        "nsis-installer": ["nsis"], "windows-native": ["nsis"],
        "webview2-standalone-installer": [], "appimage-bundled-libraries": ["appimage"],
    }
    blocked_ids = {"webview2-standalone-installer", "appimage-bundled-libraries", "commercial-product"}
    if len(POLICY["components"]) != len(scopes):
        raise ValueError("Unexpected dependency policy inventory")
    for name, required in scopes.items():
        row = component(name)
        expected_public = name not in blocked_ids
        if (row["public"] is not expected_public or sorted(row["packages"]) != sorted(required)
                or not row["license"].strip() or not row["conditions" if row["public"] else "blocker"].strip()):
            raise ValueError(f"Unresolved redistribution review: {name}")


def technical_blockers(formats=FORMATS):
    if not formats or not set(formats) <= set(FORMATS):
        raise ValueError("Unknown package format")
    validate_policy()
    return [f"{row['id']}: {row['blocker']}" for row in POLICY["components"]
            if not row["public"] and set(row["packages"]) & set(formats)]


def public_blockers(formats=FORMATS, *, commercial=False):
    blockers = [] if POLICY["publicDistribution"] is True else ["Public distribution is not approved."]
    if commercial and POLICY["commercialDistribution"] is not True:
        blockers.append("Commercial distribution is not approved.")
    return blockers + technical_blockers(formats)


OBLIGATIONS = {
    "MIT": "retain copyright and permission notice",
    "ISC": "retain copyright and permission notice",
    "BSD-3-Clause": "retain copyright, conditions and disclaimer, no endorsement",
    "Unicode-3.0": "retain copyright and permission notice, observe name restrictions",
    "Zlib": "retain source notice, mark changes and preserve origin",
    "Apache-2.0": "license, attribution, applicable NOTICE, mark changes, patent conditions",
    "Apache-2.0 WITH LLVM-exception": "Apache-2.0 conditions with LLVM exception text",
    "MPL-2.0": "preserve notices, ship exact covered source and changes under MPL",
}


def inventory():
    """Include development and target-inactive entries without shipping their notices."""
    validate_policy()
    targets = {}
    for target in TARGETS:
        for entry in entries(target):
            targets.setdefault(entry["dir"], []).append(target)
    rows = []
    for entry in rust_packages(None) + npm_packages(include_dev=True):
        row = {k: entry[k] for k in ("ecosystem", "name", "version", "direct", "license", "url", "integrity")}
        row["selected"] = sorted(choose(row["license"]))
        row["noticeTargets"] = targets.pop(entry["dir"], [])
        row["terms"] = ["https://spdx.org/licenses/" + term + ".html"
                        for license_set in row["selected"] for term in license_set.split(" WITH ")]
        row["commercialUse"] = "permitted under selected terms"
        row["redistribution"] = "conditional on notice and component review"
        row["delivery"] = "target build graph" if row["noticeTargets"] else "outside target graphs"
        row["evidence"] = ([name for name, _ in texts(dict(entry, chosen=row["selected"]))]
                           if row["noticeTargets"] else ["locked metadata"])
        row["obligations"] = [OBLIGATIONS[term] for term in row["selected"]]
        row["approval"] = "check embedded components and attribution" if row["noticeTargets"] else "recheck if shipped"
        rows.append(row)
    if targets:
        raise ValueError("Target dependency missing from full inventory")
    return sorted(rows, key=lambda r: (r["ecosystem"], r["name"], r["version"]))


def check(targets=TARGETS):
    validate_policy()
    with tempfile.TemporaryDirectory() as tmp:
        for target in targets:
            found = write_notices(target, Path(tmp) / target)
            size = (Path(tmp) / target).stat().st_size
            print(f"{target}: {len(found)} packages checked, notices {size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check").add_argument("--target", choices=TARGETS, action="append")
    notices = commands.add_parser("notices")
    notices.add_argument("target", choices=TARGETS)
    notices.add_argument("output", type=Path)
    commands.add_parser("inventory")
    commands.add_parser("readiness")
    for mode in ("public", "commercial"):
        commands.add_parser(mode).add_argument("--format", choices=FORMATS, action="append")
    args = parser.parse_args()
    if args.command == "check":
        check(args.target or TARGETS)
    elif args.command == "readiness":
        check()
        for fmt in FORMATS:
            print(fmt, *technical_blockers([fmt]), sep="\n  ")
        sys.exit(bool(technical_blockers()))
    elif args.command == "inventory":
        print(json.dumps(inventory(), indent=2))
    elif args.command == "notices":
        validate_policy()
        write_notices(args.target, args.output)
    else:
        blocked = public_blockers(args.format or FORMATS, commercial=(args.command == "commercial"))
        print("\n".join(blocked) or "No recorded blockers.")
        sys.exit(1 if blocked else 0)
