"""Read-only post-release checks against the public site and locally built packages."""
import argparse
from html import unescape
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://resoglide.pages.dev"
PACKAGES = ("ResoGlide-Windows-x64-setup.exe", "ResoGlide-macOS-arm64.dmg",
            "ResoGlide-Linux-x64.deb", "ResoGlide-Linux-x64.rpm")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def load(path):
    request = Request(f"{ORIGIN}/{path}", headers={"User-Agent": "ResoGlide-Release-Check/1.0"})
    with urlopen(request, timeout=15) as response:
        data = response.read(4_194_305)
        if len(data) > 4_194_304:
            raise ValueError("response larger than 4 MiB")
        return data.decode("utf8")


def compare_rows(filename, raw, tag, packages):
    payload = json.loads(raw)
    errors = []
    if isinstance(payload, dict):
        if payload.get("cached"):
            errors.append(f"{filename}:1: live API is serving a previous snapshot")
        payload = payload["rows"]
    if not isinstance(payload, list) or not payload or payload[0].get("tag") != tag:
        return errors + [f"{filename}:1: stale or missing release, expected {tag}"]
    remaining = dict(packages)
    for asset in payload[0]["assets"]:
        name = asset["name"]
        wanted = remaining.pop(name, None)
        if wanted is None or wanted != asset["size"]:
            line = raw[:raw.find(json.dumps(name))].count("\n") + 1
            errors.append(f"{filename}:{line}: unexpected package or size for {name}, expected {wanted}")
    for name in remaining:
        errors.append(f"{filename}:1: missing package {name}")
    return errors


def compare_pages(pages, spec):
    errors = []
    for lang in ("tr", "en"):
        faq = f"{lang}/faq/index.html"
        home = f"{lang}/index.html"
        lines = {}
        for path in (home, faq, f"{lang}/download/index.html"):
            lines[path] = []
            for n, line in enumerate(pages[path].splitlines(), 1):
                text = unescape(re.sub(r"<[^>]+>", "", line)).strip()
                if not text or re.search(r"Before updating|Güncellemeden önce", text, re.I):
                    continue
                lines[path].append((n, text))
                if re.search(r"\bRealBasicVSR\b", text, re.I):
                    errors.append(f"{path}:{n}: retired video model")
        tr = lang == "tr"
        def number(value):
            return format(value, ",").replace(",", "." if tr else ",")
        checks = [
            (faq, "Video 8 bit" if tr else "8-bit SDR", [
                str(spec["seconds"] // 3600) + (" saat" if tr else " hours"),
                number(spec["inputFrames"]), number(spec["outputFrames"])]),
            (faq, "varsayılan mod" if tr else "Fast",
             [spec["models"]["animevideov3"], spec["models"]["general-x4v3"]]),
            (home, "RIFE", [spec["models"]["rife"], f'{spec["fps"]} FPS']),
            (home, "Hızlı" if tr else "Fast", ["Hızlı", "Kaliteli"] if tr else ["Fast", "Quality"]),
        ]
        for path, anchor, expected in checks:
            matches = [(n, text) for n, text in lines[path] if anchor in text]
            for token in expected:
                if not any(re.search(r"(?<![\w.,])" + re.escape(token) + r"(?![0-9-])", text)
                           for _, text in matches):
                    line = matches[0][0] if matches else 1
                    errors.append(f"{path}:{line}: expected {token}")
    return errors


def check(tag, packages, spec, fetch=load):
    errors, pages = [], {}
    for name in ("api/releases", "releases.json"):
        try:
            errors.extend(compare_rows(name, fetch(name), tag, packages))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append(f"{name}:1: unavailable or invalid list ({exc})")
    for lang in ("tr", "en"):
        for section in ("", "faq/", "download/"):
            path = lang + "/" + section
            try:
                pages[path + "index.html"] = fetch(path)
            except (OSError, ValueError) as exc:
                errors.append(f"{path}index.html:1: unavailable ({exc})")
    if len(pages) == 6:
        errors.extend(compare_pages(pages, spec))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--wait-for-cache", action="store_true")
    args = parser.parse_args()
    manifest = read_json(args.artifacts / "latest.json")
    spec = read_json(ROOT / "assets/video.json")
    version = read_json(ROOT / "package.json")["version"]
    if args.tag != f"v{version}" or manifest["version"] != version or manifest["video"] != spec:
        raise SystemExit("latest.json:1: application version or video configuration mismatch")
    published = read_json(args.artifacts / "published.json")
    sizes = {a["name"]: a["size"] for a in published["assets"] if a["name"] in PACKAGES}
    if set(sizes) != set(PACKAGES) or published["tagName"] != args.tag or any(n <= 0 for n in sizes.values()):
        raise SystemExit("published.json:1: missing release package or invalid version")
    errors = check(args.tag, sizes, spec)
    # The site snapshot is deployed after GitHub publishes the signed packages.
    if args.wait_for_cache:
        for delay in (60, 120, 150, 150, 120):
            if not any(e.startswith(("api/releases:", "releases.json:")) for e in errors):
                break
            print(f"Waiting {delay}s for the release lists to refresh.", flush=True)
            time.sleep(delay)
            errors = check(args.tag, sizes, spec)
    for error in errors:
        print(error)
    if errors:
        raise SystemExit(1)
    print(f"Verified {args.tag}, both languages and all four installers.")


if __name__ == "__main__":
    main()
