"""Select checks for the current checkout against the event's base commit."""
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib


def inputs(path, text):
    """Ignore app version fields but keep dependency versions and policy changes."""
    if path in ("Cargo.toml", "src-tauri/Cargo.toml"):
        doc = tomllib.loads(text)
        del doc["package"]["version"]
    elif path == "Cargo.lock":
        doc = tomllib.loads(text)
        for package in doc["package"]:
            if package["name"] in ("resoglide", "resoglide-core") and "source" not in package:
                del package["version"]
    elif path == "licenses/policy.json":
        doc = json.loads(text)
        for key in ("Cargo.lock", "package-lock.json", ".github/workflows/native.yml"):
            del doc["reviewedInputs"][key]
    else:
        doc = json.loads(text)
        del doc["version"]
        if path == "package-lock.json":
            del doc["packages"][""]["version"]
    return doc


def checks(base):
    if not re.fullmatch("[0-9a-f]{40}", base) or base == "0" * 40:
        return {"native", "release"}
    diff = subprocess.run(["git", "diff", "--no-renames", "--name-only", "-z", base, "--"],
                          stdout=subprocess.PIPE)
    if diff.returncode:
        return {"native", "release"}
    selected = set()
    for path in os.fsdecode(diff.stdout).split("\0"):
        if not path or ("/" not in path and path.endswith(".md")) or path.startswith("docs/"):
            continue
        if path == "index.html" or (path.startswith("ui/") and path.endswith(".css")):
            selected.add("build")
        elif path.startswith("ui/") or path == "tsconfig.json" or path.startswith("vite.config."):
            selected.add("frontend")
        elif path in ("Cargo.toml", "src-tauri/Cargo.toml", "Cargo.lock", "package.json",
                      "package-lock.json", "licenses/policy.json"):
            selected.add("release")
            try:
                old = subprocess.check_output(["git", "show", f"{base}:{path}"], encoding="utf-8")
                if inputs(path, old) != inputs(path, Path(path).read_text(encoding="utf-8")):
                    selected.add("native")
            except (OSError, KeyError, ValueError, subprocess.CalledProcessError):
                selected.add("native")
        elif path in (".github/workflows/native.yml", ".github/workflows/release.yml",
                      "scripts/ci_scope.py", "scripts/package_release.py", "scripts/test_release.py"):
            selected.add("release")
        else:
            selected.add("native")
    # The desktop matrix already runs the frontend checks.
    if "native" in selected:
        selected.discard("frontend")
    if selected.intersection({"native", "frontend"}):
        selected.discard("build")
    return selected


def push_checks(env):
    # Full-history checkout includes tags from the same atomic push. The tag
    # workflow owns the complete matrix only for this exact release commit.
    if env.get("GITHUB_EVENT_NAME") == "push" and env.get("GITHUB_REF") == "refs/heads/main":
        version = json.loads(Path("package.json").read_text(encoding="utf-8"))["version"]
        if re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version):
            tag = subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/v{version}^{{commit}}"],
                capture_output=True, text=True,
            )
            if tag.returncode == 0 and tag.stdout.strip() == env.get("GITHUB_SHA"):
                return {"delegated"}
    return checks(env.get("BASE", ""))


if __name__ == "__main__":
    for check in sorted(push_checks(os.environ)):
        print(f"{check}=true")
