#!/usr/bin/env python3
"""
Git Plugin Manager for Qwen4_Workspace/plugins/.
Clones (via git or GitHub ZIP fallback) a repository, inspects its manifest
(requirements.txt, pyproject.toml, package.json, mcp.json), and optionally sets up an isolated venv.
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGINS_DIR = os.path.join(BASE_DIR, "Qwen4_Workspace", "plugins")
REGISTRY_PATH = os.path.join(PLUGINS_DIR, "plugins.json")
os.makedirs(PLUGINS_DIR, exist_ok=True)

URL_RE = re.compile(r"^https://[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(\.git)?/?$")


def load_registry() -> list[dict]:
    if not os.path.exists(REGISTRY_PATH):
        return []
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(items: list[dict]):
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def _download_github_zip(repo_url: str, dest_dir: str) -> str:
    clean = repo_url.rstrip("/")
    if clean.endswith(".git"):
        clean = clean[:-4]
    for branch in ("main", "master"):
        zip_url = f"{clean}/archive/refs/heads/{branch}.zip"
        try:
            with urllib.request.urlopen(zip_url, timeout=60) as resp:
                data = resp.read()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                zf.extractall(PLUGINS_DIR)
                top = zf.namelist()[0].split("/")[0]
                extracted = os.path.join(PLUGINS_DIR, top)
                if os.path.exists(dest_dir):
                    shutil.rmtree(dest_dir)
                os.rename(extracted, dest_dir)
            return f"Downloaded ZIP ({branch})"
        except Exception:
            continue
    raise RuntimeError(f"Could not download main/master ZIP from {repo_url}")


def _try_install_github_release_binary(repo_url: str, dest_dir: str) -> tuple[str | None, str | None]:
    """Check GitHub Releases for a prebuilt Windows x86_64 zip/exe and extract to dest_dir/bin."""
    parts = repo_url.rstrip("/").removesuffix(".git").split("/")
    if len(parts) < 2 or "github.com" not in repo_url.lower():
        return None, None
    owner, repo = parts[-2], parts[-1]
    api_url = f"https://api.github.com/repos/{owner}/{repo}/releases/latest"
    try:
        req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "qwen4-plugin-manager"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None, None

    assets = rel.get("assets", [])
    win_assets = [
        a for a in assets
        if "win" in a.get("name", "").lower() and ("x86_64" in a.get("name", "").lower() or "amd64" in a.get("name", "").lower() or "x64" in a.get("name", "").lower())
        and a.get("name", "").lower().endswith(".zip")
    ]
    if not win_assets:
        return None, None
    # Prefer default/minimal variant (shortest name)
    asset = min(win_assets, key=lambda a: len(a.get("name", "")))
    dl_url = asset.get("browser_download_url")
    if not dl_url:
        return None, None

    bin_dir = os.path.join(dest_dir, "bin")
    os.makedirs(bin_dir, exist_ok=True)
    req = urllib.request.Request(dl_url, headers={"User-Agent": "qwen4-plugin-manager"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(bin_dir)
    return bin_dir, f"Installed release binary {asset['name']} -> {bin_dir}"


def install_git_plugin(repo_url: str, install_deps: bool = True) -> dict:
    repo_url = repo_url.strip()
    if not URL_RE.match(repo_url):
        raise ValueError("Invalid repo URL. Expected https://github.com/<owner>/<repo>")

    name = repo_url.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    dest_dir = os.path.join(PLUGINS_DIR, name)

    logs = []
    git_exe = shutil.which("git")
    if git_exe:
        if os.path.exists(dest_dir):
            shutil.rmtree(dest_dir)
        res = subprocess.run([git_exe, "clone", "--depth", "1", repo_url, dest_dir], capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed: {res.stderr}")
        logs.append("Cloned via git")
    else:
        logs.append(_download_github_zip(repo_url, dest_dir))

    files = set(os.listdir(dest_dir))
    detected = []
    if "requirements.txt" in files:
        detected.append("requirements.txt")
    if "pyproject.toml" in files:
        detected.append("pyproject.toml")
    if "package.json" in files:
        detected.append("package.json")
    if "Cargo.toml" in files:
        detected.append("Cargo.toml")
    if "README.md" in files:
        detected.append("README.md")

    if install_deps and ("requirements.txt" in files or "pyproject.toml" in files):
        venv_dir = os.path.join(dest_dir, ".venv")
        subprocess.run([sys.executable, "-m", "venv", venv_dir], check=True, timeout=60)
        pip_exe = os.path.join(venv_dir, "Scripts", "pip.exe")
        if "requirements.txt" in files:
            r = subprocess.run([pip_exe, "install", "-r", os.path.join(dest_dir, "requirements.txt")], capture_output=True, text=True, timeout=180)
            logs.append(f"pip install requirements.txt exit={r.returncode}")
        elif "pyproject.toml" in files:
            r = subprocess.run([pip_exe, "install", "-e", dest_dir], capture_output=True, text=True, timeout=180)
            logs.append(f"pip install -e . exit={r.returncode}")

    bin_dir = None
    if install_deps and not ("requirements.txt" in files or "pyproject.toml" in files):
        bin_dir, rel_log = _try_install_github_release_binary(repo_url, dest_dir)
        if rel_log:
            logs.append(rel_log)

    entry = {"name": name, "url": repo_url, "path": dest_dir, "bin_dir": bin_dir, "detected": detected, "logs": logs}
    reg = [x for x in load_registry() if x.get("name") != name]
    reg.append(entry)
    save_registry(reg)
    return entry


def remove_plugin(name: str) -> bool:
    reg = load_registry()
    target = next((x for x in reg if x.get("name") == name), None)
    if not target:
        return False
    p = target.get("path")
    if p and os.path.isdir(p):
        shutil.rmtree(p, ignore_errors=True)
    save_registry([x for x in reg if x.get("name") != name])
    return True
