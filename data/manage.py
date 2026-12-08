"""NecTo data integrity and portable archive management (Python standard library)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {".git", ".venv", ".analysis-venv", "__pycache__", "node_modules", "dist", "outputs", "output", ".pytest_cache", "build", ".runtime", ".NecTo-runtime"}
GROUPS = ("software", "paper-data", "tmol-data", "model", "trajectory-models", "auxiliary-models")


def archive_group(relative_path):
    if relative_path.startswith(("data/paper/result_02/tmol/", "data/paper/result_04/tmol/")):
        return "tmol-data"
    if relative_path.startswith("data/model/auxiliary/"):
        return "auxiliary-models"
    if relative_path.startswith("data/model/trajectory/"):
        return "trajectory-models"
    if relative_path.startswith(("code/weights/", "data/model/")):
        return "model"
    return "paper-data" if relative_path.startswith("data/paper/") else "software"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_relative(value):
    p = PurePosixPath(value)
    if not value or "\\" in value or ":" in value or p.is_absolute() or any(x in {"..", ".", ""} for x in value.split("/")):
        raise ValueError(f"Unsafe archive/manifest path: {value!r}")
    return p


def files(root=ROOT):
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        frozen_tmol = archive_group(rel.as_posix()) == "tmol-data"
        if any((x in EXCLUDE and not (frozen_tmol and x in {"output", "outputs"}))
               or x.endswith(".egg-info") for x in rel.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Release cannot contain symlinks: {rel}")
        if not path.is_file() or path.suffix in {".pyc", ".pyo"}:
            continue
        if rel.as_posix() in {"release_manifest.json", "data/file_manifest.json"}:
            continue
        yield path, rel.as_posix()


def seal(root=ROOT):
    entries = [{"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)} for p, rel in files(root)]
    manifest = {"schema": "NecTo-main-files-v1", "files": entries}
    (root / "release_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": "sealed", "files": len(entries), "bytes": sum(e["bytes"] for e in entries)}


def verify(root=ROOT, manifest_path=None, groups=None):
    root = Path(root)
    manifest = json.loads(Path(manifest_path or root / "release_manifest.json").read_text(encoding="utf-8"))
    selected_groups = set(groups or GROUPS)
    if selected_groups - set(GROUPS):
        raise ValueError("Unknown archive group: " + ", ".join(sorted(selected_groups - set(GROUPS))))
    entries = [e for e in manifest["files"] if archive_group(e["path"]) in selected_groups]
    failures = []
    if groups:
        for group in sorted(selected_groups):
            if not any(archive_group(e["path"]) == group for e in entries):
                failures.append({"group": group, "reason": "no_sealed_files_for_group"})
    for e in entries:
        rel = safe_relative(e["path"])
        p = root.joinpath(*rel.parts)
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink():
            failures.append({"path": e["path"], "reason": "unsafe_path"})
        elif not p.is_file():
            failures.append({"path": e["path"], "reason": "missing"})
        elif p.stat().st_size != e["bytes"] or sha256(p) != e["sha256"]:
            failures.append({"path": e["path"], "reason": "size_or_sha256_mismatch"})
    return {"status": "passed" if not failures else "failed", "groups": sorted(selected_groups),
            "files": len(entries), "total_sealed_files": len(manifest["files"]), "failures": failures}


def package(output, root=ROOT):
    """Split archives have one NecTo-main/ root and may be merged after verification."""
    output = Path(output).resolve()
    if output == root.resolve() or output.is_relative_to((root / "data").resolve()):
        raise ValueError("Use dist/ or a directory outside data/ for archives")
    output.mkdir(parents=True, exist_ok=True)
    result = verify(root)
    if result["status"] != "passed":
        raise ValueError("Seal/verify release before packaging: " + json.dumps(result))
    items = list(files(root)) + [(root / "release_manifest.json", "release_manifest.json")]
    archives = []
    for group in GROUPS:
        chosen = []
        for p, rel in items:
            selected = archive_group(rel)
            if selected == group and not p.resolve().is_relative_to(output):
                chosen.append((p, rel))
        if not chosen:
            continue
        dest = output / f"NecTo-main-{group}.zip"
        if dest.exists():
            raise FileExistsError(f"Choose a new output directory: {dest}")
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            for p, rel in chosen:
                before = sha256(p)
                z.write(p, "NecTo-main/" + rel)
                if sha256(p) != before:
                    raise RuntimeError("Source changed during packaging: " + rel)
        with zipfile.ZipFile(dest) as z:
            if z.testzip():
                raise RuntimeError("Archive CRC failed")
            for p, rel in chosen:
                h = hashlib.sha256()
                with z.open("NecTo-main/" + rel) as f:
                    for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        h.update(b)
                if h.hexdigest() != sha256(p):
                    raise RuntimeError("Archive SHA mismatch: " + rel)
        archives.append({"file": dest.name, "bytes": dest.stat().st_size, "sha256": sha256(dest), "files": len(chosen), "url": None})
    receipt = {"schema": "NecTo-main-archives-v1", "published": False, "archives": archives}
    (output / "archives.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def unpack(archive, destination, expected_sha256):
    archive, destination = Path(archive), Path(destination).resolve()
    if sha256(archive) != expected_sha256.lower():
        raise ValueError("Archive SHA256 mismatch")
    with zipfile.ZipFile(archive) as z:
        targets = set()
        for entry in z.infolist():
            value = entry.filename.rstrip("/")
            rel = safe_relative(value)
            if rel.parts[0] != "NecTo-main":
                raise ValueError("Expected a NecTo-main/ archive root")
            mode = entry.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError("Symlinks are forbidden")
            target = destination.joinpath(*rel.parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError("Archive target escapes destination")
            key = str(target).casefold()
            if key in targets:
                raise ValueError("Duplicate archive member")
            targets.add(key)
            if target.exists() and not entry.is_dir():
                with z.open(entry) as f:
                    h = hashlib.sha256()
                    for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        h.update(b)
                if not target.is_file() or sha256(target) != h.hexdigest():
                    raise FileExistsError("Refusing to replace different file: " + str(target))
        # All path and overwrite checks precede any writes.
        destination.mkdir(parents=True, exist_ok=True)
        for entry in z.infolist():
            target = destination.joinpath(*safe_relative(entry.filename.rstrip("/")).parts)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    return {"status": "unpacked", "root": str(destination / "NecTo-main")}


def fetch(url, output, expected_sha256):
    if urllib.parse.urlparse(url).scheme != "https":
        raise ValueError("A direct HTTPS download URL is required")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, prefix="NecTo-download-") as f:
        temporary = Path(f.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                if urllib.parse.urlparse(response.geturl()).scheme != "https":
                    raise ValueError("Refusing a redirect to an insecure URL")
                shutil.copyfileobj(response, f)
            f.close()
            if sha256(temporary) != expected_sha256.lower():
                raise ValueError("Downloaded archive SHA256 mismatch")
            temporary.replace(output)
        finally:
            if temporary.exists():
                temporary.unlink()
    return {"status": "downloaded", "file": str(output), "sha256": expected_sha256.lower()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("seal")
    v = sub.add_parser("verify"); v.add_argument("--root", type=Path, default=ROOT)
    v.add_argument("--group", action="append", choices=GROUPS,
                   help="Verify only a downloaded archive group; repeat for multiple groups. Default: all files.")
    b = sub.add_parser("pack"); b.add_argument("--output", type=Path, required=True)
    u = sub.add_parser("unpack"); u.add_argument("archive", type=Path); u.add_argument("--destination", type=Path, required=True); u.add_argument("--sha256", required=True)
    d = sub.add_parser("fetch"); d.add_argument("url"); d.add_argument("--output", type=Path, required=True); d.add_argument("--sha256", required=True)
    a = p.parse_args()
    if a.command == "seal": result = seal()
    elif a.command == "verify": result = verify(a.root, groups=a.group)
    elif a.command == "pack": result = package(a.output)
    elif a.command == "unpack": result = unpack(a.archive, a.destination, a.sha256)
    else: result = fetch(a.url, a.output, a.sha256)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get("status") == "failed" else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileExistsError, OSError) as exc:
        print(f"NecTo data error: {exc}", file=sys.stderr)
        sys.exit(2)
