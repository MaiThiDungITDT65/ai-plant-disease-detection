"""Download only the Tomato classification subset from PlantDoc-Dataset safely on Windows.

Several PlantDoc filenames upstream contain '?' URL query strings (forbidden on NTFS).
This script reads the exact pinned Git tree via GitHub API, downloads only the Tomato
train/test images and LICENSE/README over HTTPS (TLS verified via certifi), verifies
every file's cryptographic Git blob SHA-1 against the pinned tree, and stores files
with Windows-safe filenames while recording original repo paths and SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import ssl
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import certifi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR

PLANTDOC_REPO_URL = "https://github.com/pratikkayal/PlantDoc-Dataset"
PLANTDOC_OWNER_REPO = "pratikkayal/PlantDoc-Dataset"
PLANTDOC_COMMIT_SHA = "5467f6012d78d1c446145d5f582da6096f852ae8"

EXTERNAL_PLANTDOC_DIR = DATA_DIR / "external" / "plantdoc"
PROVENANCE_OUTPUT = DATA_DIR / "external_plantdoc_provenance.json"

INVALID_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*]')


def _ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def _git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_filename(name: str, blob_sha: str, used_names: set[str]) -> str:
    sanitized = INVALID_WIN_CHARS_RE.sub("_", name).strip().rstrip(".")
    if not sanitized:
        sanitized = f"file_{blob_sha[:10]}.jpg"
    if sanitized != name:
        p = Path(sanitized)
        stem = p.stem[:80]
        sanitized = f"{stem}__{blob_sha[:8]}{p.suffix or '.jpg'}"
    candidate = sanitized
    counter = 1
    while candidate.lower() in used_names:
        p = Path(sanitized)
        candidate = f"{p.stem}_{counter}{p.suffix}"
        counter += 1
    used_names.add(candidate.lower())
    return candidate


def _fetch_bytes(url: str, ctx: ssl.SSLContext, retries: int = 4) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "plantcare-audit/1.0"})
            with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                import time
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def download_plantdoc_tomato(max_workers: int = 6) -> dict:
    EXTERNAL_PLANTDOC_DIR.mkdir(parents=True, exist_ok=True)
    metadata_dir = EXTERNAL_PLANTDOC_DIR / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    ext_root_resolved = EXTERNAL_PLANTDOC_DIR.resolve()
    ctx = _ssl_context()

    tree_url = (
        f"https://api.github.com/repos/{PLANTDOC_OWNER_REPO}/git/trees/"
        f"{PLANTDOC_COMMIT_SHA}?recursive=1"
    )
    tree_payload = json.loads(_fetch_bytes(tree_url, ctx).decode("utf-8"))
    if tree_payload.get("truncated"):
        raise RuntimeError("GitHub git tree response was truncated unexpectedly.")

    targets: list[tuple[str, str]] = []
    for item in tree_payload.get("tree", []):
        if item.get("type") != "blob":
            continue
        repo_path = str(item["path"])
        blob_sha = str(item["sha"])
        if repo_path in {"LICENSE.txt", "README.md"}:
            targets.append((repo_path, blob_sha))
            continue
        segs = repo_path.split("/")
        if len(segs) >= 3 and segs[0] in {"train", "test"} and "tomato" in segs[1].lower():
            targets.append((repo_path, blob_sha))

    # Pre-assign Windows-safe destination paths deterministically before parallel download
    used_per_dir: dict[Path, set[str]] = {}
    planned_jobs: list[tuple[str, str, Path, str, str, str]] = []

    for repo_path, blob_sha in sorted(targets, key=lambda t: t[0]):
        if repo_path in {"LICENSE.txt", "README.md"}:
            dst_file = (metadata_dir / repo_path).resolve()
            if not dst_file.is_relative_to(ext_root_resolved):
                raise RuntimeError(f"Path traversal blocked: {dst_file}")
            planned_jobs.append((repo_path, blob_sha, dst_file, "metadata", "metadata", repo_path))
            continue

        split_name, folder_name, *rest = repo_path.split("/")
        orig_filename = "_".join(rest)
        dst_cls = (EXTERNAL_PLANTDOC_DIR / split_name / folder_name).resolve()
        if not dst_cls.is_relative_to(ext_root_resolved):
            raise RuntimeError(f"Path traversal blocked: {dst_cls}")
        dst_cls.mkdir(parents=True, exist_ok=True)

        used = used_per_dir.setdefault(dst_cls, set())
        safe_name = _sanitize_filename(orig_filename, blob_sha, used)
        dst_file = (dst_cls / safe_name).resolve()
        if not dst_file.is_relative_to(ext_root_resolved):
            raise RuntimeError(f"Path traversal blocked: {dst_file}")
        planned_jobs.append((repo_path, blob_sha, dst_file, split_name, folder_name, orig_filename))

    def _download_one(job: tuple[str, str, Path, str, str, str]) -> dict | None:
        repo_path, expected_git_sha, dst_file, split_name, folder_name, orig_filename = job
        # If already cached on disk with matching Git blob SHA-1, reuse cleanly
        if dst_file.is_file():
            existing = dst_file.read_bytes()
            if _git_blob_sha1(existing) == expected_git_sha:
                raw_bytes = existing
            else:
                raw_bytes = None
        else:
            raw_bytes = None

        if raw_bytes is None:
            quoted_path = urllib.parse.quote(repo_path, safe="/")
            raw_url = f"https://raw.githubusercontent.com/{PLANTDOC_OWNER_REPO}/{PLANTDOC_COMMIT_SHA}/{quoted_path}"
            raw_bytes = _fetch_bytes(raw_url, ctx)
            actual_git_sha = _git_blob_sha1(raw_bytes)
            if actual_git_sha != expected_git_sha:
                raise RuntimeError(
                    f"Blob SHA-1 mismatch for {repo_path}: {actual_git_sha} != {expected_git_sha}"
                )
            dst_file.write_bytes(raw_bytes)

        if split_name == "metadata":
            return None
        return {
            "split_name": split_name,
            "folder_name": folder_name,
            "sanitized": dst_file.name != orig_filename,
            "original_repo_path": repo_path,
            "local_relative_path": dst_file.relative_to(PROJECT_ROOT).as_posix(),
            "git_blob_sha1": expected_git_sha,
            "file_sha256": _sha256_bytes(raw_bytes),
        }

    copied_counts: dict[str, dict[str, int]] = {"train": {}, "test": {}}
    sanitized_files: list[dict[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for rec in pool.map(_download_one, planned_jobs):
            if rec is None:
                continue
            sp = rec["split_name"]
            fn = rec["folder_name"]
            copied_counts[sp][fn] = copied_counts[sp].get(fn, 0) + 1
            if rec["sanitized"]:
                sanitized_files.append(
                    {
                        "original_repo_path": rec["original_repo_path"],
                        "local_relative_path": rec["local_relative_path"],
                        "git_blob_sha1": rec["git_blob_sha1"],
                        "file_sha256": rec["file_sha256"],
                    }
                )

    license_sha = (
        _sha256_bytes((metadata_dir / "LICENSE.txt").read_bytes())
        if (metadata_dir / "LICENSE.txt").is_file()
        else None
    )
    readme_sha = (
        _sha256_bytes((metadata_dir / "README.md").read_bytes())
        if (metadata_dir / "README.md").is_file()
        else None
    )

    provenance = {
        "dataset_name": "PlantDoc (Tomato Classification Subset)",
        "source_repository": PLANTDOC_REPO_URL,
        "pinned_commit_sha": PLANTDOC_COMMIT_SHA,
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-4.0 (Creative Commons Attribution 4.0 International)",
        "citation": (
            "Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). "
            "PlantDoc: A Dataset for Visual Plant Disease Detection. ACM India CoDS-COMAD 2020."
        ),
        "metadata_checksums_sha256": {
            "LICENSE.txt": license_sha,
            "README.md": readme_sha,
        },
        "raw_counts_by_split_and_folder": copied_counts,
        "total_train_files": sum(copied_counts["train"].values()),
        "total_test_files": sum(copied_counts["test"].values()),
        "total_files": sum(copied_counts["train"].values()) + sum(copied_counts["test"].values()),
        "windows_sanitized_filename_count": len(sanitized_files),
        "windows_sanitized_files": sanitized_files,
    }
    PROVENANCE_OUTPUT.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download only the Tomato classification subset from PlantDoc-Dataset safely on Windows."
    )
    parser.parse_args()
    prov = download_plantdoc_tomato()
    print(json.dumps({k: v for k, v in prov.items() if k != "windows_sanitized_files"}, indent=2, ensure_ascii=False))
