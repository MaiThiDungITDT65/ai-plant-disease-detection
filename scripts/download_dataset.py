"""Acquire the PlantVillage color Tomato subset and compute initial inventory.

Downloads only the 10 RGB Tomato class folders plus official citation,
license/README, and leaf-group metadata from ``spMohanty/PlantVillage-Dataset``
via Git sparse checkout, verifies paths, removes temporary clone storage, and
records provenance and initial dataset statistics in ``data/dataset_provenance.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import stat
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPECTED_CLASS_NAMES, RAW_COLOR_DIR, RAW_DATA_DIR, RAW_METADATA_DIR, DATA_DIR

REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
REPO_BRANCH = "master"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SAMPLE_PER_CLASS = 30
SAMPLE_SEED = 42


def _handle_remove_readonly(func: Any, path: str, exc_info: Any) -> None:
    """Ensure read-only Git pack/index files on Windows can be deleted cleanly."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onerror=_handle_remove_readonly)


def _ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(
            f"Path traversal blocked: {resolved_target} is outside {resolved_base}"
        ) from exc
    return resolved_target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def download_tomato_subset(force: bool = False) -> dict[str, Any]:
    """Sparse-checkout only the 10 color Tomato classes and metadata into data/raw/."""
    existing_classes = (
        [p for p in RAW_COLOR_DIR.iterdir() if p.is_dir()]
        if RAW_COLOR_DIR.exists()
        else []
    )
    if existing_classes and not force:
        print(
            f"Found existing raw color directory with {len(existing_classes)} class folders at {RAW_COLOR_DIR}. "
            "Skipping download (use --force to re-download)."
        )
        return {
            "status": "already_present",
            "repo_url": REPO_URL,
            "branch": REPO_BRANCH,
            "commit_sha": None,
        }

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = DATA_DIR / "_tmp_plantvillage_clone"
    _safe_rmtree(tmp_dir)

    if force:
        _safe_rmtree(RAW_COLOR_DIR)
        _safe_rmtree(RAW_METADATA_DIR)

    RAW_COLOR_DIR.mkdir(parents=True, exist_ok=True)
    RAW_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Cloning sparse metadata from {REPO_URL} (branch={REPO_BRANCH})...")
        _run_git(
            [
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--depth",
                "1",
                "--branch",
                REPO_BRANCH,
                REPO_URL,
                str(tmp_dir),
            ]
        )
        _run_git(["sparse-checkout", "init", "--cone"], cwd=tmp_dir)

        print("Checking out root metadata and filtered leafmaps...")
        _run_git(["sparse-checkout", "set", "leaf_grouping/filtered_leafmaps"], cwd=tmp_dir)
        _run_git(["checkout"], cwd=tmp_dir)

        commit_sha = _run_git(["rev-parse", "HEAD"], cwd=tmp_dir)

        # Copy metadata files cleanly without executing anything
        for filename in ("leaf-map.json", "CITATION.cff", "README.md", "README_HF.md"):
            src_meta = tmp_dir / filename
            if src_meta.is_file():
                dest_meta = _ensure_within_directory(RAW_METADATA_DIR, RAW_METADATA_DIR / filename)
                shutil.copy2(src_meta, dest_meta)

        src_leafmaps_dir = tmp_dir / "leaf_grouping" / "filtered_leafmaps"
        if src_leafmaps_dir.is_dir():
            dest_leafmaps_dir = _ensure_within_directory(
                RAW_METADATA_DIR, RAW_METADATA_DIR / "filtered_leafmaps"
            )
            dest_leafmaps_dir.mkdir(parents=True, exist_ok=True)
            for csv_file in sorted(src_leafmaps_dir.glob("Tomato___*.csv")):
                dest_csv = _ensure_within_directory(dest_leafmaps_dir, dest_leafmaps_dir / csv_file.name)
                shutil.copy2(csv_file, dest_csv)

        # Check out each Tomato class folder incrementally to avoid huge single promisor packs
        for idx, cls_name in enumerate(EXPECTED_CLASS_NAMES, start=1):
            print(f"[{idx}/{len(EXPECTED_CLASS_NAMES)}] Checking out raw/color/{cls_name}...")
            _run_git(["sparse-checkout", "set", f"raw/color/{cls_name}"], cwd=tmp_dir)
            _run_git(["checkout"], cwd=tmp_dir)

            src_class_dir = tmp_dir / "raw" / "color" / cls_name
            if not src_class_dir.is_dir():
                raise FileNotFoundError(f"Expected class directory missing after checkout: {src_class_dir}")

            dest_class_dir = _ensure_within_directory(RAW_COLOR_DIR, RAW_COLOR_DIR / cls_name)
            dest_class_dir.mkdir(parents=True, exist_ok=True)
            copied_count = 0
            for item in src_class_dir.iterdir():
                if item.is_file():
                    dest_file = _ensure_within_directory(dest_class_dir, dest_class_dir / item.name)
                    shutil.copy2(item, dest_file)
                    copied_count += 1
            print(f"    Copied {copied_count} files.")

        return {
            "status": "downloaded",
            "repo_url": REPO_URL,
            "branch": REPO_BRANCH,
            "commit_sha": commit_sha,
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    finally:
        _safe_rmtree(tmp_dir)


def _extract_leaf_stem(filename: str) -> str:
    """Extract normalized leaf identifier stem from PlantVillage image filename."""
    stem = Path(filename).stem
    if "___" in stem:
        stem = stem.split("___", 1)[1]
    return stem.strip().lower()


def compute_initial_inventory() -> dict[str, Any]:
    """Inspect downloaded raw Tomato images, dimensions, readability, and leaf-map coverage."""
    if not RAW_COLOR_DIR.exists():
        raise FileNotFoundError(f"Raw color directory not found: {RAW_COLOR_DIR}")

    class_dirs = sorted([p for p in RAW_COLOR_DIR.iterdir() if p.is_dir()], key=lambda p: p.name)
    actual_class_names = [p.name for p in class_dirs]
    missing_classes = [c for c in EXPECTED_CLASS_NAMES if c not in actual_class_names]
    unexpected_classes = [c for c in actual_class_names if c not in EXPECTED_CLASS_NAMES]

    # Load leaf-map.json if available
    leaf_map_path = RAW_METADATA_DIR / "leaf-map.json"
    leaf_map_lower: dict[str, list[str]] = {}
    if leaf_map_path.is_file():
        with leaf_map_path.open("r", encoding="utf-8") as f:
            raw_leaf_map = json.load(f)
        for key, val in raw_leaf_map.items():
            leaf_map_lower[str(key).strip().lower()] = list(val) if isinstance(val, list) else [str(val)]

    filtered_leafmaps_dir = RAW_METADATA_DIR / "filtered_leafmaps"
    filtered_leafmap_csvs = (
        sorted(p.name for p in filtered_leafmaps_dir.glob("*.csv"))
        if filtered_leafmaps_dir.is_dir()
        else []
    )

    rng = random.Random(SAMPLE_SEED)
    class_counts: dict[str, int] = {}
    extension_counts: Counter[str] = Counter()
    total_bytes = 0
    total_images = 0

    sampled_checked = 0
    sampled_errors: list[dict[str, str]] = []
    dimension_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    leaf_map_coverage_by_class: dict[str, dict[str, Any]] = {}
    total_exact_matched = 0
    total_alias_matched = 0
    all_distinct_leaf_groups: set[str] = set()

    for class_dir in class_dirs:
        files = sorted([p for p in class_dir.iterdir() if p.is_file()], key=lambda p: p.name)
        image_files: list[Path] = []
        for file_path in files:
            ext = file_path.suffix
            extension_counts[ext] += 1
            total_bytes += file_path.stat().st_size
            if ext.lower() in IMAGE_EXTENSIONS:
                image_files.append(file_path)

        class_counts[class_dir.name] = len(image_files)
        total_images += len(image_files)

        # Representative readability & dimension check (deterministic sample)
        sample_size = min(SAMPLE_PER_CLASS, len(image_files))
        sampled_files = rng.sample(image_files, sample_size) if sample_size > 0 else []
        for img_path in sampled_files:
            sampled_checked += 1
            try:
                with Image.open(img_path) as img:
                    img.load()
                    dimension_counts[f"{img.width}x{img.height}"] += 1
                    mode_counts[img.mode] += 1
            except Exception as exc:  # noqa: BLE001
                sampled_errors.append(
                    {"file": str(img_path.relative_to(PROJECT_ROOT)), "error": str(exc)}
                )

        # Leaf-map coverage check against leaf-map.json (exact stem + verified Target_Spot alias)
        exact_matched = 0
        alias_matched = 0
        class_leaf_groups: set[str] = set()
        for img_path in image_files:
            stem = _extract_leaf_stem(img_path.name)
            entries = leaf_map_lower.get(stem)
            if entries:
                exact_matched += 1
                for entry in entries:
                    class_leaf_groups.add(entry)
                    all_distinct_leaf_groups.add(entry)
                continue

            if class_dir.name == "Tomato___Target_Spot" and stem.startswith("com.g_tgs_fl "):
                alias_stem = "com.g_fl " + stem[len("com.g_tgs_fl "):]
                alias_entries = leaf_map_lower.get(alias_stem)
                if alias_entries and any(e.startswith("Tomato___Target_Spot:::") for e in alias_entries):
                    alias_matched += 1
                    for entry in alias_entries:
                        class_leaf_groups.add(entry)
                        all_distinct_leaf_groups.add(entry)

        matched_with_alias = exact_matched + alias_matched
        total_exact_matched += exact_matched
        total_alias_matched += alias_matched
        leaf_map_coverage_by_class[class_dir.name] = {
            "total_images": len(image_files),
            "exact_stem_matched": exact_matched,
            "normalized_alias_matched": alias_matched,
            "total_matched_with_alias": matched_with_alias,
            "unmatched_in_leaf_map": len(image_files) - matched_with_alias,
            "coverage_pct": round((matched_with_alias / len(image_files)) * 100, 2)
            if image_files
            else 0.0,
            "distinct_leaf_groups": len(class_leaf_groups),
        }

    total_matched_with_alias = total_exact_matched + total_alias_matched
    metadata_hashes: dict[str, str] = {}
    for meta_name in ("leaf-map.json", "CITATION.cff", "README.md", "README_HF.md"):
        meta_path = RAW_METADATA_DIR / meta_name
        if meta_path.is_file():
            metadata_hashes[meta_name] = _sha256_file(meta_path)

    return {
        "num_class_directories": len(class_dirs),
        "actual_class_names": actual_class_names,
        "missing_expected_classes": missing_classes,
        "unexpected_classes": unexpected_classes,
        "class_image_counts": class_counts,
        "total_images": total_images,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "file_extensions": dict(sorted(extension_counts.items())),
        "representative_readability_check": {
            "sample_seed": SAMPLE_SEED,
            "sample_per_class_target": SAMPLE_PER_CLASS,
            "images_checked": sampled_checked,
            "read_errors_count": len(sampled_errors),
            "read_errors": sampled_errors,
            "dimensions_distribution": dict(dimension_counts.most_common()),
            "color_modes_distribution": dict(mode_counts.most_common()),
        },
        "leaf_group_metadata": {
            "leaf_map_json_present": leaf_map_path.is_file(),
            "leaf_map_total_entries": len(leaf_map_lower),
            "total_tomato_images_exact_matched": total_exact_matched,
            "total_tomato_images_alias_matched": total_alias_matched,
            "total_tomato_images_matched_with_alias": total_matched_with_alias,
            "total_tomato_images_unmatched": total_images - total_matched_with_alias,
            "exact_coverage_pct": round((total_exact_matched / total_images) * 100, 2)
            if total_images
            else 0.0,
            "overall_coverage_with_alias_pct": round((total_matched_with_alias / total_images) * 100, 2)
            if total_images
            else 0.0,
            "total_distinct_tomato_leaf_groups": len(all_distinct_leaf_groups),
            "filtered_leafmap_csvs": filtered_leafmap_csvs,
            "coverage_by_class": leaf_map_coverage_by_class,
        },
        "original_train_test_manifests_in_raw_tomato_subset": False,
        "metadata_sha256": metadata_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire PlantVillage Tomato subset and run inventory.")
    parser.add_argument("--force", action="store_true", help="Re-download raw Tomato subset.")
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Skip download and recompute inventory/provenance from existing data/raw/.",
    )
    args = parser.parse_args()

    provenance_path = DATA_DIR / "dataset_provenance.json"
    existing_acquisition: dict[str, Any] = {}
    if provenance_path.is_file():
        with provenance_path.open("r", encoding="utf-8") as f:
            existing_provenance = json.load(f)
            existing_acquisition = existing_provenance.get("acquisition", {})

    if args.inventory_only:
        acquisition_info = existing_acquisition or {
            "status": "inventory_only",
            "repo_url": REPO_URL,
            "branch": REPO_BRANCH,
            "commit_sha": None,
        }
    else:
        acquisition_info = download_tomato_subset(force=args.force)
        if acquisition_info.get("status") == "already_present" and existing_acquisition:
            acquisition_info = existing_acquisition

    inventory = compute_initial_inventory()
    provenance = {
        "dataset_name": "PlantVillage (Tomato RGB Subset)",
        "license_note": "CC BY-SA 3.0 (per upstream README_HF.md; repository root has no standalone LICENSE file)",
        "citation_doi": "10.3389/fpls.2016.01419",
        "acquisition": acquisition_info,
        "inventory_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with provenance_path.open("w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)

    print(f"Provenance and inventory saved to {provenance_path}")
    print(f"Classes: {inventory['num_class_directories']} | Total images: {inventory['total_images']} | Size: {inventory['total_size_mb']} MB")


if __name__ == "__main__":
    main()
