"""Dataset audit, metadata reconciliation, deduplication, grouping, and leakage-aware splitting.

All file paths stored in manifests are portable POSIX paths relative to the
supplied project root. Functions are deterministic for a fixed random seed and
do not modify or delete raw image files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    CANONICAL_CLASS_LABELS_EN,
    EXPECTED_CLASS_NAMES,
    EXPECTED_NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLIT_RATIOS,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

METADATA_PRIORITY: dict[str, int] = {
    "direct_leaf_map": 0,
    "verified_alias": 1,
    "verified_csv": 2,
    "verified_filename_group": 3,
    "unresolved": 4,
}

_GH_HL_RE = re.compile(r"^(GH_HL)\s+Leaf\s+(\d+)(?:\.(\d+))?(?:JPG)?$", re.IGNORECASE)
_GHLB_RE = re.compile(
    r"^(GHLB2|GHLB2ES|GHLB_PS|GHLB)\s+Leaf\s+(\d+)(?:\.(\d+))?(?:\s+Day\s+(\d+))?$",
    re.IGNORECASE,
)

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

NEAR_DUPLICATE_PRESETS: dict[str, tuple[int, int]] = {
    "strict_0_2": (0, 2),
    "high_2_4": (2, 4),
    "high_4_6": (4, 6),
    "moderate_6_8": (6, 8),
    "broad_8_10": (8, 10),
}


class UnionFind:
    """Deterministic disjoint-set structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True

    def components(self) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            groups[self.find(i)].append(i)
        return dict(groups)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_leaf_stem(filename: str) -> str:
    stem = Path(filename).stem
    if "___" in stem:
        stem = stem.split("___", 1)[1]
    return stem.strip()


def inspect_single_image(task: tuple[str, str, str, int, str, str]) -> dict[str, Any]:
    """Validate and hash a single image file without modifying it."""
    abs_path_str, rel_path_str, class_dir, class_idx, canonical_label, is_expected_class = task
    path = Path(abs_path_str)
    filename = path.name
    ext = path.suffix

    base_record: dict[str, Any] = {
        "relative_path": rel_path_str,
        "original_filename": filename,
        "original_class_dir": class_dir,
        "class_index": class_idx,
        "class_label": canonical_label,
        "file_extension": ext,
        "file_size_bytes": 0,
        "width": 0,
        "height": 0,
        "color_mode": "",
        "readability_status": "ok",
        "file_sha256": "",
        "pixel_hash": "",
        "phash": "",
        "dhash": "",
        "inclusion_status": "included",
        "exclusion_reason": "",
    }

    if not path.is_file():
        base_record["readability_status"] = "missing_file"
        base_record["inclusion_status"] = "excluded"
        base_record["exclusion_reason"] = "missing_file"
        return base_record

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        base_record["readability_status"] = f"read_error:{type(exc).__name__}"
        base_record["inclusion_status"] = "excluded"
        base_record["exclusion_reason"] = "unreadable_file"
        return base_record

    file_size = len(raw_bytes)
    base_record["file_size_bytes"] = file_size
    base_record["file_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    if file_size == 0:
        base_record["readability_status"] = "empty_file"
        base_record["inclusion_status"] = "excluded"
        base_record["exclusion_reason"] = "empty_file"
        return base_record

    if ext.lower() not in IMAGE_EXTENSIONS:
        base_record["readability_status"] = "unexpected_format"
        base_record["inclusion_status"] = "excluded"
        base_record["exclusion_reason"] = "unexpected_image_format"
        return base_record

    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            color_mode = str(img.mode)
            base_record["width"] = int(width)
            base_record["height"] = int(height)
            base_record["color_mode"] = color_mode

            if width <= 0 or height <= 0:
                base_record["readability_status"] = "invalid_dimensions"
                base_record["inclusion_status"] = "excluded"
                base_record["exclusion_reason"] = "invalid_dimensions"
                return base_record

            rgb = img.convert("RGB")
            base_record["pixel_hash"] = hashlib.sha256(rgb.tobytes()).hexdigest()
            base_record["phash"] = str(imagehash.phash(rgb))
            base_record["dhash"] = str(imagehash.dhash(rgb))
    except Exception as exc:  # noqa: BLE001
        base_record["readability_status"] = f"corrupted:{type(exc).__name__}"
        base_record["inclusion_status"] = "excluded"
        base_record["exclusion_reason"] = "corrupted_image"
        return base_record

    if is_expected_class != "1":
        base_record["readability_status"] = "unexpected_class"
        base_record["inclusion_status"] = "excluded"
        base_record["exclusion_reason"] = "unexpected_class_label"

    return base_record


def scan_raw_dataset(
    raw_color_dir: Path,
    project_root: Path = PROJECT_ROOT,
    expected_classes: tuple[str, ...] = EXPECTED_CLASS_NAMES,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Scan all images under ``raw_color_dir`` deterministically and return an inventory DataFrame."""
    if not raw_color_dir.is_dir():
        raise FileNotFoundError(f"Raw color directory does not exist: {raw_color_dir}")

    class_to_idx = {name: idx for idx, name in enumerate(expected_classes)}
    actual_dirs = sorted([d for d in raw_color_dir.iterdir() if d.is_dir()], key=lambda p: p.name)

    # Order expected classes first (in canonical order), then any unexpected directories
    ordered_dirs: list[Path] = []
    dir_map = {d.name: d for d in actual_dirs}
    for cls_name in expected_classes:
        if cls_name in dir_map:
            ordered_dirs.append(dir_map[cls_name])
    for d in actual_dirs:
        if d.name not in class_to_idx:
            ordered_dirs.append(d)

    tasks: list[tuple[str, str, str, int, str, str]] = []
    for class_dir in ordered_dirs:
        cls_name = class_dir.name
        is_expected = cls_name in class_to_idx
        cls_idx = class_to_idx[cls_name] if is_expected else -1
        canonical = CANONICAL_CLASS_LABELS_EN.get(cls_name, cls_name)

        files = sorted([p for p in class_dir.iterdir() if p.is_file()], key=lambda p: p.name)
        for file_path in files:
            rel_path = file_path.resolve().relative_to(project_root.resolve()).as_posix()
            tasks.append(
                (
                    str(file_path.resolve()),
                    rel_path,
                    cls_name,
                    cls_idx,
                    canonical,
                    "1" if is_expected else "0",
                )
            )

    if max_workers > 1 and len(tasks) > 64:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            records = list(executor.map(inspect_single_image, tasks, chunksize=64))
    else:
        records = [inspect_single_image(t) for t in tasks]

    for idx, rec in enumerate(records, start=1):
        rec["sample_id"] = f"PV_TOM_{idx:05d}"

    columns = [
        "sample_id",
        "relative_path",
        "original_filename",
        "original_class_dir",
        "class_index",
        "class_label",
        "file_extension",
        "file_size_bytes",
        "width",
        "height",
        "color_mode",
        "readability_status",
        "file_sha256",
        "pixel_hash",
        "phash",
        "dhash",
        "inclusion_status",
        "exclusion_reason",
    ]
    return pd.DataFrame(records, columns=columns)


def load_leaf_metadata(metadata_dir: Path) -> dict[str, Any]:
    """Load and reconcile leaf-map.json and class-specific filtered leaf-map CSV files."""
    leaf_map_path = metadata_dir / "leaf-map.json"
    leaf_map_lower: dict[str, list[str]] = {}
    multi_crop_keys = 0

    if leaf_map_path.is_file():
        raw_lm = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        for key, vals in raw_lm.items():
            norm_key = str(key).strip().lower()
            val_list = [str(v).strip() for v in (vals if isinstance(vals, list) else [vals])]
            leaf_map_lower[norm_key] = val_list
            if len(val_list) > 1 and any(v.startswith("Tomato") for v in val_list):
                multi_crop_keys += 1

    csv_dir = metadata_dir / "filtered_leafmaps"
    csv_map: dict[tuple[str, str], str] = {}
    csv_files_loaded: list[str] = []
    csv_extra_not_in_json = 0
    csv_json_conflicts = 0

    if csv_dir.is_dir():
        for csv_path in sorted(csv_dir.glob("Tomato___*.csv")):
            cls_name = csv_path.stem
            csv_files_loaded.append(csv_path.name)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fname = str(row.get("File Name", "")).strip()
                    leaf_num = str(row.get("Leaf #", "")).strip()
                    if not fname or not leaf_num:
                        continue
                    stem = Path(fname).stem.strip().lower()
                    leaf_id = f"{cls_name}:::{leaf_num}"
                    csv_map[(cls_name, stem)] = leaf_id

                    json_vals = leaf_map_lower.get(stem)
                    if not json_vals:
                        csv_extra_not_in_json += 1
                    elif leaf_id not in json_vals:
                        csv_json_conflicts += 1

    # Build deterministic Early Blight conflicted-copy alias index only when unique
    conflicted_copy_map: dict[tuple[str, str], str] = {}
    for key, vals in leaf_map_lower.items():
        if " (kelsee baranowski's conflicted copy" in key:
            base_stem = key.split(" (kelsee baranowski's conflicted copy", 1)[0].strip()
            for v in vals:
                if v.startswith("Tomato___"):
                    cls_prefix = v.split(":::", 1)[0]
                    conflicted_copy_map[(cls_prefix, base_stem)] = v

    return {
        "leaf_map_lower": leaf_map_lower,
        "csv_map": csv_map,
        "conflicted_copy_map": conflicted_copy_map,
        "reconciliation": {
            "leaf_map_json_present": leaf_map_path.is_file(),
            "leaf_map_total_keys": len(leaf_map_lower),
            "multi_crop_keys_touching_tomato": multi_crop_keys,
            "csv_files_loaded": csv_files_loaded,
            "csv_total_rows": len(csv_map),
            "csv_extra_not_in_json": csv_extra_not_in_json,
            "csv_json_conflicts": csv_json_conflicts,
        },
    }


def _extract_class_matching_entries(entries: list[str] | None, class_dir: str) -> list[str]:
    if not entries:
        return []
    prefix = f"{class_dir}:::"
    return [e for e in entries if e.startswith(prefix)]


def match_leaf_metadata(df: pd.DataFrame, metadata_bundle: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign leaf_group_id and metadata_match_method cleanly without cross-crop collisions."""
    out = df.copy()
    leaf_map_lower: dict[str, list[str]] = metadata_bundle["leaf_map_lower"]
    csv_map: dict[tuple[str, str], str] = metadata_bundle["csv_map"]
    conflicted_copy_map: dict[tuple[str, str], str] = metadata_bundle["conflicted_copy_map"]

    leaf_group_ids: list[str] = []
    match_methods: list[str] = []
    alias_collisions = 0
    contradictory_assignments = 0

    for row in out.itertuples(index=False):
        cls_dir = str(row.original_class_dir)
        raw_stem = _extract_leaf_stem(str(row.original_filename))
        stem_lower = raw_stem.lower()

        # 1. Direct leaf-map.json match filtered strictly to the image's Tomato class
        direct_hits = _extract_class_matching_entries(leaf_map_lower.get(stem_lower), cls_dir)
        csv_hit = csv_map.get((cls_dir, stem_lower))

        if direct_hits:
            if len(direct_hits) > 1 or (csv_hit and csv_hit not in direct_hits):
                contradictory_assignments += 1
            leaf_group_ids.append(direct_hits[0])
            match_methods.append("direct_leaf_map")
            continue

        # 2. Verified Target Spot alias: Com.G_TgS_FL <id> -> com.g_fl <id>
        if cls_dir == "Tomato___Target_Spot" and stem_lower.startswith("com.g_tgs_fl "):
            alias_stem = "com.g_fl " + stem_lower[len("com.g_tgs_fl "):]
            alias_hits = _extract_class_matching_entries(leaf_map_lower.get(alias_stem), cls_dir)
            if len(alias_hits) == 1:
                # Ensure alias target does not collide with any unrelated class in leaf-map
                all_alias_entries = leaf_map_lower.get(alias_stem, [])
                if len(all_alias_entries) > 1:
                    alias_collisions += 1
                leaf_group_ids.append(alias_hits[0])
                match_methods.append("verified_alias")
                continue

        # 3. Verified Early Blight conflicted-copy alias
        conflicted_hit = conflicted_copy_map.get((cls_dir, stem_lower))
        if conflicted_hit:
            leaf_group_ids.append(conflicted_hit)
            match_methods.append("verified_alias")
            continue

        # 4. Direct filtered_leafmaps CSV fallback
        if csv_hit:
            leaf_group_ids.append(csv_hit)
            match_methods.append("verified_csv")
            continue

        # 5. Verified explicit filename leaf-ID conventions (GH_HL Leaf N / GHLB* Leaf N)
        m_gh_hl = _GH_HL_RE.match(raw_stem)
        if m_gh_hl:
            leaf_num = m_gh_hl.group(2)
            leaf_group_ids.append(f"fn::gh_hl::leaf_{leaf_num}")
            match_methods.append("verified_filename_group")
            continue

        m_ghlb = _GHLB_RE.match(raw_stem)
        if m_ghlb:
            prefix_norm = m_ghlb.group(1).lower()
            leaf_num = m_ghlb.group(2)
            leaf_group_ids.append(f"fn::{prefix_norm}::leaf_{leaf_num}")
            match_methods.append("verified_filename_group")
            continue

        # 6. Unresolved (do NOT invent leaf identifiers)
        leaf_group_ids.append("")
        match_methods.append("unresolved")

    out["leaf_group_id"] = leaf_group_ids
    out["metadata_match_method"] = match_methods

    # Audit summary per method
    method_counts = Counter(match_methods)
    unique_groups_by_method: dict[str, int] = {}
    for method in ("direct_leaf_map", "verified_alias", "verified_csv", "verified_filename_group"):
        sub = out.loc[out["metadata_match_method"] == method, "leaf_group_id"]
        unique_groups_by_method[method] = int(sub[sub != ""].nunique())

    # Detect cross-class leaf_group_id cases (e.g., GH_HL Leaf 170 / 173 across Late_blight and healthy)
    non_empty = out[out["leaf_group_id"] != ""]
    group_classes = non_empty.groupby("leaf_group_id")["original_class_dir"].nunique()
    cross_class_leaf_groups = sorted(group_classes[group_classes > 1].index.tolist())

    audit_info = {
        "method_image_counts": dict(method_counts),
        "method_unique_group_counts": unique_groups_by_method,
        "alias_collisions_detected": alias_collisions,
        "contradictory_assignments_detected": contradictory_assignments,
        "cross_class_leaf_group_ids": cross_class_leaf_groups,
    }
    return out, audit_info


def detect_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect file-SHA256 and decoded-RGB pixel-hash duplicates across all readable images."""
    out = df.copy()
    out["duplicate_group_id"] = ""
    out["representative_sample_id"] = ""

    readable_mask = (out["readability_status"] == "ok") & (out["inclusion_status"] == "included")
    readable_indices = out.index[readable_mask].tolist()

    uf = UnionFind(len(readable_indices))
    sha_first: dict[str, int] = {}
    pix_first: dict[str, int] = {}

    for pos, df_idx in enumerate(readable_indices):
        f_sha = str(out.at[df_idx, "file_sha256"])
        p_hash = str(out.at[df_idx, "pixel_hash"])
        if f_sha:
            if f_sha in sha_first:
                uf.union(pos, sha_first[f_sha])
            else:
                sha_first[f_sha] = pos
        if p_hash:
            if p_hash in pix_first:
                uf.union(pos, pix_first[p_hash])
            else:
                pix_first[p_hash] = pos

    clusters_raw = [c for c in uf.components().values() if len(c) > 1]
    # Sort clusters deterministically by earliest sample_id
    clusters_sorted = sorted(
        clusters_raw,
        key=lambda comp: min(str(out.at[readable_indices[p], "sample_id"]) for p in comp),
    )

    same_label_clusters: list[dict[str, Any]] = []
    conflicting_clusters: list[dict[str, Any]] = []

    exact_file_dup_excess = 0
    pixel_dup_excess = 0
    same_label_excluded = 0
    conflicting_excluded = 0

    # Count exact SHA-256 and pixel-hash collisions across readable set
    sha_counts = out.loc[readable_mask, "file_sha256"].value_counts()
    pix_counts = out.loc[readable_mask, "pixel_hash"].value_counts()
    exact_file_dup_excess = int((sha_counts[sha_counts > 1] - 1).sum())
    pixel_dup_excess = int((pix_counts[pix_counts > 1] - 1).sum())

    for cluster_num, comp in enumerate(clusters_sorted, start=1):
        dup_id = f"EXACT_DUP_{cluster_num:04d}"
        member_df_indices = [readable_indices[p] for p in comp]
        classes_in_cluster = sorted({str(out.at[i, "original_class_dir"]) for i in member_df_indices})
        unique_shas = sorted({str(out.at[i, "file_sha256"]) for i in member_df_indices})
        unique_pix = sorted({str(out.at[i, "pixel_hash"]) for i in member_df_indices})

        if len(classes_in_cluster) > 1:
            # Quarantine ALL members of conflicting-label clusters
            for df_i in member_df_indices:
                out.at[df_i, "duplicate_group_id"] = dup_id
                out.at[df_i, "inclusion_status"] = "excluded"
                out.at[df_i, "exclusion_reason"] = "exact_duplicate_conflicting_label"
            conflicting_excluded += len(member_df_indices)
            conflicting_clusters.append(
                {
                    "duplicate_group_id": dup_id,
                    "classes": classes_in_cluster,
                    "sample_ids": [str(out.at[i, "sample_id"]) for i in member_df_indices],
                    "relative_paths": [str(out.at[i, "relative_path"]) for i in member_df_indices],
                    "unique_file_sha256_count": len(unique_shas),
                    "unique_pixel_hash_count": len(unique_pix),
                    "action": "quarantined_all",
                }
            )
        else:
            # Retain one deterministic representative: highest metadata quality, then lexicographically smallest relative_path
            sorted_members = sorted(
                member_df_indices,
                key=lambda i: (
                    METADATA_PRIORITY.get(str(out.at[i, "metadata_match_method"]), 99),
                    str(out.at[i, "relative_path"]),
                ),
            )
            rep_idx = sorted_members[0]
            rep_sid = str(out.at[rep_idx, "sample_id"])
            for df_i in sorted_members:
                out.at[df_i, "duplicate_group_id"] = dup_id
                out.at[df_i, "representative_sample_id"] = rep_sid
                if df_i != rep_idx:
                    out.at[df_i, "inclusion_status"] = "excluded"
                    out.at[df_i, "exclusion_reason"] = "exact_duplicate_same_label"
                    same_label_excluded += 1

            same_label_clusters.append(
                {
                    "duplicate_group_id": dup_id,
                    "class": classes_in_cluster[0],
                    "representative_sample_id": rep_sid,
                    "sample_ids": [str(out.at[i, "sample_id"]) for i in sorted_members],
                    "relative_paths": [str(out.at[i, "relative_path"]) for i in sorted_members],
                    "unique_file_sha256_count": len(unique_shas),
                    "unique_pixel_hash_count": len(unique_pix),
                    "action": "retained_representative_only",
                }
            )

    summary = {
        "readable_images_checked": len(readable_indices),
        "exact_file_sha256_duplicate_excess_count": exact_file_dup_excess,
        "decoded_pixel_hash_duplicate_excess_count": pixel_dup_excess,
        "same_label_clusters_count": len(same_label_clusters),
        "same_label_duplicates_excluded": same_label_excluded,
        "conflicting_label_clusters_count": len(conflicting_clusters),
        "conflicting_label_samples_quarantined": conflicting_excluded,
        "total_exact_duplicate_exclusions": same_label_excluded + conflicting_excluded,
        "encoding_diff_only_clusters": sum(
            1 for c in (same_label_clusters + conflicting_clusters) if c["unique_file_sha256_count"] > 1
        ),
        "same_label_clusters": same_label_clusters,
        "conflicting_label_clusters": conflicting_clusters,
    }
    return out, summary


def hex_hashes_to_uint8(hex_series: pd.Series | list[str]) -> np.ndarray:
    """Convert 16-char hexadecimal perceptual hash strings into an (N, 8) uint8 array."""
    rows = [bytes.fromhex(str(h)) for h in hex_series]
    if not rows:
        return np.zeros((0, 8), dtype=np.uint8)
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), 8)


def find_near_duplicate_pairs(
    retained_df: pd.DataFrame,
    max_phash_dist: int = 8,
    chunk_size: int = 512,
) -> pd.DataFrame:
    """Find all retained pairs with pHash Hamming distance <= ``max_phash_dist`` via vectorized XOR."""
    df = retained_df.reset_index(drop=True)
    n = len(df)
    columns = [
        "sample_id_1",
        "sample_id_2",
        "class_1",
        "class_2",
        "same_class",
        "phash_dist",
        "dhash_dist",
        "leaf_group_1",
        "leaf_group_2",
        "same_leaf_group",
        "relative_path_1",
        "relative_path_2",
    ]
    if n < 2:
        return pd.DataFrame(columns=columns)

    phash_arr = hex_hashes_to_uint8(df["phash"].tolist())
    dhash_arr = hex_hashes_to_uint8(df["dhash"].tolist())

    sample_ids = df["sample_id"].tolist()
    classes = df["original_class_dir"].tolist()
    leaf_groups = df["leaf_group_id"].tolist()
    rel_paths = df["relative_path"].tolist()

    pair_records: list[dict[str, Any]] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = phash_arr[start:end]  # (C, 8)
        target = phash_arr[start:n]   # (M, 8)
        xor_p = np.bitwise_xor(chunk[:, None, :], target[None, :, :])
        dist_p = _POPCOUNT_LUT[xor_p].sum(axis=2)  # (C, M)

        local_i, local_j = np.where(dist_p <= max_phash_dist)
        for li, lj in zip(local_i.tolist(), local_j.tolist()):
            gi = start + li
            gj = start + lj
            if gi >= gj:
                continue
            p_dist = int(dist_p[li, lj])
            d_dist = int(_POPCOUNT_LUT[np.bitwise_xor(dhash_arr[gi], dhash_arr[gj])].sum())
            lg1 = str(leaf_groups[gi])
            lg2 = str(leaf_groups[gj])
            pair_records.append(
                {
                    "sample_id_1": str(sample_ids[gi]),
                    "sample_id_2": str(sample_ids[gj]),
                    "class_1": str(classes[gi]),
                    "class_2": str(classes[gj]),
                    "same_class": str(classes[gi]) == str(classes[gj]),
                    "phash_dist": p_dist,
                    "dhash_dist": d_dist,
                    "leaf_group_1": lg1,
                    "leaf_group_2": lg2,
                    "same_leaf_group": bool(lg1 and lg1 == lg2),
                    "relative_path_1": str(rel_paths[gi]),
                    "relative_path_2": str(rel_paths[gj]),
                }
            )

    if not pair_records:
        return pd.DataFrame(columns=columns)

    pairs_df = pd.DataFrame(pair_records, columns=columns)
    pairs_df = pairs_df.sort_values(
        by=["phash_dist", "dhash_dist", "sample_id_1", "sample_id_2"]
    ).reset_index(drop=True)
    return pairs_df


def evaluate_near_duplicate_thresholds(
    retained_df: pd.DataFrame,
    candidate_pairs_df: pd.DataFrame,
    presets: dict[str, tuple[int, int]] = NEAR_DUPLICATE_PRESETS,
) -> list[dict[str, Any]]:
    """Evaluate candidate (pHash, dHash) acceptance thresholds for over-merging risk."""
    sample_ids = retained_df["sample_id"].tolist()
    sid_to_pos = {sid: idx for idx, sid in enumerate(sample_ids)}

    results: list[dict[str, Any]] = []
    for preset_name, (p_thresh, d_thresh) in presets.items():
        if len(candidate_pairs_df) > 0:
            mask = (candidate_pairs_df["phash_dist"] <= p_thresh) & (
                candidate_pairs_df["dhash_dist"] <= d_thresh
            )
            sub = candidate_pairs_df[mask]
        else:
            sub = candidate_pairs_df

        uf = UnionFind(len(sample_ids))
        for row in sub.itertuples(index=False):
            uf.union(sid_to_pos[row.sample_id_1], sid_to_pos[row.sample_id_2])

        multi_comps = [c for c in uf.components().values() if len(c) > 1]
        largest_comp = max((len(c) for c in multi_comps), default=1)
        results.append(
            {
                "preset": preset_name,
                "max_phash_dist": p_thresh,
                "max_dhash_dist": d_thresh,
                "total_pairs": int(len(sub)),
                "same_class_pairs": int(sub["same_class"].sum()) if len(sub) > 0 else 0,
                "cross_class_pairs": int((~sub["same_class"]).sum()) if len(sub) > 0 else 0,
                "near_dup_clusters_count": len(multi_comps),
                "largest_near_dup_cluster_size": int(largest_comp),
            }
        )
    return results


def build_unified_groups(
    df: pd.DataFrame,
    accepted_pairs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct deterministic unified_group_id across retained samples via union-find."""
    out = df.copy()
    out["unified_group_id"] = ""
    out["unified_group_origin"] = ""

    retained_mask = out["inclusion_status"] == "included"
    retained_indices = out.index[retained_mask].tolist()
    n = len(retained_indices)
    sid_to_pos = {str(out.at[df_idx, "sample_id"]): pos for pos, df_idx in enumerate(retained_indices)}

    uf = UnionFind(n)

    # 1. Link verified physical leaf / filename groups
    leaf_first_pos: dict[str, int] = {}
    for pos, df_idx in enumerate(retained_indices):
        lg = str(out.at[df_idx, "leaf_group_id"])
        if lg:
            if lg in leaf_first_pos:
                uf.union(pos, leaf_first_pos[lg])
            else:
                leaf_first_pos[lg] = pos

    # 2. Link accepted high-confidence near-duplicate pairs
    accepted_edges_count = 0
    cross_class_accepted_edges = 0
    for row in accepted_pairs_df.itertuples(index=False):
        p1 = sid_to_pos.get(str(row.sample_id_1))
        p2 = sid_to_pos.get(str(row.sample_id_2))
        if p1 is not None and p2 is not None:
            uf.union(p1, p2)
            accepted_edges_count += 1
            if not bool(row.same_class):
                cross_class_accepted_edges += 1

    # Order components deterministically by smallest sample_id
    comps = sorted(
        uf.components().values(),
        key=lambda comp: min(str(out.at[retained_indices[p], "sample_id"]) for p in comp),
    )

    # Precompute which retained samples participate in accepted near-dup pairs
    near_dup_sids: set[str] = set()
    if len(accepted_pairs_df) > 0:
        near_dup_sids.update(accepted_pairs_df["sample_id_1"].astype(str).tolist())
        near_dup_sids.update(accepted_pairs_df["sample_id_2"].astype(str).tolist())

    origin_group_counts: Counter[str] = Counter()
    origin_sample_counts: Counter[str] = Counter()
    group_sizes: list[tuple[str, int, str, list[str]]] = []
    cross_class_unified_groups: list[dict[str, Any]] = []

    for group_num, comp in enumerate(comps, start=1):
        ug_id = f"UG_{group_num:05d}"
        df_indices = [retained_indices[p] for p in comp]
        has_leaf = any(bool(str(out.at[i, "leaf_group_id"])) for i in df_indices)
        has_near_dup = any(str(out.at[i, "sample_id"]) in near_dup_sids for i in df_indices)

        if has_leaf and has_near_dup:
            origin = "mixed_leaf_and_duplicate"
        elif has_leaf:
            origin = "verified_leaf_group"
        elif has_near_dup:
            origin = "duplicate_derived_group"
        else:
            origin = "unresolved_singleton"

        origin_group_counts[origin] += 1
        origin_sample_counts[origin] += len(df_indices)

        classes_present = sorted({str(out.at[i, "original_class_dir"]) for i in df_indices})
        if len(classes_present) > 1:
            cross_class_unified_groups.append(
                {
                    "unified_group_id": ug_id,
                    "size": len(df_indices),
                    "origin": origin,
                    "classes": classes_present,
                    "sample_ids": [str(out.at[i, "sample_id"]) for i in df_indices],
                }
            )

        group_sizes.append((ug_id, len(df_indices), origin, classes_present))
        for i in df_indices:
            out.at[i, "unified_group_id"] = ug_id
            out.at[i, "unified_group_origin"] = origin

    top_groups = sorted(group_sizes, key=lambda x: (-x[1], x[0]))[:15]
    distinct_verified_leaf_groups = int(
        out.loc[retained_mask & (out["leaf_group_id"] != ""), "leaf_group_id"].nunique()
    )

    summary = {
        "retained_images_count": n,
        "final_unified_groups_count": len(comps),
        "distinct_verified_leaf_groups_retained": distinct_verified_leaf_groups,
        "accepted_near_duplicate_edges": accepted_edges_count,
        "cross_class_accepted_near_duplicate_edges": cross_class_accepted_edges,
        "group_counts_by_origin": dict(origin_group_counts),
        "sample_counts_by_origin": dict(origin_sample_counts),
        "largest_unified_group_size": top_groups[0][1] if top_groups else 0,
        "top_15_largest_groups": [
            {"unified_group_id": g[0], "size": g[1], "origin": g[2], "classes": g[3]}
            for g in top_groups
        ],
        "cross_class_unified_groups_count": len(cross_class_unified_groups),
        "cross_class_unified_groups": cross_class_unified_groups,
    }
    return out, summary


def assign_stratified_group_splits(
    retained_df: pd.DataFrame,
    split_ratios: dict[str, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Deterministically assign every unified_group_id to train/val/test optimizing class balance."""
    if not np.isclose(sum(split_ratios.values()), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {split_ratios}")

    df = retained_df.copy()
    splits = list(split_ratios.keys())
    classes = sorted(df["class_index"].unique().tolist())
    class_to_pos = {c: idx for idx, c in enumerate(classes)}
    num_classes = len(classes)

    total_n = len(df)
    class_totals = np.zeros(num_classes, dtype=np.float64)
    for c, pos in class_to_pos.items():
        class_totals[pos] = float((df["class_index"] == c).sum())

    target_counts = {
        s: class_totals * float(split_ratios[s]) for s in splits
    }
    target_totals = {s: float(total_n) * float(split_ratios[s]) for s in splits}

    # Build group descriptors
    rng = np.random.default_rng(seed)
    group_rows: list[tuple[int, int, float, str, np.ndarray, int]] = []
    for ug_id, grp in df.groupby("unified_group_id", sort=True):
        vec = np.zeros(num_classes, dtype=np.float64)
        min_cls_total = total_n
        for c_val, cnt in grp["class_index"].value_counts().items():
            pos = class_to_pos[int(c_val)]
            vec[pos] = float(cnt)
            if class_totals[pos] < min_cls_total:
                min_cls_total = int(class_totals[pos])
        grp_size = len(grp)
        tie = float(rng.random())
        # Place rarer-class groups and multi-image groups first for tightest balance
        group_rows.append((min_cls_total, -grp_size, tie, str(ug_id), vec, grp_size))

    group_rows.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    current_counts = {s: np.zeros(num_classes, dtype=np.float64) for s in splits}
    current_totals = {s: 0.0 for s in splits}
    ug_to_split: dict[str, str] = {}

    safe_class_denom = np.maximum(class_totals, 1.0)

    def objective(counts_map: dict[str, np.ndarray], totals_map: dict[str, float]) -> float:
        score = 0.0
        for s in splits:
            # Chi-square normalized per-class & overall split deviation (preserves 70/15/15 balance)
            cls_diff_sq = np.square(counts_map[s] - target_counts[s]) / np.maximum(target_counts[s], 1.0)
            score += float(np.sum(cls_diff_sq * (1.0 + total_n / safe_class_denom * 0.05)))
            tot_diff_sq = ((totals_map[s] - target_totals[s]) ** 2) / max(target_totals[s], 1.0)
            score += 2.0 * float(tot_diff_sq)
        return score

    for _, _, _, ug_id, vec, grp_size in group_rows:
        best_split = splits[0]
        best_cost = float("inf")
        active_pos = np.where(vec > 0)[0]

        for s in splits:
            # Strong preference to avoid leaving any split with 0 samples for a class
            missing_bonus = 0.0
            for pos in active_pos:
                if current_counts[s][pos] == 0 and target_counts[s][pos] >= 1.0:
                    missing_bonus -= 100.0

            current_counts[s] += vec
            current_totals[s] += grp_size
            cost = objective(current_counts, current_totals) + missing_bonus
            current_counts[s] -= vec
            current_totals[s] -= grp_size

            if cost < best_cost:
                best_cost = cost
                best_split = s

        current_counts[best_split] += vec
        current_totals[best_split] += grp_size
        ug_to_split[ug_id] = best_split

    df["split"] = df["unified_group_id"].map(ug_to_split)
    return df


def verify_split_integrity(
    full_manifest_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    accepted_pairs_df: pd.DataFrame,
    all_candidate_pairs_df: pd.DataFrame | None = None,
    expected_num_classes: int = EXPECTED_NUM_CLASSES,
) -> dict[str, Any]:
    """Run exhaustive zero-leakage and count-reconciliation checks across splits."""
    split_dfs = {"train": train_df, "val": val_df, "test": test_df}
    retained_df = full_manifest_df[full_manifest_df["inclusion_status"] == "included"]
    excluded_df = full_manifest_df[full_manifest_df["inclusion_status"] != "included"]
    excluded_sids = set(excluded_df["sample_id"].astype(str))

    def _pairwise_overlap(col: str, ignore_empty: bool = False) -> dict[str, int]:
        sets: dict[str, set[str]] = {}
        for name, sdf in split_dfs.items():
            vals = set(sdf[col].astype(str))
            if ignore_empty:
                vals.discard("")
            sets[name] = vals
        return {
            "train_val": len(sets["train"] & sets["val"]),
            "train_test": len(sets["train"] & sets["test"]),
            "val_test": len(sets["val"] & sets["test"]),
        }

    sample_id_overlaps = _pairwise_overlap("sample_id")
    rel_path_overlaps = _pairwise_overlap("relative_path")
    file_sha_overlaps = _pairwise_overlap("file_sha256", ignore_empty=True)
    pixel_hash_overlaps = _pairwise_overlap("pixel_hash", ignore_empty=True)
    leaf_group_overlaps = _pairwise_overlap("leaf_group_id", ignore_empty=True)
    unified_group_overlaps = _pairwise_overlap("unified_group_id")

    sid_to_split: dict[str, str] = {}
    for split_name, sdf in split_dfs.items():
        for sid in sdf["sample_id"].astype(str):
            sid_to_split[sid] = split_name

    # Accepted near-duplicate pairs crossing splits
    accepted_cross_split = 0
    for row in accepted_pairs_df.itertuples(index=False):
        s1 = sid_to_split.get(str(row.sample_id_1))
        s2 = sid_to_split.get(str(row.sample_id_2))
        if s1 is not None and s2 is not None and s1 != s2:
            accepted_cross_split += 1

    # Ambiguous candidate pairs crossing splits (audit-only telemetry)
    ambiguous_cross_split_phash_le6 = 0
    ambiguous_cross_split_phash_le8 = 0
    if all_candidate_pairs_df is not None and len(all_candidate_pairs_df) > 0:
        for row in all_candidate_pairs_df.itertuples(index=False):
            s1 = sid_to_split.get(str(row.sample_id_1))
            s2 = sid_to_split.get(str(row.sample_id_2))
            if s1 is not None and s2 is not None and s1 != s2:
                if int(row.phash_dist) <= 6:
                    ambiguous_cross_split_phash_le6 += 1
                if int(row.phash_dist) <= 8:
                    ambiguous_cross_split_phash_le8 += 1

    # Class coverage & excluded sample presence
    classes_per_split = {name: int(sdf["class_index"].nunique()) for name, sdf in split_dfs.items()}
    excluded_in_splits = {
        name: len(set(sdf["sample_id"].astype(str)) & excluded_sids)
        for name, sdf in split_dfs.items()
    }

    combined_sids = (
        list(train_df["sample_id"].astype(str))
        + list(val_df["sample_id"].astype(str))
        + list(test_df["sample_id"].astype(str))
    )
    retained_sids = set(retained_df["sample_id"].astype(str))
    exact_reconciliation = (
        len(combined_sids) == len(retained_df)
        and set(combined_sids) == retained_sids
    )

    checks = {
        "sample_id_overlaps": sample_id_overlaps,
        "relative_path_overlaps": rel_path_overlaps,
        "file_sha256_overlaps": file_sha_overlaps,
        "pixel_hash_overlaps": pixel_hash_overlaps,
        "verified_leaf_group_overlaps": leaf_group_overlaps,
        "unified_group_overlaps": unified_group_overlaps,
        "accepted_near_duplicate_cross_split_edges": accepted_cross_split,
        "classes_per_split": classes_per_split,
        "excluded_samples_in_splits": excluded_in_splits,
        "exact_count_reconciliation": exact_reconciliation,
        "ambiguous_candidates_cross_split_phash_le6": ambiguous_cross_split_phash_le6,
        "ambiguous_candidates_cross_split_phash_le8": ambiguous_cross_split_phash_le8,
    }

    all_passed = (
        all(v == 0 for v in sample_id_overlaps.values())
        and all(v == 0 for v in rel_path_overlaps.values())
        and all(v == 0 for v in file_sha_overlaps.values())
        and all(v == 0 for v in pixel_hash_overlaps.values())
        and all(v == 0 for v in leaf_group_overlaps.values())
        and all(v == 0 for v in unified_group_overlaps.values())
        and accepted_cross_split == 0
        and all(c == expected_num_classes for c in classes_per_split.values())
        and all(v == 0 for v in excluded_in_splits.values())
        and exact_reconciliation
    )

    checks["all_hard_checks_passed"] = all_passed
    if not all_passed:
        raise AssertionError(f"Split integrity verification failed: {json.dumps(checks, indent=2)}")
    return checks


def compute_train_class_weights(
    train_df: pd.DataFrame,
    class_mapping_records: list[dict[str, Any]],
    train_manifest_sha256: str = "",
) -> dict[str, Any]:
    """Compute balanced inverse-frequency class weights exclusively from training split."""
    n_train = int(len(train_df))
    k_classes = len(class_mapping_records)
    counts_by_idx = train_df["class_index"].value_counts().to_dict()

    weights_list: list[dict[str, Any]] = []
    majority_idx = -1
    majority_count = -1

    for rec in sorted(class_mapping_records, key=lambda r: int(r["class_index"])):
        c_idx = int(rec["class_index"])
        c_count = int(counts_by_idx.get(c_idx, 0))
        if c_count <= 0:
            raise ValueError(f"Training split has 0 samples for class_index={c_idx}")
        weight = n_train / (k_classes * c_count)
        weights_list.append(
            {
                "class_index": c_idx,
                "raw_dir_name": rec["raw_dir_name"],
                "canonical_label_en": rec["canonical_label_en"],
                "display_label_vi": rec["display_label_vi"],
                "train_count": c_count,
                "class_weight": round(float(weight), 6),
            }
        )
        if c_count > majority_count:
            majority_count = c_count
            majority_idx = c_idx

    majority_rec = next(r for r in weights_list if r["class_index"] == majority_idx)
    return {
        "formula": "weight_c = N_train / (K * N_train_c)",
        "n_train": n_train,
        "num_classes": k_classes,
        "train_manifest_sha256": train_manifest_sha256,
        "majority_class_baseline": {
            "class_index": majority_rec["class_index"],
            "raw_dir_name": majority_rec["raw_dir_name"],
            "canonical_label_en": majority_rec["canonical_label_en"],
            "display_label_vi": majority_rec["display_label_vi"],
            "train_count": majority_rec["train_count"],
            "train_prior_accuracy": round(majority_rec["train_count"] / n_train, 6),
        },
        "weights": weights_list,
    }


def compute_train_rgb_stats(
    train_df: pd.DataFrame,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Compute exact per-channel RGB mean and std across the training split only."""
    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for rel_path in train_df["relative_path"].astype(str):
        img_path = project_root / rel_path
        with Image.open(img_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
        h, w, _ = arr.shape
        total_pixels += h * w
        pixel_sum += arr.sum(axis=(0, 1))
        pixel_sq_sum += np.square(arr).sum(axis=(0, 1))

    mean = pixel_sum / total_pixels
    var = (pixel_sq_sum / total_pixels) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-12))

    return {
        "computed_on_split": "train_only",
        "num_train_images": int(len(train_df)),
        "total_pixels_per_channel": int(total_pixels),
        "rgb_mean": [round(float(x), 6) for x in mean],
        "rgb_std": [round(float(x), 6) for x in std],
    }
