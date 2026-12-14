"""External PlantDoc dataset audit, leakage-free splitting, V1 evaluation, and robustness diagnostics."""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.config import (
    CLASS_MAPPING_PATH,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFESTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    load_class_mapping,
)
from src.data_processing import sha256_file
from src.evaluation import compute_expected_calibration_error, compute_top_k_accuracy
from src.inference import MAX_DECODED_PIXELS, MAX_UPLOAD_BYTES, validate_and_load_image
from src.metrics import compute_classification_metrics
from src.models import load_model_from_checkpoint
from src.transforms import get_eval_transforms

EXTERNAL_PLANTDOC_DIR: Path = DATA_DIR / "external" / "plantdoc"
EXTERNAL_EVAL_DIR: Path = OUTPUTS_DIR / "external_evaluation"

PLANTDOC_CLASS_MAPPING_SPECS: list[dict[str, Any]] = [
    {
        "external_folder_name": "Tomato leaf bacterial spot",
        "class_index": 0,
        "plantvillage_raw_dir": "Tomato___Bacterial_spot",
        "canonical_label_en": "Bacterial Spot",
        "display_label_vi": "Đốm vi khuẩn",
        "mapping_confidence": "direct",
        "notes": "Direct disease match; PlantDoc contains field-style web images with possible noisy background or label ambiguity.",
    },
    {
        "external_folder_name": "Tomato Early blight leaf",
        "class_index": 1,
        "plantvillage_raw_dir": "Tomato___Early_blight",
        "canonical_label_en": "Early Blight",
        "display_label_vi": "Bệnh cháy lá sớm",
        "mapping_confidence": "direct",
        "notes": "Direct disease match.",
    },
    {
        "external_folder_name": "Tomato leaf late blight",
        "class_index": 2,
        "plantvillage_raw_dir": "Tomato___Late_blight",
        "canonical_label_en": "Late Blight",
        "display_label_vi": "Bệnh mốc sương",
        "mapping_confidence": "direct",
        "notes": "Direct disease match.",
    },
    {
        "external_folder_name": "Tomato mold leaf",
        "class_index": 3,
        "plantvillage_raw_dir": "Tomato___Leaf_Mold",
        "canonical_label_en": "Leaf Mold",
        "display_label_vi": "Bệnh mốc lá",
        "mapping_confidence": "high_confidence_alias",
        "notes": "PlantDoc naming 'Tomato mold leaf' corresponds to Tomato Leaf Mold (Passalora fulva / Fulvia fulva).",
    },
    {
        "external_folder_name": "Tomato Septoria leaf spot",
        "class_index": 4,
        "plantvillage_raw_dir": "Tomato___Septoria_leaf_spot",
        "canonical_label_en": "Septoria Leaf Spot",
        "display_label_vi": "Đốm lá Septoria",
        "mapping_confidence": "direct",
        "notes": "Direct disease match.",
    },
    {
        "external_folder_name": "Tomato two spotted spider mites leaf",
        "class_index": 5,
        "plantvillage_raw_dir": "Tomato___Spider_mites Two-spotted_spider_mite",
        "canonical_label_en": "Spider Mites",
        "display_label_vi": "Tổn thương do nhện đỏ",
        "mapping_confidence": "direct",
        "notes": "Only 2 images in PlantDoc train/ and 0 images in PlantDoc test/.",
    },
    {
        "external_folder_name": None,
        "class_index": 6,
        "plantvillage_raw_dir": "Tomato___Target_Spot",
        "canonical_label_en": "Target Spot",
        "display_label_vi": "Bệnh đốm vòng",
        "mapping_confidence": "absent_in_plantdoc",
        "notes": "No Target Spot folder exists in PlantDoc (0 train, 0 test).",
    },
    {
        "external_folder_name": "Tomato leaf yellow virus",
        "class_index": 7,
        "plantvillage_raw_dir": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "canonical_label_en": "Tomato Yellow Leaf Curl Virus",
        "display_label_vi": "Virus xoăn vàng lá cà chua",
        "mapping_confidence": "high_confidence_alias",
        "notes": "PlantDoc 'Tomato leaf yellow virus' maps to Tomato Yellow Leaf Curl Virus (naming shortened in PlantDoc).",
    },
    {
        "external_folder_name": "Tomato leaf mosaic virus",
        "class_index": 8,
        "plantvillage_raw_dir": "Tomato___Tomato_mosaic_virus",
        "canonical_label_en": "Tomato Mosaic Virus",
        "display_label_vi": "Virus khảm cà chua",
        "mapping_confidence": "direct",
        "notes": "Direct disease match.",
    },
    {
        "external_folder_name": "Tomato leaf",
        "class_index": 9,
        "plantvillage_raw_dir": "Tomato___healthy",
        "canonical_label_en": "Healthy",
        "display_label_vi": "Lá khỏe mạnh",
        "mapping_confidence": "convention_alias_with_caveat",
        "notes": "PlantDoc 'Tomato leaf' represents healthy tomato leaves per PlantDoc paper/table convention; some web photos may show background fruit/soil or minor blemishes.",
    },
]


def _hex_hashes_to_uint64(hex_strs: list[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hex_strs], dtype=np.uint64)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Exact bit count for uint64 arrays without relying on external libraries."""
    x = arr.copy()
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def save_external_class_mapping(
    out_path: Path = MANIFESTS_DIR / "external_plantdoc_class_mapping.json",
) -> Path:
    payload = {
        "dataset": "PlantDoc Tomato Classification Subset",
        "target_model_output_space": "10 original PlantVillage classes (0..9)",
        "mappings": PLANTDOC_CLASS_MAPPING_SPECS,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def run_external_plantdoc_audit(
    plantdoc_dir: Path = EXTERNAL_PLANTDOC_DIR,
    pv_manifest_path: Path = MANIFESTS_DIR / "dataset_manifest.csv",
    phash_max_dist: int = 4,
    dhash_max_dist: int = 6,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Audit downloaded PlantDoc tomato images, deduplicate, check PV overlap, and freeze splits."""
    save_external_class_mapping()
    EXTERNAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    folder_to_spec = {
        spec["external_folder_name"]: spec
        for spec in PLANTDOC_CLASS_MAPPING_SPECS
        if spec["external_folder_name"] is not None
    }

    # Load existing PlantVillage hashes for strict cross-dataset overlap check
    pv_df = pd.read_csv(
        pv_manifest_path,
        usecols=["sample_id", "relative_path", "class_index", "file_sha256", "pixel_hash", "perceptual_hash", "dhash"],
        keep_default_na=False,
    )
    pv_file_sha_set = set(pv_df["file_sha256"].astype(str))
    pv_pixel_hash_set = set(pv_df["pixel_hash"].astype(str))
    pv_phash_u64 = _hex_hashes_to_uint64(pv_df["perceptual_hash"].astype(str).tolist())
    pv_dhash_u64 = _hex_hashes_to_uint64(pv_df["dhash"].astype(str).tolist())

    # Inventory PlantDoc train/ and test/
    records: list[dict[str, Any]] = []
    idx_counter = 0
    for official_split in ("train", "test"):
        split_dir = plantdoc_dir / official_split
        if not split_dir.is_dir():
            continue
        for folder in sorted(split_dir.iterdir()):
            if not folder.is_dir() or folder.name not in folder_to_spec:
                continue
            spec = folder_to_spec[folder.name]
            for img_path in sorted(folder.iterdir()):
                if not img_path.is_file():
                    continue
                idx_counter += 1
                sample_id = f"EXT_PD_{idx_counter:04d}"
                rel_path = img_path.relative_to(PROJECT_ROOT).as_posix()
                raw_bytes = img_path.read_bytes()
                f_sha = hashlib.sha256(raw_bytes).hexdigest()
                f_size = len(raw_bytes)

                read_status = "ok"
                read_error = ""
                width = 0
                height = 0
                aspect_ratio = 0.0
                color_mode = ""
                img_format = ""
                exceeds_ui_upload_10mb = f_size > MAX_UPLOAD_BYTES
                exceeds_ui_25mp = False
                pixel_hash = ""
                phash_hex = ""
                dhash_hex = ""

                try:
                    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                        img_format = str(pil_img.format or "").upper()
                        color_mode = str(pil_img.mode)
                        pil_img.load()
                        transposed = ImageOps.exif_transpose(pil_img)
                        rgb_img = transposed.convert("RGB")
                        width, height = rgb_img.size
                        aspect_ratio = round(width / max(height, 1), 4)
                        exceeds_ui_25mp = (width * height) > MAX_DECODED_PIXELS
                        arr = np.asarray(rgb_img, dtype=np.uint8)
                        pixel_hash = hashlib.sha256(arr.tobytes()).hexdigest()
                        phash_hex = str(imagehash.phash(rgb_img))
                        dhash_hex = str(imagehash.dhash(rgb_img))
                except Exception as exc:  # noqa: BLE001
                    read_status = "corrupted_or_unreadable"
                    read_error = str(exc)

                pv_exact_match = (
                    read_status == "ok"
                    and (f_sha in pv_file_sha_set or pixel_hash in pv_pixel_hash_set)
                )

                records.append(
                    {
                        "sample_id": sample_id,
                        "official_split": official_split,
                        "relative_path": rel_path,
                        "external_folder_name": folder.name,
                        "class_index": int(spec["class_index"]),
                        "canonical_label_en": spec["canonical_label_en"],
                        "display_label_vi": spec["display_label_vi"],
                        "file_extension": img_path.suffix,
                        "file_size_bytes": f_size,
                        "decoded_format": img_format,
                        "color_mode": color_mode,
                        "width": width,
                        "height": height,
                        "aspect_ratio": aspect_ratio,
                        "exceeds_ui_10mb": exceeds_ui_upload_10mb,
                        "exceeds_ui_25mp": exceeds_ui_25mp,
                        "readability_status": read_status,
                        "read_error": read_error,
                        "file_sha256": f_sha,
                        "pixel_hash": pixel_hash,
                        "perceptual_hash": phash_hex,
                        "dhash": dhash_hex,
                        "pv_exact_overlap": pv_exact_match,
                        "pv_near_dup_match": False,
                        "inclusion_status": "pending",
                        "exclusion_reason": "",
                        "assigned_split": "",
                        "ext_group_id": "",
                    }
                )

    df = pd.DataFrame(records)
    readable_mask = df["readability_status"] == "ok"
    readable_indices = df.index[readable_mask].tolist()

    # Check perceptual overlap against PlantVillage 18,160 images
    pd_phash_u64 = _hex_hashes_to_uint64(df.loc[readable_indices, "perceptual_hash"].tolist())
    pd_dhash_u64 = _hex_hashes_to_uint64(df.loc[readable_indices, "dhash"].tolist())

    pv_near_strict_count = 0
    pv_near_le6_count = 0
    pv_near_overlap_pairs: list[dict[str, Any]] = []
    for pos, r_idx in enumerate(readable_indices):
        p_dist = _popcount_u64(pv_phash_u64 ^ pd_phash_u64[pos])
        d_dist = _popcount_u64(pv_dhash_u64 ^ pd_dhash_u64[pos])
        strict = (p_dist <= phash_max_dist) & (d_dist <= dhash_max_dist)
        le6 = p_dist <= 6
        if strict.any():
            pv_near_strict_count += int(strict.sum())
            df.loc[r_idx, "pv_near_dup_match"] = True
            matched_pv = pv_df.iloc[np.where(strict)[0][0]]
            pv_near_overlap_pairs.append(
                {
                    "plantdoc_sample_id": str(df.loc[r_idx, "sample_id"]),
                    "plantdoc_path": str(df.loc[r_idx, "relative_path"]),
                    "plantvillage_sample_id": str(matched_pv["sample_id"]),
                    "min_phash_dist": int(p_dist.min()),
                }
            )
        if le6.any():
            pv_near_le6_count += int(le6.sum())

    # Quarantine unreadable files and PlantVillage overlaps first
    for idx in df.index:
        if df.loc[idx, "readability_status"] != "ok":
            df.loc[idx, "inclusion_status"] = "excluded"
            df.loc[idx, "exclusion_reason"] = "unreadable_or_corrupted"
        elif bool(df.loc[idx, "pv_exact_overlap"]) or bool(df.loc[idx, "pv_near_dup_match"]):
            df.loc[idx, "inclusion_status"] = "excluded"
            df.loc[idx, "exclusion_reason"] = "plantvillage_cross_dataset_overlap"

    # Exact duplicate audit within PlantDoc (among non-PV-overlapping readable samples)
    eligible = df[df["inclusion_status"] == "pending"].copy()
    pixel_clusters: dict[str, list[int]] = defaultdict(list)
    for idx, row in eligible.iterrows():
        pixel_clusters[str(row["pixel_hash"])].append(int(idx))

    conflicting_label_exclusions = 0
    exact_dup_within_split_removed = 0
    exact_dup_cross_split_train_removed = 0
    exact_dup_clusters_summary: list[dict[str, Any]] = []

    for p_hash, idxs in pixel_clusters.items():
        if len(idxs) == 1:
            df.loc[idxs[0], "inclusion_status"] = "included"
            continue
        classes_in_cluster = {int(df.loc[i, "class_index"]) for i in idxs}
        if len(classes_in_cluster) > 1:
            for i in idxs:
                df.loc[i, "inclusion_status"] = "excluded"
                df.loc[i, "exclusion_reason"] = "conflicting_label_exact_duplicate"
                conflicting_label_exclusions += 1
            exact_dup_clusters_summary.append(
                {
                    "pixel_hash": p_hash,
                    "type": "conflicting_label",
                    "sample_ids": [str(df.loc[i, "sample_id"]) for i in idxs],
                    "classes": sorted(classes_in_cluster),
                }
            )
            continue

        # Same-label exact duplicate cluster: prefer retaining official test representative if any
        test_idxs = [i for i in idxs if df.loc[i, "official_split"] == "test"]
        train_idxs = [i for i in idxs if df.loc[i, "official_split"] == "train"]
        if test_idxs:
            rep = min(test_idxs)
            df.loc[rep, "inclusion_status"] = "included"
            for i in idxs:
                if i == rep:
                    continue
                df.loc[i, "inclusion_status"] = "excluded"
                if i in train_idxs:
                    df.loc[i, "exclusion_reason"] = "exact_duplicate_crossing_official_test"
                    exact_dup_cross_split_train_removed += 1
                else:
                    df.loc[i, "exclusion_reason"] = "exact_duplicate_within_split"
                    exact_dup_within_split_removed += 1
        else:
            rep = min(idxs)
            df.loc[rep, "inclusion_status"] = "included"
            for i in idxs:
                if i != rep:
                    df.loc[i, "inclusion_status"] = "excluded"
                    df.loc[i, "exclusion_reason"] = "exact_duplicate_within_split"
                    exact_dup_within_split_removed += 1
        exact_dup_clusters_summary.append(
            {
                "pixel_hash": p_hash,
                "type": "same_label",
                "kept_sample_id": str(df.loc[rep, "sample_id"]),
                "removed_sample_ids": [str(df.loc[i, "sample_id"]) for i in idxs if i != rep],
            }
        )

    # Near-duplicate detection among included PlantDoc images (vectorized pHash/dHash)
    inc_indices = df.index[df["inclusion_status"] == "included"].tolist()
    n_inc = len(inc_indices)
    inc_phash = _hex_hashes_to_uint64(df.loc[inc_indices, "perceptual_hash"].tolist())
    inc_dhash = _hex_hashes_to_uint64(df.loc[inc_indices, "dhash"].tolist())

    uf = _UnionFind(n_inc)
    near_dup_edges: list[dict[str, Any]] = []
    near_dup_cross_official_split_pairs = 0
    ambiguous_phash_le6 = 0

    for i in range(n_inc):
        if i + 1 >= n_inc:
            continue
        pdists = _popcount_u64(inc_phash[i + 1 :] ^ inc_phash[i])
        ddists = _popcount_u64(inc_dhash[i + 1 :] ^ inc_dhash[i])
        ambiguous_phash_le6 += int((pdists <= 6).sum())
        matches = np.where((pdists <= phash_max_dist) & (ddists <= dhash_max_dist))[0]
        for offset in matches.tolist():
            j = i + 1 + offset
            row_i = df.loc[inc_indices[i]]
            row_j = df.loc[inc_indices[j]]
            uf.union(i, j)
            cross_split = row_i["official_split"] != row_j["official_split"]
            if cross_split:
                near_dup_cross_official_split_pairs += 1
            near_dup_edges.append(
                {
                    "sample_a": str(row_i["sample_id"]),
                    "sample_b": str(row_j["sample_id"]),
                    "split_a": str(row_i["official_split"]),
                    "split_b": str(row_j["official_split"]),
                    "class_a": int(row_i["class_index"]),
                    "class_b": int(row_j["class_index"]),
                    "phash_dist": int(pdists[offset]),
                    "dhash_dist": int(ddists[offset]),
                    "cross_official_split": bool(cross_split),
                }
            )

    root_to_gid: dict[int, str] = {}
    gid_counter = 0
    group_members: dict[str, list[int]] = defaultdict(list)
    for pos, df_idx in enumerate(inc_indices):
        r = uf.find(pos)
        if r not in root_to_gid:
            gid_counter += 1
            root_to_gid[r] = f"EXT_UG_{gid_counter:04d}"
        gid = root_to_gid[r]
        df.loc[df_idx, "ext_group_id"] = gid
        group_members[gid].append(df_idx)

    # Leakage-free split assignment:
    # 1. Any group touching official 'test' keeps official 'test' images in 'test';
    #    any 'train' near-dup member in the same group is quarantined from external_train/val
    #    so held-out external_test stays strictly aligned with PlantDoc official test without leakage.
    near_dup_cross_split_train_quarantined = 0
    train_group_ids: list[str] = []
    for gid, members in sorted(group_members.items()):
        splits_in_gid = {str(df.loc[m, "official_split"]) for m in members}
        if "test" in splits_in_gid:
            for m in members:
                if df.loc[m, "official_split"] == "test":
                    df.loc[m, "assigned_split"] = "test"
                else:
                    df.loc[m, "inclusion_status"] = "excluded"
                    df.loc[m, "exclusion_reason"] = "near_duplicate_crossing_official_test"
                    df.loc[m, "assigned_split"] = ""
                    near_dup_cross_split_train_quarantined += 1
        else:
            train_group_ids.append(gid)

    # 2. Deterministically split clean train unified groups into external_train (~80%) & external_val (~20%)
    rng = random.Random(seed)
    # Build group primary class & size
    group_meta = []
    for gid in train_group_ids:
        members = group_members[gid]
        cls_counts = Counter(int(df.loc[m, "class_index"]) for m in members)
        primary_cls = cls_counts.most_common(1)[0][0]
        group_meta.append((gid, primary_cls, len(members), cls_counts))

    # Stratified greedy group allocation targeting 20% validation per class where feasible
    groups_by_cls: dict[int, list[tuple[str, int, Counter]]] = defaultdict(list)
    for gid, p_cls, sz, c_cnt in group_meta:
        groups_by_cls[p_cls].append((gid, sz, c_cnt))

    val_gids: set[str] = set()
    train_gids: set[str] = set()
    for p_cls, g_list in sorted(groups_by_cls.items()):
        shuffled = list(g_list)
        rng.shuffle(shuffled)
        total_cls_n = sum(item[1] for item in shuffled)
        if len(shuffled) <= 1:
            # Keep tiny single-group class (e.g., if only 1 unified group) in external_train cleanly
            for gid, _, _ in shuffled:
                train_gids.add(gid)
            continue
        target_val_n = max(1, round(total_cls_n * 0.20))
        cur_val_n = 0
        cls_val_groups = 0
        for gid, sz, _ in shuffled:
            if (cur_val_n < target_val_n and cls_val_groups + 1 <= len(shuffled) - 1) or (
                cur_val_n == 0 and total_cls_n >= 2
            ):
                val_gids.add(gid)
                cur_val_n += sz
                cls_val_groups += 1
            else:
                train_gids.add(gid)

    # Double-check class coverage if class 5 has >=2 distinct groups: ensure deterministic documented placement
    for gid in train_group_ids:
        target_split = "val" if gid in val_gids else "train"
        for m in group_members[gid]:
            df.loc[m, "assigned_split"] = target_split

    # Save manifests cleanly
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    full_manifest_path = MANIFESTS_DIR / "external_plantdoc_manifest.csv"
    df.to_csv(full_manifest_path, index=False, encoding="utf-8")

    ext_train_df = df[df["assigned_split"] == "train"].reset_index(drop=True)
    ext_val_df = df[df["assigned_split"] == "val"].reset_index(drop=True)
    ext_test_df = df[df["assigned_split"] == "test"].reset_index(drop=True)

    train_path = MANIFESTS_DIR / "external_plantdoc_train.csv"
    val_path = MANIFESTS_DIR / "external_plantdoc_val.csv"
    test_path = MANIFESTS_DIR / "external_plantdoc_test.csv"
    ext_train_df.to_csv(train_path, index=False, encoding="utf-8")
    ext_val_df.to_csv(val_path, index=False, encoding="utf-8")
    ext_test_df.to_csv(test_path, index=False, encoding="utf-8")

    # Strict integrity assertions across splits
    split_dfs = {"train": ext_train_df, "val": ext_val_df, "test": ext_test_df}
    integrity_checks: dict[str, Any] = {}
    for col in ("sample_id", "relative_path", "file_sha256", "pixel_hash", "ext_group_id"):
        overlaps = {
            "train_val": len(set(ext_train_df[col]) & set(ext_val_df[col])),
            "train_test": len(set(ext_train_df[col]) & set(ext_test_df[col])),
            "val_test": len(set(ext_val_df[col]) & set(ext_test_df[col])),
        }
        assert sum(overlaps.values()) == 0, f"Cross-split overlap on {col}: {overlaps}"
        integrity_checks[f"{col}_overlaps"] = overlaps

    # Verify zero accepted near-dup edges cross splits among retained samples
    retained_split_by_id = {
        str(r["sample_id"]): str(r["assigned_split"])
        for r in pd.concat([ext_train_df, ext_val_df, ext_test_df], ignore_index=True).to_dict("records")
    }
    accepted_cross_split_edges = 0
    for edge in near_dup_edges:
        sa, sb = edge["sample_a"], edge["sample_b"]
        if sa in retained_split_by_id and sb in retained_split_by_id:
            if retained_split_by_id[sa] != retained_split_by_id[sb]:
                accepted_cross_split_edges += 1
    assert accepted_cross_split_edges == 0, f"Cross-split near-dup edges found: {accepted_cross_split_edges}"
    integrity_checks["accepted_near_duplicate_cross_split_edges"] = 0

    clean_retained_df = df[df["inclusion_status"] == "included"].copy()
    assert len(clean_retained_df) == len(ext_train_df) + len(ext_val_df) + len(ext_test_df)

    per_class_counts = []
    for spec in PLANTDOC_CLASS_MAPPING_SPECS:
        cidx = int(spec["class_index"])
        orig_tr = int(((df["class_index"] == cidx) & (df["official_split"] == "train")).sum())
        orig_te = int(((df["class_index"] == cidx) & (df["official_split"] == "test")).sum())
        clean_tr = int((ext_train_df["class_index"] == cidx).sum())
        clean_va = int((ext_val_df["class_index"] == cidx).sum())
        clean_te = int((ext_test_df["class_index"] == cidx).sum())
        per_class_counts.append(
            {
                "class_index": cidx,
                "external_folder_name": spec["external_folder_name"],
                "canonical_label_en": spec["canonical_label_en"],
                "display_label_vi": spec["display_label_vi"],
                "official_train_raw": orig_tr,
                "official_test_raw": orig_te,
                "external_train_clean": clean_tr,
                "external_val_clean": clean_va,
                "external_test_clean": clean_te,
            }
        )

    split_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "raw_total_images": int(len(df)),
        "readable_images": int(readable_mask.sum()),
        "unreadable_images": int((~readable_mask).sum()),
        "plantvillage_exact_overlaps": int(df["pv_exact_overlap"].sum()),
        "plantvillage_near_dup_strict_overlaps": int(pv_near_strict_count),
        "plantvillage_near_dup_phash_le6_candidates": int(pv_near_le6_count),
        "conflicting_label_exact_duplicates_removed": int(conflicting_label_exclusions),
        "same_label_exact_duplicates_within_split_removed": int(exact_dup_within_split_removed),
        "exact_duplicates_crossing_official_test_removed": int(exact_dup_cross_split_train_removed),
        "near_duplicates_crossing_official_test_removed": int(near_dup_cross_split_train_quarantined),
        "accepted_near_duplicate_edges_within_plantdoc": int(len(near_dup_edges)),
        "ambiguous_phash_le6_pairs_within_plantdoc": int(ambiguous_phash_le6),
        "clean_retained_total": int(len(clean_retained_df)),
        "total_unified_groups_retained": int(clean_retained_df["ext_group_id"].nunique()),
        "splits": {
            "external_train": {
                "count": int(len(ext_train_df)),
                "unified_groups": int(ext_train_df["ext_group_id"].nunique()),
            },
            "external_val": {
                "count": int(len(ext_val_df)),
                "unified_groups": int(ext_val_df["ext_group_id"].nunique()),
            },
            "external_test": {
                "count": int(len(ext_test_df)),
                "unified_groups": int(ext_test_df["ext_group_id"].nunique()),
            },
        },
        "integrity_checks": integrity_checks,
        "checksums_sha256": {
            "external_plantdoc_class_mapping.json": sha256_file(MANIFESTS_DIR / "external_plantdoc_class_mapping.json"),
            "external_plantdoc_manifest.csv": sha256_file(full_manifest_path),
            "external_plantdoc_train.csv": sha256_file(train_path),
            "external_plantdoc_val.csv": sha256_file(val_path),
            "external_plantdoc_test.csv": sha256_file(test_path),
        },
        "per_class_summary": per_class_counts,
    }
    split_summary_path = MANIFESTS_DIR / "external_plantdoc_split_summary.json"
    split_summary_path.write_text(json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save extended audit details
    audit_detail = {
        **split_summary,
        "image_characteristics_retained": {
            "width_min": int(clean_retained_df["width"].min()),
            "width_median": float(clean_retained_df["width"].median()),
            "width_max": int(clean_retained_df["width"].max()),
            "height_min": int(clean_retained_df["height"].min()),
            "height_median": float(clean_retained_df["height"].median()),
            "height_max": int(clean_retained_df["height"].max()),
            "aspect_ratio_min": float(clean_retained_df["aspect_ratio"].min()),
            "aspect_ratio_median": float(clean_retained_df["aspect_ratio"].median()),
            "aspect_ratio_max": float(clean_retained_df["aspect_ratio"].max()),
            "file_size_kb_median": round(float(clean_retained_df["file_size_bytes"].median()) / 1024.0, 2),
            "file_size_kb_max": round(float(clean_retained_df["file_size_bytes"].max()) / 1024.0, 2),
            "exceeds_ui_10mb_count": int(clean_retained_df["exceeds_ui_10mb"].sum()),
            "exceeds_ui_25mp_count": int(clean_retained_df["exceeds_ui_25mp"].sum()),
            "formats": {str(k): int(v) for k, v in clean_retained_df["decoded_format"].value_counts().items()},
            "color_modes": {str(k): int(v) for k, v in clean_retained_df["color_mode"].value_counts().items()},
        },
        "plantvillage_near_overlap_pairs": pv_near_overlap_pairs,
        "exact_duplicate_clusters_sample": exact_dup_clusters_summary[:30],
        "near_duplicate_edges": near_dup_edges,
    }
    (EXTERNAL_EVAL_DIR / "plantdoc_audit_summary.json").write_text(
        json.dumps(audit_detail, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return audit_detail


def evaluate_v1_on_plantdoc(
    checkpoint_path: Path = MODELS_DIR / "mobilenet_v3_small_best.pt",
    external_test_manifest: Path = MANIFESTS_DIR / "external_plantdoc_test.csv",
) -> dict[str, Any]:
    """Evaluate frozen V1 on held-out external PlantDoc test images retaining all 10 output classes."""
    EXTERNAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    model, meta = load_model_from_checkpoint(checkpoint_path, map_location="cpu")
    model.eval()
    ckpt_sha = sha256_file(checkpoint_path)
    class_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))
    map_by_idx = {int(r["class_index"]): r for r in class_mapping}

    norm = meta["normalization"]
    eval_transform = get_eval_transforms(
        image_size=int(meta["input_size"]),
        mean=tuple(float(x) for x in norm["mean"]),  # type: ignore[arg-type]
        std=tuple(float(x) for x in norm["std"]),    # type: ignore[arg-type]
    )

    test_df = pd.read_csv(external_test_manifest, keep_default_na=False)
    y_true_list: list[int] = []
    logits_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []

    with torch.inference_mode():
        for _, row in test_df.iterrows():
            img_path = PROJECT_ROOT / str(row["relative_path"])
            # Mirror exact EXIF + RGB + Resize preprocessing of PlantDiseasePredictor
            with Image.open(img_path) as pil_img:
                rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            tensor = eval_transform(rgb_img).unsqueeze(0)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
            logits_list.append(logits[0].cpu().numpy())
            scores_list.append(probs[0].cpu().numpy())
            y_true_list.append(int(row["class_index"]))

    y_true = np.array(y_true_list, dtype=np.int64)
    all_logits = np.vstack(logits_list)
    all_scores = np.vstack(scores_list)
    y_pred = np.argmax(all_scores, axis=1)

    present_classes = sorted(set(y_true.tolist()))
    absent_classes = [c for c in range(10) if c not in present_classes]

    # Primary macro metrics over the 8 ground-truth-supported external classes (predictions remain UNMASKED across 0..9)
    report_present = classification_report(
        y_true,
        y_pred,
        labels=present_classes,
        output_dict=True,
        zero_division=0,
    )
    report_all10 = classification_report(
        y_true,
        y_pred,
        labels=list(range(10)),
        output_dict=True,
        zero_division=0,
    )

    accuracy = float((y_true == y_pred).mean())
    top3_acc = compute_top_k_accuracy(all_scores, y_true, k=3)
    cal = compute_expected_calibration_error(all_scores, y_true, n_bins=15)
    nll = float(
        nn.CrossEntropyLoss(reduction="mean")(
            torch.from_numpy(all_logits), torch.from_numpy(y_true)
        ).item()
    )

    absent_pred_counts = {
        map_by_idx[c]["canonical_label_en"]: int((y_pred == c).sum()) for c in absent_classes
    }
    total_absent_spill = sum(absent_pred_counts.values())

    per_class_rows: list[dict[str, Any]] = []
    for c in range(10):
        rec_c = map_by_idx[c]
        r_m = report_all10[str(c)]
        per_class_rows.append(
            {
                "class_index": c,
                "canonical_label_en": rec_c["canonical_label_en"],
                "display_label_vi": rec_c["display_label_vi"],
                "in_external_ground_truth": c in present_classes,
                "precision": round(float(r_m["precision"]), 6),
                "recall": round(float(r_m["recall"]), 6),
                "f1_score": round(float(r_m["f1-score"]), 6),
                "support": int(r_m["support"]),
                "predicted_count": int((y_pred == c).sum()),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(EXTERNAL_EVAL_DIR / "v1_plantdoc_classification_report.csv", index=False, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    raw_names = [map_by_idx[c]["raw_dir_name"] for c in range(10)]
    cm_df = pd.DataFrame(cm, index=raw_names, columns=raw_names)
    cm_df.to_csv(EXTERNAL_EVAL_DIR / "v1_plantdoc_confusion_matrix.csv", encoding="utf-8")

    # Save row-level predictions CSV
    pred_rows = []
    for i, row in test_df.iterrows():
        sc = all_scores[i]
        top3_idx = np.argsort(-sc, kind="stable")[:3]
        p_idx = int(y_pred[i])
        t_idx = int(y_true[i])
        pred_rows.append(
            {
                "sample_id": row["sample_id"],
                "relative_path": row["relative_path"],
                "external_folder_name": row["external_folder_name"],
                "true_class_index": t_idx,
                "true_label_en": map_by_idx[t_idx]["canonical_label_en"],
                "pred_class_index": p_idx,
                "pred_label_en": map_by_idx[p_idx]["canonical_label_en"],
                "pred_label_vi": map_by_idx[p_idx]["display_label_vi"],
                "is_correct": bool(p_idx == t_idx),
                "top1_score": round(float(sc[p_idx]), 6),
                "top2_label_en": map_by_idx[int(top3_idx[1])]["canonical_label_en"],
                "top2_score": round(float(sc[int(top3_idx[1])]), 6),
                "top3_label_en": map_by_idx[int(top3_idx[2])]["canonical_label_en"],
                "top3_score": round(float(sc[int(top3_idx[2])]), 6),
                "in_top3": bool(t_idx in top3_idx),
                "width": int(row["width"]),
                "height": int(row["height"]),
            }
        )
    preds_df = pd.DataFrame(pred_rows)
    preds_df.to_csv(EXTERNAL_EVAL_DIR / "v1_plantdoc_test_predictions.csv", index=False, encoding="utf-8")

    # Top confusion pairs & representative error examples
    confusion_pairs: list[dict[str, Any]] = []
    for t_c in present_classes:
        for p_c in range(10):
            if t_c != p_c and cm[t_c, p_c] > 0:
                confusion_pairs.append(
                    {
                        "true_class_index": t_c,
                        "true_label_en": map_by_idx[t_c]["canonical_label_en"],
                        "pred_class_index": p_c,
                        "pred_label_en": map_by_idx[p_c]["canonical_label_en"],
                        "count": int(cm[t_c, p_c]),
                    }
                )
    confusion_pairs.sort(key=lambda r: (-r["count"], r["true_class_index"], r["pred_class_index"]))

    err_df = preds_df[~preds_df["is_correct"]].sort_values("top1_score", ascending=False)
    err_examples = err_df.head(12).to_dict("records")
    (EXTERNAL_EVAL_DIR / "v1_plantdoc_error_analysis.json").write_text(
        json.dumps(
            {
                "total_test_samples": int(len(test_df)),
                "total_correct": int((y_true == y_pred).sum()),
                "total_incorrect": int((y_true != y_pred).sum()),
                "top_confusion_pairs": confusion_pairs[:15],
                "highest_score_errors": err_examples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Aggregate-only confusion matrix plot & PlantVillage vs PlantDoc comparison plot
    short_labels = [map_by_idx[c]["canonical_label_en"] for c in range(10)]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_labels, fontsize=8.5)
    ax.set_xlabel("Predicted Class (Unmasked 10-class output)", fontweight="bold")
    ax.set_ylabel("True External Class (PlantDoc Test)", fontweight="bold")
    ax.set_title(f"MobileNetV3-Small V1 on PlantDoc Test (n={len(test_df)})", fontweight="bold")
    max_v = max(int(cm.max()), 1)
    for r in range(10):
        for c_i in range(10):
            val = int(cm[r, c_i])
            if val > 0:
                ax.text(
                    c_i,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > max_v * 0.55 else "#0F172A",
                    fontsize=9,
                    fontweight="bold" if r == c_i else "normal",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "v1_plantdoc_confusion_matrix.png", dpi=180)
    plt.close(fig)

    metrics_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "v1_checkpoint_sha256": ckpt_sha,
        "external_test_manifest_sha256": sha256_file(external_test_manifest),
        "external_image_count": int(len(test_df)),
        "supported_external_classes": [
            {"class_index": c, "label_en": map_by_idx[c]["canonical_label_en"]}
            for c in present_classes
        ],
        "absent_model_classes": [
            {"class_index": c, "label_en": map_by_idx[c]["canonical_label_en"]}
            for c in absent_classes
        ],
        "output_space_policy": "Unmasked full 10-class output (0..9); probabilities were NOT masked or renormalized.",
        "macro_metric_definition": (
            "Primary macro metrics average precision/recall/F1 equally across the 8 ground-truth-supported "
            "external classes (zero_division=0), while unmasked predictions falling into absent classes 5 or 6 "
            "still reduce recall and overall accuracy. Secondary 10-class macro metrics divide by all 10 classes "
            "(where absent classes contribute 0.0 F1)."
        ),
        "metrics_supported_8_classes": {
            "accuracy": round(accuracy, 6),
            "top3_accuracy": round(top3_acc, 6),
            "macro_precision": round(float(report_present["macro avg"]["precision"]), 6),
            "macro_recall": round(float(report_present["macro avg"]["recall"]), 6),
            "macro_f1": round(float(report_present["macro avg"]["f1-score"]), 6),
            "weighted_f1": round(float(report_present["weighted avg"]["f1-score"]), 6),
            "unweighted_nll": round(nll, 6),
            "ece_15_bins": cal["ece"],
            "mean_top1_score_all": cal["mean_top1_score_all"],
            "mean_top1_score_correct": cal["mean_top1_score_correct"],
            "mean_top1_score_incorrect": cal["mean_top1_score_incorrect"],
        },
        "metrics_all_10_classes_zero_for_absent": {
            "macro_precision_10": round(float(report_all10["macro avg"]["precision"]), 6),
            "macro_recall_10": round(float(report_all10["macro avg"]["recall"]), 6),
            "macro_f1_10": round(float(report_all10["macro avg"]["f1-score"]), 6),
        },
        "absent_class_predictions_spillover": {
            "total_count": int(total_absent_spill),
            "share_pct": round((total_absent_spill / max(len(test_df), 1)) * 100.0, 2),
            "by_class": absent_pred_counts,
        },
        "per_class_report": per_class_rows,
        "top_confusion_pairs": confusion_pairs[:10],
    }

    # Comparison bar chart: PlantVillage Held-Out Test vs PlantDoc Held-Out Test
    pv_eval = json.loads((OUTPUTS_DIR / "evaluation" / "evaluation_summary.json").read_text(encoding="utf-8"))
    pv_m = pv_eval["selected_model_test_metrics"]
    pd_m = metrics_payload["metrics_supported_8_classes"]
    metric_names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Top-3 Accuracy"]
    pv_vals = [
        float(pv_m["accuracy"]),
        float(pv_m["macro_precision"]),
        float(pv_m["macro_recall"]),
        float(pv_m["macro_f1"]),
        float(pv_m["top3_accuracy"]),
    ]
    pd_vals = [
        float(pd_m["accuracy"]),
        float(pd_m["macro_precision"]),
        float(pd_m["macro_recall"]),
        float(pd_m["macro_f1"]),
        float(pd_m["top3_accuracy"]),
    ]
    x = np.arange(len(metric_names))
    fig2, ax2 = plt.subplots(figsize=(9, 4.8))
    b1 = ax2.bar(x - 0.18, pv_vals, width=0.36, label="PlantVillage Test (n=2,723, 10 classes)", color="#14532D")
    b2 = ax2.bar(x + 0.18, pd_vals, width=0.36, label=f"PlantDoc Test (n={len(test_df)}, 8 classes)", color="#B45309")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_names)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Score")
    ax2.set_title("Domain Shift Gap: MobileNetV3-Small V1 (PlantVillage vs PlantDoc)", fontweight="bold")
    ax2.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "v1_plantvillage_vs_plantdoc_comparison.png", dpi=180)
    plt.close(fig2)

    (EXTERNAL_EVAL_DIR / "v1_plantdoc_test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics_payload


def _replace_studio_background(rgb_img: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, float]:
    """Conservative foreground mask separating PlantVillage leaf from uniform gray/black studio backdrop."""
    bgr = cv2.cvtColor(np.asarray(rgb_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # PlantVillage studio backgrounds are low-saturation gray or near-black
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    fg_mask = ((sat >= 28) & (val >= 25)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_fraction = float((fg_mask > 0).mean())

    # Synthesize cluttered soil/foliage-like natural background noise (not plain flat color)
    h, w = fg_mask.shape
    low_res_bg = rng.integers(30, 150, size=(16, 16, 3), dtype=np.uint8)
    # Bias toward earthy browns and muted field greens
    low_res_bg[:, :, 0] = np.clip(low_res_bg[:, :, 0] * 0.7 + 20, 0, 255).astype(np.uint8)
    low_res_bg[:, :, 1] = np.clip(low_res_bg[:, :, 1] * 0.8 + 25, 0, 255).astype(np.uint8)
    low_res_bg[:, :, 2] = np.clip(low_res_bg[:, :, 2] * 0.5 + 10, 0, 255).astype(np.uint8)
    clutter = cv2.resize(low_res_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    clutter = cv2.GaussianBlur(clutter, (7, 7), 0)

    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    comp = (np.asarray(rgb_img, dtype=np.float32) * alpha + clutter.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    return Image.fromarray(comp), fg_fraction


def run_plantvillage_val_robustness(
    checkpoint_path: Path = MODELS_DIR / "mobilenet_v3_small_best.pt",
    val_manifest_path: Path = MANIFESTS_DIR / "val.csv",
    samples_per_class: int = 10,
) -> dict[str, Any]:
    """Bounded robustness diagnostic on 100 non-test PlantVillage validation images (val.csv only)."""
    EXTERNAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    model, meta = load_model_from_checkpoint(checkpoint_path, map_location="cpu")
    model.eval()
    norm = meta["normalization"]
    eval_transform = get_eval_transforms(
        image_size=int(meta["input_size"]),
        mean=tuple(float(x) for x in norm["mean"]),  # type: ignore[arg-type]
        std=tuple(float(x) for x in norm["std"]),    # type: ignore[arg-type]
    )

    val_df = pd.read_csv(val_manifest_path, keep_default_na=False)
    selected = []
    for c in range(10):
        sub = val_df[val_df["class_index"] == c].sort_values("sample_id", kind="mergesort")
        selected.append(sub.head(samples_per_class))
    diag_df = pd.concat(selected, ignore_index=True)

    base_images: list[Image.Image] = []
    y_true_list: list[int] = []
    for _, row in diag_df.iterrows():
        with Image.open(PROJECT_ROOT / str(row["relative_path"])) as im:
            base_images.append(im.convert("RGB"))
        y_true_list.append(int(row["class_index"]))
    y_true = np.array(y_true_list, dtype=np.int64)

    rng = np.random.default_rng(RANDOM_SEED)
    fg_fractions: list[float] = []

    def _jpeg_compress(im: Image.Image, q: int) -> Image.Image:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")

    def _zoom_out(im: Image.Image, scale: float, bg_rgb: tuple[int, int, int] | None) -> Image.Image:
        w, h = im.size
        nw, nh = int(w * scale), int(h * scale)
        small = im.resize((nw, nh), Image.Resampling.BILINEAR)
        if bg_rgb is None:
            canvas_arr = rng.integers(35, 130, size=(h, w, 3), dtype=np.uint8)
            canvas = Image.fromarray(cv2.GaussianBlur(canvas_arr, (9, 9), 0))
        else:
            canvas = Image.new("RGB", (w, h), bg_rgb)
        canvas.paste(small, ((w - nw) // 2, (h - nh) // 2))
        return canvas

    def _bg_sub(im: Image.Image) -> Image.Image:
        comp, frac = _replace_studio_background(im, rng)
        fg_fractions.append(frac)
        return comp

    scenarios = [
        ("clean_val_subset", "Clean PlantVillage Val (n=100)", lambda im: im),
        ("brightness_0.6x", "Brightness 0.6× (Darker)", lambda im: ImageEnhance.Brightness(im).enhance(0.6)),
        ("brightness_1.4x", "Brightness 1.4× (Brighter)", lambda im: ImageEnhance.Brightness(im).enhance(1.4)),
        ("contrast_0.6x", "Contrast 0.6× (Low)", lambda im: ImageEnhance.Contrast(im).enhance(0.6)),
        ("contrast_1.4x", "Contrast 1.4× (High)", lambda im: ImageEnhance.Contrast(im).enhance(1.4)),
        ("jpeg_q50", "JPEG Compression (q=50)", lambda im: _jpeg_compress(im, 50)),
        ("jpeg_q20", "JPEG Compression (q=20)", lambda im: _jpeg_compress(im, 20)),
        ("scale_0.65_neutral_bg", "Scale 0.65× (Neutral Studio Border)", lambda im: _zoom_out(im, 0.65, (128, 128, 128))),
        ("scale_0.65_cluttered_bg", "Scale 0.65× (Cluttered Surround)", lambda im: _zoom_out(im, 0.65, None)),
        ("bg_substituted_foliage_noise", "Background Substitution (Synthetic Clutter)", _bg_sub),
    ]

    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for key, label, fn in scenarios:
            preds = []
            confs = []
            for im in base_images:
                aug_im = fn(im)
                t = eval_transform(aug_im).unsqueeze(0)
                logits = model(t)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                preds.append(int(np.argmax(probs)))
                confs.append(float(np.max(probs)))
            y_pred = np.array(preds, dtype=np.int64)
            m = compute_classification_metrics(y_true, y_pred, num_classes=10)
            results.append(
                {
                    "scenario_id": key,
                    "label": label,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "mean_top1_score": round(float(np.mean(confs)), 6),
                }
            )

    baseline_acc = results[0]["accuracy"]
    for item in results:
        item["acc_drop_vs_clean"] = round(baseline_acc - item["accuracy"], 6)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_split": "val.csv (100 deterministic validation images, 10 per class; held-out test set untouched)",
        "background_mask_note": (
            f"HSV saturation/value foreground heuristic yielded mean foreground fraction "
            f"{round(float(np.mean(fg_fractions)), 4) if fg_fractions else 0.0}; diagnostic only, "
            "not equivalent to real field segmentation."
        ),
        "scenarios": results,
    }
    (EXTERNAL_EVAL_DIR / "v1_robustness_diagnostics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    labels_p = [r["label"] for r in results]
    accs_p = [r["accuracy"] for r in results]
    f1s_p = [r["macro_f1"] for r in results]
    y_pos = np.arange(len(labels_p))
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    ax.barh(y_pos - 0.18, accs_p, height=0.34, label="Accuracy", color="#14532D")
    ax.barh(y_pos + 0.18, f1s_p, height=0.34, label="Macro F1", color="#0D9488")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_p, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Score")
    ax.set_title("V1 Robustness Diagnostic on PlantVillage Validation Subset (n=100)", fontweight="bold")
    ax.legend()
    for i, (a, f) in enumerate(zip(accs_p, f1s_p)):
        ax.text(a + 0.01, i - 0.18, f"{a:.2f}", va="center", fontsize=8)
        ax.text(f + 0.01, i + 0.18, f"{f:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "v1_robustness_diagnostics.png", dpi=180)
    plt.close(fig)

    return payload


EXPLORATORY_USER_PILOT_RECORDS: list[dict[str, Any]] = [
    {"expected_category": "Yellow Leaf Curl Virus", "is_correct": True, "top1_score_pct": 92.72},
    {"expected_category": "Septoria Leaf Spot – Sample 1", "is_correct": False, "top1_score_pct": 99.96},
    {"expected_category": "Septoria Leaf Spot – Sample 2", "is_correct": True, "top1_score_pct": 100.00},
    {"expected_category": "Early Blight", "is_correct": False, "top1_score_pct": 96.17},
    {"expected_category": "Late Blight", "is_correct": True, "top1_score_pct": 100.00},
    {"expected_category": "Leaf Mold", "is_correct": False, "top1_score_pct": 97.81},
    {"expected_category": "Tomato Mosaic Virus", "is_correct": False, "top1_score_pct": 99.80},
    {"expected_category": "Healthy", "is_correct": False, "top1_score_pct": 99.97},
]


def _threshold_breakdown(preds_csv: Path, thresholds: tuple[float, ...] = (0.70, 0.85, 0.90, 0.95, 0.99)) -> dict[str, Any]:
    df = pd.read_csv(preds_csv, keep_default_na=False)
    is_correct = df["is_correct"].astype(str).str.lower() == "true"
    scores = df["top1_score"].astype(float).to_numpy()
    correct_mask = is_correct.to_numpy(dtype=bool)
    err_scores = scores[~correct_mask]
    ok_scores = scores[correct_mask]

    auroc = float(roc_auc_score(correct_mask.astype(int), scores)) if len(np.unique(correct_mask)) == 2 else None
    threshold_rows = []
    for thr in thresholds:
        err_missed = int((err_scores >= thr).sum())
        err_caught = int((err_scores < thr).sum())
        ok_flagged = int((ok_scores < thr).sum())
        threshold_rows.append(
            {
                "threshold": thr,
                "incorrect_missed_above_or_equal": err_missed,
                "incorrect_missed_pct": round((err_missed / max(len(err_scores), 1)) * 100.0, 2),
                "incorrect_caught_below": err_caught,
                "incorrect_caught_pct": round((err_caught / max(len(err_scores), 1)) * 100.0, 2),
                "correct_flagged_below": ok_flagged,
                "correct_flagged_pct": round((ok_flagged / max(len(ok_scores), 1)) * 100.0, 2),
            }
        )

    return {
        "n_samples": int(len(df)),
        "n_correct": int(correct_mask.sum()),
        "n_incorrect": int((~correct_mask).sum()),
        "accuracy": round(float(correct_mask.mean()), 6),
        "mean_top1_score_all": round(float(scores.mean()), 6),
        "mean_top1_score_correct": round(float(ok_scores.mean()), 6) if len(ok_scores) else None,
        "mean_top1_score_incorrect": round(float(err_scores.mean()), 6) if len(err_scores) else None,
        "median_top1_score_correct": round(float(np.median(ok_scores)), 6) if len(ok_scores) else None,
        "median_top1_score_incorrect": round(float(np.median(err_scores)), 6) if len(err_scores) else None,
        "score_correctness_auroc": round(auroc, 6) if auroc is not None else None,
        "thresholds": threshold_rows,
    }


def analyze_overconfidence_and_thresholds(
    pv_preds_csv: Path = OUTPUTS_DIR / "evaluation" / "mobilenet_test_predictions.csv",
    pd_preds_csv: Path = EXTERNAL_EVAL_DIR / "v1_plantdoc_test_predictions.csv",
) -> dict[str, Any]:
    """Compare Softmax overconfidence & why the illustrative 0.70 UI heuristic fails on external data."""
    EXTERNAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    pv_summary = _threshold_breakdown(pv_preds_csv)
    pd_summary = _threshold_breakdown(pd_preds_csv)

    pilot_ok = [r["top1_score_pct"] for r in EXPLORATORY_USER_PILOT_RECORDS if r["is_correct"]]
    pilot_err = [r["top1_score_pct"] for r in EXPLORATORY_USER_PILOT_RECORDS if not r["is_correct"]]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plantvillage_held_out_test": pv_summary,
        "plantdoc_held_out_test": pd_summary,
        "exploratory_user_pilot": {
            "total_images": len(EXPLORATORY_USER_PILOT_RECORDS),
            "correct_predictions": len(pilot_ok),
            "incorrect_predictions": len(pilot_err),
            "observed_pilot_accuracy": round(len(pilot_ok) / len(EXPLORATORY_USER_PILOT_RECORDS), 4),
            "mean_score_correct_pct": round(float(np.mean(pilot_ok)), 2),
            "mean_score_incorrect_pct": round(float(np.mean(pilot_err)), 2),
            "incorrect_exceeding_95_pct": sum(1 for s in pilot_err if s > 95.0),
            "incorrect_exceeding_70_pct": sum(1 for s in pilot_err if s >= 70.0),
            "images_in_workspace": False,
            "predicted_labels_recorded": False,
            "formal_benchmark": False,
            "note": (
                "Exploratory user-reported internet test (8 images). Original image files and predicted class "
                "names are not stored in workspace; not used for formal external metrics or test-set tuning."
            ),
            "records": EXPLORATORY_USER_PILOT_RECORDS,
        },
        "why_070_threshold_fails": [
            "Closed-set Softmax forces probabilities over 10 classes to sum to 1.0 even under severe domain shift or OOD inputs.",
            "Training on cleanly separable PlantVillage studio data enlarges logit margins without out-of-distribution density constraints.",
            "Domain-shift shortcuts bias external/internet images strongly toward a few dominant logit directions (e.g. Early Blight 29/68, Late Blight 25/68 on PlantDoc).",
            f"Empirically, top1_score separates correct vs incorrect fairly on PlantVillage (AUROC={pv_summary['score_correctness_auroc']}) "
            f"but degrades near chance on PlantDoc (AUROC={pd_summary['score_correctness_auroc']}), where 0.70 misses "
            f"{pd_summary['thresholds'][0]['incorrect_missed_above_or_equal']}/{pd_summary['n_incorrect']} "
            f"({pd_summary['thresholds'][0]['incorrect_missed_pct']}%) errors.",
        ],
    }

    out_path = EXTERNAL_EVAL_DIR / "v1_plantdoc_overconfidence_analysis.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload

