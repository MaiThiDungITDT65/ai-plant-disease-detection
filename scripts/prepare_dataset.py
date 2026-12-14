"""Phase 2 end-to-end dataset audit, deduplication, leakage-aware splitting, and EDA script.

Reads raw images under ``data/raw/color`` (without modifying them), freezes
manifests under ``data/manifests/``, and exports machine-readable EDA
artifacts and academic forest-green plots under ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_DISPLAY_NAMES_VI,
    CLASS_MAPPING_PATH,
    EXPECTED_CLASS_NAMES,
    EXPECTED_NUM_CLASSES,
    MANIFESTS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RANDOM_SEED,
    RAW_COLOR_DIR,
    RAW_METADATA_DIR,
    SPLIT_RATIOS,
    build_class_mapping_records,
    save_class_mapping,
)
from src.data_processing import (
    assign_stratified_group_splits,
    build_unified_groups,
    compute_train_class_weights,
    compute_train_rgb_stats,
    detect_exact_duplicates,
    evaluate_near_duplicate_thresholds,
    find_near_duplicate_pairs,
    load_leaf_metadata,
    match_leaf_metadata,
    scan_raw_dataset,
    sha256_file,
    verify_split_integrity,
)

# Forest-green academic dashboard palette
PALETTE_DARK = "#1B4332"
PALETTE_PRIMARY = "#2D6A4F"
PALETTE_MED = "#40916C"
PALETTE_LIGHT = "#52B788"
PALETTE_SOFT = "#74C69D"
PALETTE_PALE = "#B7E4C7"
PALETTE_MINT = "#D8F3DC"
PALETTE_AMBER = "#D97706"
PALETTE_SLATE = "#64748B"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": PALETTE_DARK,
        "text.color": PALETTE_DARK,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _short_label_map() -> dict[str, str]:
    return {
        "Tomato___Bacterial_spot": "Bacterial Spot",
        "Tomato___Early_blight": "Early Blight",
        "Tomato___Late_blight": "Late Blight",
        "Tomato___Leaf_Mold": "Leaf Mold",
        "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
        "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
        "Tomato___Target_Spot": "Target Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow Leaf Curl Virus",
        "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
        "Tomato___healthy": "Healthy",
    }


def _plot_near_duplicate_candidates(
    pairs_df: pd.DataFrame,
    accepted_phash: int,
    accepted_dhash: int,
    out_path: Path,
) -> None:
    """Render visual comparison grid of near-duplicate candidates across Hamming bands."""
    if len(pairs_df) == 0:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
        ax.text(0.5, 0.5, "No near-duplicate candidates found (pHash <= 8)", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return

    selected_rows: list[tuple[str, Any]] = []

    # 1. Cross-class pairs (up to 3)
    cross_cls = pairs_df[~pairs_df["same_class"]]
    for row in cross_cls.head(3).itertuples(index=False):
        selected_rows.append(("Cross-Class Candidate", row))

    # 2. Accepted high-confidence same-class pairs (different leaf_group or unresolved preferred, up to 3)
    acc_mask = (
        pairs_df["same_class"]
        & (pairs_df["phash_dist"] <= accepted_phash)
        & (pairs_df["dhash_dist"] <= accepted_dhash)
    )
    acc_df = pairs_df[acc_mask].sort_values(
        by=["same_leaf_group", "phash_dist", "dhash_dist"], ascending=[True, True, True]
    )
    for row in acc_df.head(3).itertuples(index=False):
        selected_rows.append(("Accepted High-Conf", row))

    # 3. Ambiguous boundary pairs just above threshold (up to 3)
    amb_mask = (~acc_mask) & pairs_df["same_class"] & (pairs_df["phash_dist"] <= 8)
    amb_df = pairs_df[amb_mask].head(3)
    for row in amb_df.itertuples(index=False):
        selected_rows.append(("Ambiguous Boundary", row))

    if not selected_rows:
        for row in pairs_df.head(4).itertuples(index=False):
            selected_rows.append(("Candidate", row))

    n_rows = len(selected_rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.2, 2.55 * n_rows), dpi=140)
    if n_rows == 1:
        axes = np.array([axes])

    for r_idx, (category, row) in enumerate(selected_rows):
        for c_idx, (rel_col, cls_col, sid_col, lg_col) in enumerate(
            [
                ("relative_path_1", "class_1", "sample_id_1", "leaf_group_1"),
                ("relative_path_2", "class_2", "sample_id_2", "leaf_group_2"),
            ]
        ):
            ax = axes[r_idx, c_idx]
            img_path = PROJECT_ROOT / str(getattr(row, rel_col))
            with Image.open(img_path) as im:
                ax.imshow(im.convert("RGB"))
            cls_short = _short_label_map().get(str(getattr(row, cls_col)), str(getattr(row, cls_col)))
            sid = str(getattr(row, sid_col))
            lg = (str(getattr(row, lg_col)) or "unresolved").replace("Tomato___", "Tom___")
            if len(lg) > 34:
                lg = lg[:31] + "..."
            if c_idx == 0:
                title = (
                    f"[{category}] {sid} | {cls_short}\n"
                    f"pHash={row.phash_dist}, dHash={row.dhash_dist} | leaf={lg}"
                )
            else:
                title = f"{sid} | {cls_short}\nleaf={lg}"
            ax.set_title(title, fontsize=8.5, pad=4)
            ax.axis("off")

    fig.suptitle(
        f"Near-Duplicate Audit Candidates (Accepted: pHash <= {accepted_phash} & dHash <= {accepted_dhash})\n"
        "Source: PlantVillage Dataset (Mohanty et al., 2016, CC BY-SA 3.0)",
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_class_distribution(
    counts_by_dir: dict[str, int],
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    short = _short_label_map()
    labels = [short[c] for c in EXPECTED_CLASS_NAMES]
    values = [counts_by_dir.get(c, 0) for c in EXPECTED_CLASS_NAMES]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=PALETTE_PRIMARY, edgecolor=PALETTE_DARK, height=0.68)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Number of Images")
    ax.set_title(f"{title}\n{subtitle}", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_v = max(values) if values else 1
    ax.set_xlim(0, max_v * 1.18)
    for bar, v in zip(bars, values):
        pct = (v / total * 100.0) if total else 0.0
        ax.text(
            v + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{v:,} ({pct:.1f}%)",
            va="center",
            fontsize=9,
            color=PALETTE_DARK,
        )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_image_dimensions(full_df: pd.DataFrame, out_path: Path) -> None:
    readable = full_df[full_df["readability_status"] == "ok"]
    dims = (readable["width"].astype(str) + "x" + readable["height"].astype(str)).value_counts()
    modes = readable["color_mode"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)

    axes[0].bar(dims.index.tolist(), dims.values.tolist(), color=PALETTE_MED, edgecolor=PALETTE_DARK, width=0.5)
    axes[0].set_title("Image Dimensions (All Readable Images)")
    axes[0].set_ylabel("Image Count")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for idx, val in enumerate(dims.values.tolist()):
        axes[0].text(idx, val + max(dims.values) * 0.02, f"{val:,}", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(dims.values) * 1.15)

    axes[1].bar(modes.index.tolist(), modes.values.tolist(), color=PALETTE_LIGHT, edgecolor=PALETTE_DARK, width=0.5)
    axes[1].set_title("Color Mode Distribution (All Readable Images)")
    axes[1].set_ylabel("Image Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for idx, val in enumerate(modes.values.tolist()):
        axes[1].text(idx, val + max(modes.values) * 0.02, f"{val:,}", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(modes.values) * 1.15)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_file_size_distribution(retained_df: pd.DataFrame, out_path: Path) -> None:
    sizes_kb = retained_df["file_size_bytes"].to_numpy(dtype=np.float64) / 1024.0
    short = _short_label_map()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)

    axes[0].hist(sizes_kb, bins=40, color=PALETTE_MED, edgecolor=PALETTE_DARK, alpha=0.9)
    axes[0].axvline(np.median(sizes_kb), color=PALETTE_AMBER, linestyle="--", linewidth=1.6, label=f"Median: {np.median(sizes_kb):.1f} KiB")
    axes[0].axvline(np.mean(sizes_kb), color=PALETTE_DARK, linestyle=":", linewidth=1.6, label=f"Mean: {np.mean(sizes_kb):.1f} KiB")
    axes[0].set_title("File Size Histogram (Clean Retained Images)")
    axes[0].set_xlabel("File Size (KiB)")
    axes[0].set_ylabel("Image Count")
    axes[0].legend(frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    per_class_kb = [
        retained_df.loc[retained_df["original_class_dir"] == cls_name, "file_size_bytes"].to_numpy(dtype=np.float64) / 1024.0
        for cls_name in EXPECTED_CLASS_NAMES
    ]
    labels = [short[c] for c in EXPECTED_CLASS_NAMES]
    bp = axes[1].boxplot(per_class_kb, orientation="horizontal", patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(PALETTE_PALE)
        patch.set_edgecolor(PALETTE_DARK)
    for med in bp["medians"]:
        med.set_color(PALETTE_DARK)
        med.set_linewidth(1.6)
    axes[1].invert_yaxis()
    axes[1].set_yticklabels(labels, fontsize=8.5)
    axes[1].set_xlabel("File Size (KiB)")
    axes[1].set_title("File Size by Class (Outliers Hidden)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_metadata_coverage(meta_cov_df: pd.DataFrame, out_path: Path) -> None:
    short = _short_label_map()
    labels = [short[c] for c in meta_cov_df["raw_dir_name"]]
    y = np.arange(len(labels))

    methods = [
        ("direct_leaf_map", "Direct leaf-map.json", PALETTE_DARK),
        ("verified_alias", "Verified Alias", PALETTE_MED),
        ("verified_filename_group", "Verified Filename Leaf ID", PALETTE_SOFT),
        ("unresolved", "Unresolved", "#CBD5E1"),
    ]

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=160)
    left = np.zeros(len(labels), dtype=np.float64)
    for col, label, color in methods:
        vals = meta_cov_df[col].to_numpy(dtype=np.float64)
        ax.barh(y, vals, left=left, label=label, color=color, edgecolor="white", height=0.68)
        left += vals

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Original Image Count")
    ax.set_title("Leaf-Group Metadata Coverage by Class (Audited Across 18,160 Images)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_group_size_distribution(retained_df: pd.DataFrame, out_path: Path) -> None:
    grp_sizes = retained_df.groupby("unified_group_id").size()
    size_counts = grp_sizes.value_counts().sort_index()

    # Bucket sizes >= 8 for clean visualization
    buckets: dict[str, int] = {}
    for sz, cnt in size_counts.items():
        key = str(int(sz)) if int(sz) <= 7 else "8+"
        buckets[key] = buckets.get(key, 0) + int(cnt)

    ordered_keys = [str(k) for k in range(1, 8) if str(k) in buckets]
    if "8+" in buckets:
        ordered_keys.append("8+")
    vals = [buckets[k] for k in ordered_keys]

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    bars = ax.bar(ordered_keys, vals, color=PALETTE_PRIMARY, edgecolor=PALETTE_DARK, width=0.6)
    ax.set_title(
        f"Unified Group Size Distribution ({len(grp_sizes):,} Total Groups, Max Size = {int(grp_sizes.max())})"
    )
    ax.set_xlabel("Images per Unified Group")
    ax.set_ylabel("Number of Unified Groups")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(vals) * 1.15)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02, f"{v:,}", ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_split_distribution(split_dist_df: pd.DataFrame, out_path: Path) -> None:
    short = _short_label_map()
    labels = [short[c] for c in split_dist_df["raw_dir_name"]]
    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=160)
    ax.bar(x - width, split_dist_df["train_pct"], width, label="Train (~70%)", color=PALETTE_DARK)
    ax.bar(x, split_dist_df["val_pct"], width, label="Validation (~15%)", color=PALETTE_MED)
    ax.bar(x + width, split_dist_df["test_pct"], width, label="Test (~15%)", color=PALETTE_SOFT)

    ax.axhline(70.0, color=PALETTE_DARK, linestyle="--", alpha=0.45, linewidth=1.0)
    ax.axhline(15.0, color=PALETTE_MED, linestyle="--", alpha=0.45, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Split Share per Class (%)")
    ax.set_ylim(0, 85)
    ax.set_title("Leakage-Aware Train / Validation / Test Split Proportions per Class")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_grid(train_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 2 representative training images per class (10x2 grid, train split only)."""
    rng = np.random.default_rng(RANDOM_SEED)
    short = _short_label_map()
    fig, axes = plt.subplots(5, 4, figsize=(12, 13.5), dpi=140)

    for idx, cls_name in enumerate(EXPECTED_CLASS_NAMES):
        cls_rows = train_df[train_df["original_class_dir"] == cls_name].sort_values("sample_id")
        chosen_pos = sorted(rng.choice(len(cls_rows), size=min(2, len(cls_rows)), replace=False).tolist())
        row_block = idx // 2
        col_offset = (idx % 2) * 2
        for j, pos in enumerate(chosen_pos):
            sample = cls_rows.iloc[pos]
            ax = axes[row_block, col_offset + j]
            with Image.open(PROJECT_ROOT / str(sample["relative_path"])) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{short[cls_name]}\n({sample['sample_id']})", fontsize=8.5, pad=3)
            ax.axis("off")

    fig.suptitle(
        "Representative Training Samples Across All 10 Tomato Classes (Train Split Only)\n"
        "Source: PlantVillage Dataset (Mohanty et al., 2016, CC BY-SA 3.0)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_class_weights(class_weights_payload: dict[str, Any], out_path: Path) -> None:
    rows = class_weights_payload["weights"]
    short = _short_label_map()
    labels = [short[r["raw_dir_name"]] for r in rows]
    weights = [r["class_weight"] for r in rows]
    counts = [r["train_count"] for r in rows]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    y = np.arange(len(labels))
    bars = ax.barh(y, weights, color=PALETTE_MED, edgecolor=PALETTE_DARK, height=0.66)
    ax.invert_yaxis()
    ax.axvline(1.0, color=PALETTE_AMBER, linestyle="--", linewidth=1.4, label="Balanced Reference (1.0)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Balanced Inverse-Frequency Weight  N_train / (K * N_train_c)")
    ax.set_title("Training-Only Balanced Class Weights (Weighted Cross-Entropy)")
    ax.legend(frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_w = max(weights) if weights else 1.0
    ax.set_xlim(0, max_w * 1.24)
    for bar, w, cnt in zip(bars, weights, counts):
        ax.text(
            w + max_w * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f} (n={cnt:,})",
            va="center",
            fontsize=8.5,
        )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_phase2_pipeline(near_dup_phash: int = 4, near_dup_dhash: int = 6, workers: int = 8) -> None:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Stable Class Mapping
    save_class_mapping(CLASS_MAPPING_PATH)
    class_mapping_records = build_class_mapping_records()
    print(f"[1/7] Saved explicit class mapping -> {CLASS_MAPPING_PATH}")

    # 2. Full Raw Dataset Inventory & Validation
    print(f"[2/7] Scanning all raw images under {RAW_COLOR_DIR} (workers={workers})...")
    raw_df = scan_raw_dataset(
        RAW_COLOR_DIR,
        project_root=PROJECT_ROOT,
        expected_classes=EXPECTED_CLASS_NAMES,
        max_workers=workers,
    )
    original_count = int(len(raw_df))
    readable_count = int((raw_df["readability_status"] == "ok").sum())
    invalid_count = original_count - readable_count
    print(f"    Scanned {original_count:,} files | readable={readable_count:,} | invalid={invalid_count}")

    # 3. Leaf-Group Metadata Audit
    print("[3/7] Reconciling leaf-map.json, filtered_leafmaps CSVs, and filename conventions...")
    metadata_bundle = load_leaf_metadata(RAW_METADATA_DIR)
    df_meta, meta_audit = match_leaf_metadata(raw_df, metadata_bundle)
    print(f"    Metadata methods: {meta_audit['method_image_counts']}")

    # 4. Exact Duplicate Detection (File SHA-256 & Decoded Pixel Hash)
    print("[4/7] Detecting exact file-SHA256 and pixel-hash duplicates...")
    df_exact, exact_summary = detect_exact_duplicates(df_meta)
    print(
        f"    Exact duplicate exclusions: same_label={exact_summary['same_label_duplicates_excluded']}, "
        f"conflicting_label={exact_summary['conflicting_label_samples_quarantined']}"
    )

    # 5. CPU-Efficient Vectorized Near-Duplicate Audit
    retained_pre_group = df_exact[df_exact["inclusion_status"] == "included"].copy()
    print(f"[5/7] Searching perceptual-hash near duplicates across {len(retained_pre_group):,} retained images...")
    candidate_pairs_df = find_near_duplicate_pairs(retained_pre_group, max_phash_dist=8, chunk_size=512)
    threshold_sweep = evaluate_near_duplicate_thresholds(retained_pre_group, candidate_pairs_df)

    accepted_mask = (candidate_pairs_df["phash_dist"] <= near_dup_phash) & (
        candidate_pairs_df["dhash_dist"] <= near_dup_dhash
    )
    candidate_pairs_df["status"] = np.where(accepted_mask, "accepted_high_confidence", "ambiguous_audit_only")
    accepted_pairs_df = candidate_pairs_df[accepted_mask].copy()

    near_dup_csv_path = OUTPUTS_DIR / "near_duplicate_audit.csv"
    candidate_pairs_df.to_csv(near_dup_csv_path, index=False, encoding="utf-8")
    _plot_near_duplicate_candidates(
        candidate_pairs_df,
        accepted_phash=near_dup_phash,
        accepted_dhash=near_dup_dhash,
        out_path=PLOTS_DIR / "near_duplicate_candidates.png",
    )
    print(
        f"    Candidate pairs (pHash<=8): {len(candidate_pairs_df):,} | "
        f"Accepted (pHash<={near_dup_phash}, dHash<={near_dup_dhash}): {len(accepted_pairs_df):,}"
    )

    # 6. Unified Grouping & Leakage-Aware Stratified Splitting
    print("[6/7] Building unified groups and freezing 70/15/15 splits...")
    df_grouped, unified_summary = build_unified_groups(df_exact, accepted_pairs_df)
    retained_final = df_grouped[df_grouped["inclusion_status"] == "included"].copy()
    retained_split_df = assign_stratified_group_splits(
        retained_final, split_ratios=SPLIT_RATIOS, seed=RANDOM_SEED
    )

    # Merge split column back into full audited manifest
    split_lookup = dict(zip(retained_split_df["sample_id"], retained_split_df["split"]))
    df_grouped["split"] = df_grouped["sample_id"].map(lambda sid: split_lookup.get(sid, "excluded"))

    # Rename phash -> perceptual_hash in manifest for clear schema compliance while preserving dhash
    manifest_df = df_grouped.rename(columns={"phash": "perceptual_hash"})

    ordered_cols = [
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
        "perceptual_hash",
        "dhash",
        "leaf_group_id",
        "metadata_match_method",
        "duplicate_group_id",
        "representative_sample_id",
        "unified_group_id",
        "unified_group_origin",
        "inclusion_status",
        "exclusion_reason",
        "split",
    ]
    manifest_df = manifest_df[ordered_cols]

    train_df = manifest_df[manifest_df["split"] == "train"].sort_values("sample_id").reset_index(drop=True)
    val_df = manifest_df[manifest_df["split"] == "val"].sort_values("sample_id").reset_index(drop=True)
    test_df = manifest_df[manifest_df["split"] == "test"].sort_values("sample_id").reset_index(drop=True)
    excluded_df = manifest_df[manifest_df["inclusion_status"] != "included"].sort_values("sample_id").reset_index(drop=True)

    # Verify all hard split-integrity and leakage invariants
    leakage_checks = verify_split_integrity(
        full_manifest_df=manifest_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        accepted_pairs_df=accepted_pairs_df,
        all_candidate_pairs_df=candidate_pairs_df,
        expected_num_classes=EXPECTED_NUM_CLASSES,
    )

    # Save frozen manifests
    dataset_manifest_path = MANIFESTS_DIR / "dataset_manifest.csv"
    excluded_path = MANIFESTS_DIR / "excluded_samples.csv"
    dup_clusters_path = MANIFESTS_DIR / "duplicate_clusters.json"
    train_path = MANIFESTS_DIR / "train.csv"
    val_path = MANIFESTS_DIR / "val.csv"
    test_path = MANIFESTS_DIR / "test.csv"
    split_summary_path = MANIFESTS_DIR / "split_summary.json"

    manifest_df.to_csv(dataset_manifest_path, index=False, encoding="utf-8")
    excluded_df.to_csv(excluded_path, index=False, encoding="utf-8")
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    dup_clusters_payload = {
        "exact_duplicate_summary": exact_summary,
        "near_duplicate_threshold": {
            "accepted_max_phash_dist": near_dup_phash,
            "accepted_max_dhash_dist": near_dup_dhash,
        },
        "near_duplicate_threshold_sweep": threshold_sweep,
    }
    dup_clusters_path.write_text(
        json.dumps(dup_clusters_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest_checksums = {
        "class_mapping.json": sha256_file(CLASS_MAPPING_PATH),
        "dataset_manifest.csv": sha256_file(dataset_manifest_path),
        "train.csv": sha256_file(train_path),
        "val.csv": sha256_file(val_path),
        "test.csv": sha256_file(test_path),
    }

    # 7. Train-only Class Weights, Train-only RGB Stats & EDA Summaries/Plots
    print("[7/7] Computing train-only class weights, RGB stats, and EDA artifacts...")
    class_weights_payload = compute_train_class_weights(
        train_df,
        class_mapping_records=class_mapping_records,
        train_manifest_sha256=manifest_checksums["train.csv"],
    )
    (OUTPUTS_DIR / "class_weights.json").write_text(
        json.dumps(class_weights_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_rgb_stats = compute_train_rgb_stats(train_df, project_root=PROJECT_ROOT)

    # Class & split distribution tables
    orig_counts = raw_df["original_class_dir"].value_counts().to_dict()
    clean_retained_df = manifest_df[manifest_df["inclusion_status"] == "included"]
    clean_counts = clean_retained_df["original_class_dir"].value_counts().to_dict()
    train_counts = train_df["original_class_dir"].value_counts().to_dict()
    val_counts = val_df["original_class_dir"].value_counts().to_dict()
    test_counts = test_df["original_class_dir"].value_counts().to_dict()

    class_dist_rows = []
    split_dist_rows = []
    meta_cov_rows = []
    for rec in class_mapping_records:
        raw_name = rec["raw_dir_name"]
        orig_n = int(orig_counts.get(raw_name, 0))
        clean_n = int(clean_counts.get(raw_name, 0))
        tr_n = int(train_counts.get(raw_name, 0))
        va_n = int(val_counts.get(raw_name, 0))
        te_n = int(test_counts.get(raw_name, 0))

        class_dist_rows.append(
            {
                "class_index": rec["class_index"],
                "raw_dir_name": raw_name,
                "canonical_label_en": rec["canonical_label_en"],
                "display_label_vi": rec["display_label_vi"],
                "original_count": orig_n,
                "excluded_count": orig_n - clean_n,
                "clean_retained_count": clean_n,
                "clean_share_pct": round(clean_n / len(clean_retained_df) * 100.0, 2),
            }
        )
        split_dist_rows.append(
            {
                "class_index": rec["class_index"],
                "raw_dir_name": raw_name,
                "canonical_label_en": rec["canonical_label_en"],
                "display_label_vi": rec["display_label_vi"],
                "train_count": tr_n,
                "val_count": va_n,
                "test_count": te_n,
                "total_clean": clean_n,
                "train_pct": round(tr_n / clean_n * 100.0, 2) if clean_n else 0.0,
                "val_pct": round(va_n / clean_n * 100.0, 2) if clean_n else 0.0,
                "test_pct": round(te_n / clean_n * 100.0, 2) if clean_n else 0.0,
            }
        )
        sub_cls = manifest_df[manifest_df["original_class_dir"] == raw_name]
        m_counts = Counter(sub_cls["metadata_match_method"])
        resolved_n = orig_n - m_counts.get("unresolved", 0)
        meta_cov_rows.append(
            {
                "class_index": rec["class_index"],
                "raw_dir_name": raw_name,
                "canonical_label_en": rec["canonical_label_en"],
                "original_count": orig_n,
                "direct_leaf_map": m_counts.get("direct_leaf_map", 0),
                "verified_alias": m_counts.get("verified_alias", 0),
                "verified_csv": m_counts.get("verified_csv", 0),
                "verified_filename_group": m_counts.get("verified_filename_group", 0),
                "unresolved": m_counts.get("unresolved", 0),
                "resolved_total": resolved_n,
                "resolved_pct": round(resolved_n / orig_n * 100.0, 2) if orig_n else 0.0,
                "distinct_leaf_groups": int(
                    sub_cls.loc[sub_cls["leaf_group_id"] != "", "leaf_group_id"].nunique()
                ),
            }
        )

    class_dist_df = pd.DataFrame(class_dist_rows)
    split_dist_df = pd.DataFrame(split_dist_rows)
    meta_cov_df = pd.DataFrame(meta_cov_rows)

    class_dist_df.to_csv(OUTPUTS_DIR / "class_distribution.csv", index=False, encoding="utf-8")
    split_dist_df.to_csv(OUTPUTS_DIR / "split_distribution.csv", index=False, encoding="utf-8")
    meta_cov_df.to_csv(OUTPUTS_DIR / "metadata_coverage.csv", index=False, encoding="utf-8")

    # Imbalance ratios
    orig_max, orig_min = max(orig_counts.values()), min(orig_counts.values())
    clean_max, clean_min = max(clean_counts.values()), min(clean_counts.values())

    split_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "target_ratios": SPLIT_RATIOS,
        "clean_retained_total": int(len(clean_retained_df)),
        "splits": {
            "train": {
                "count": int(len(train_df)),
                "pct": round(len(train_df) / len(clean_retained_df) * 100.0, 2),
                "unified_groups": int(train_df["unified_group_id"].nunique()),
            },
            "val": {
                "count": int(len(val_df)),
                "pct": round(len(val_df) / len(clean_retained_df) * 100.0, 2),
                "unified_groups": int(val_df["unified_group_id"].nunique()),
            },
            "test": {
                "count": int(len(test_df)),
                "pct": round(len(test_df) / len(clean_retained_df) * 100.0, 2),
                "unified_groups": int(test_df["unified_group_id"].nunique()),
            },
        },
        "checksums_sha256": manifest_checksums,
        "leakage_checks": leakage_checks,
    }
    split_summary_path.write_text(json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    leakage_audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hard_integrity_checks": leakage_checks,
        "cross_class_leaf_group_ids": meta_audit["cross_class_leaf_group_ids"],
        "cross_class_unified_groups": unified_summary["cross_class_unified_groups"],
        "unresolved_images_note": (
            f"{int(meta_audit['method_image_counts'].get('unresolved', 0))} original images lack verified physical-leaf metadata; "
            "they are grouped only via exact/near-duplicate matches where present, or assigned singleton split groups. "
            "Therefore, complete physical-leaf independence cannot be guaranteed for unresolved subsets."
        ),
    }
    (OUTPUTS_DIR / "leakage_audit_report.json").write_text(
        json.dumps(leakage_audit_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    data_audit_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_image_count": original_count,
        "readable_image_count": readable_count,
        "corrupted_or_invalid_image_count": invalid_count,
        "exact_file_sha256_duplicate_excess_count": exact_summary["exact_file_sha256_duplicate_excess_count"],
        "decoded_pixel_hash_duplicate_excess_count": exact_summary["decoded_pixel_hash_duplicate_excess_count"],
        "removed_exact_duplicate_count": exact_summary["same_label_duplicates_excluded"],
        "conflicting_label_exclusions": exact_summary["conflicting_label_samples_quarantined"],
        "total_excluded_images": int(len(excluded_df)),
        "near_duplicate_candidate_count_phash_le8": int(len(candidate_pairs_df)),
        "accepted_near_duplicate_relationships": int(len(accepted_pairs_df)),
        "near_duplicate_thresholds_used": {"phash": near_dup_phash, "dhash": near_dup_dhash},
        "near_duplicate_threshold_sweep": threshold_sweep,
        "metadata_reconciliation": metadata_bundle["reconciliation"],
        "verified_metadata_coverage": {
            "method_image_counts": meta_audit["method_image_counts"],
            "method_unique_group_counts": meta_audit["method_unique_group_counts"],
            "resolved_images_count": original_count - int(meta_audit["method_image_counts"].get("unresolved", 0)),
            "resolved_coverage_pct": round(
                (original_count - int(meta_audit["method_image_counts"].get("unresolved", 0)))
                / original_count
                * 100.0,
                2,
            ),
            "unresolved_image_count": int(meta_audit["method_image_counts"].get("unresolved", 0)),
            "alias_collisions_detected": meta_audit["alias_collisions_detected"],
            "contradictory_assignments_detected": meta_audit["contradictory_assignments_detected"],
        },
        "unified_grouping": unified_summary,
        "clean_retained_dataset_size": int(len(clean_retained_df)),
        "retained_counts_per_class": {c: int(clean_counts.get(c, 0)) for c in EXPECTED_CLASS_NAMES},
        "original_counts_per_class": {c: int(orig_counts.get(c, 0)) for c in EXPECTED_CLASS_NAMES},
        "imbalance_ratio_original": round(orig_max / orig_min, 2),
        "imbalance_ratio_clean": round(clean_max / clean_min, 2),
    }
    (OUTPUTS_DIR / "data_audit_summary.json").write_text(
        json.dumps(data_audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Dimensions, color modes, and file-size summary for Streamlit EDA page
    readable_df = manifest_df[manifest_df["readability_status"] == "ok"]
    dims_dist = (readable_df["width"].astype(str) + "x" + readable_df["height"].astype(str)).value_counts().to_dict()
    modes_dist = readable_df["color_mode"].value_counts().to_dict()
    sizes_kb = clean_retained_df["file_size_bytes"].to_numpy(dtype=np.float64) / 1024.0
    ug_sizes = clean_retained_df.groupby("unified_group_id").size()

    dataset_statistics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_total_images": original_count,
        "clean_retained_images": int(len(clean_retained_df)),
        "excluded_images": int(len(excluded_df)),
        "num_classes": EXPECTED_NUM_CLASSES,
        "imbalance_ratio_original": round(orig_max / orig_min, 2),
        "imbalance_ratio_clean": round(clean_max / clean_min, 2),
        "image_dimensions_distribution": {str(k): int(v) for k, v in dims_dist.items()},
        "color_modes_distribution": {str(k): int(v) for k, v in modes_dist.items()},
        "file_size_kb_stats": {
            "min": round(float(np.min(sizes_kb)), 2),
            "p25": round(float(np.percentile(sizes_kb, 25)), 2),
            "median": round(float(np.median(sizes_kb)), 2),
            "mean": round(float(np.mean(sizes_kb)), 2),
            "p75": round(float(np.percentile(sizes_kb, 75)), 2),
            "max": round(float(np.max(sizes_kb)), 2),
        },
        "unified_group_stats": {
            "total_groups": int(len(ug_sizes)),
            "singleton_groups": int((ug_sizes == 1).sum()),
            "multi_image_groups": int((ug_sizes > 1).sum()),
            "median_size": float(ug_sizes.median()),
            "mean_size": round(float(ug_sizes.mean()), 2),
            "max_size": int(ug_sizes.max()),
        },
        "split_summary": split_summary["splits"],
        "train_rgb_normalization_stats": train_rgb_stats,
        "class_distribution": class_dist_rows,
        "split_distribution": split_dist_rows,
        "metadata_coverage": meta_cov_rows,
    }
    (OUTPUTS_DIR / "dataset_statistics.json").write_text(
        json.dumps(dataset_statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generate EDA Plots
    _plot_class_distribution(
        orig_counts,
        "Original Tomato Leaf Class Distribution",
        f"Total: {original_count:,} images | Imbalance Ratio: {orig_max / orig_min:.2f}x",
        PLOTS_DIR / "class_distribution_original.png",
    )
    _plot_class_distribution(
        clean_counts,
        "Clean Retained Tomato Leaf Class Distribution",
        f"Total: {len(clean_retained_df):,} images | Imbalance Ratio: {clean_max / clean_min:.2f}x",
        PLOTS_DIR / "class_distribution_clean.png",
    )
    _plot_image_dimensions(manifest_df, PLOTS_DIR / "image_dimensions.png")
    _plot_file_size_distribution(clean_retained_df, PLOTS_DIR / "file_size_distribution.png")
    _plot_metadata_coverage(meta_cov_df, PLOTS_DIR / "metadata_coverage.png")
    _plot_group_size_distribution(clean_retained_df, PLOTS_DIR / "group_size_distribution.png")
    _plot_split_distribution(split_dist_df, PLOTS_DIR / "split_distribution.png")
    _plot_sample_grid(train_df, PLOTS_DIR / "sample_grid.png")
    _plot_class_weights(class_weights_payload, PLOTS_DIR / "class_weights.png")

    print("Phase 2 audit, splitting, and EDA generation completed successfully.")
    print(f"    Retained clean images: {len(clean_retained_df):,} | Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 dataset audit, splitting, and EDA.")
    parser.add_argument("--near-dup-phash", type=int, default=4, help="Accepted pHash Hamming distance threshold.")
    parser.add_argument("--near-dup-dhash", type=int, default=6, help="Accepted dHash Hamming distance threshold.")
    parser.add_argument("--workers", type=int, default=8, help="Process pool workers for raw image inspection.")
    args = parser.parse_args()
    run_phase2_pipeline(
        near_dup_phash=args.near_dup_phash,
        near_dup_dhash=args.near_dup_dhash,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
