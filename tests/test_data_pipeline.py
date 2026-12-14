"""Synthetic unit tests for Phase 2 dataset audit, grouping, splitting, and loading."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import (
    EXPECTED_CLASS_NAMES,
    EXPECTED_NUM_CLASSES,
    build_class_mapping_records,
    load_class_mapping,
    save_class_mapping,
)
from src.data_processing import (
    UnionFind,
    assign_stratified_group_splits,
    build_unified_groups,
    compute_train_class_weights,
    detect_exact_duplicates,
    evaluate_near_duplicate_thresholds,
    find_near_duplicate_pairs,
    load_leaf_metadata,
    match_leaf_metadata,
    scan_raw_dataset,
    verify_split_integrity,
)
from src.dataset import TomatoLeafDataset
from src.transforms import get_eval_transforms, get_train_transforms, get_transforms_for_model


def _make_patterned_image(path: Path, seed: int, fmt: str = "JPEG", size: tuple[int, int] = (64, 64)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format=fmt)


def test_stable_class_mapping_roundtrip(tmp_path: Path) -> None:
    out_json = tmp_path / "class_mapping.json"
    save_class_mapping(out_json)
    loaded = load_class_mapping(out_json)
    assert len(loaded) == EXPECTED_NUM_CLASSES == 10
    assert [r["raw_dir_name"] for r in loaded] == list(EXPECTED_CLASS_NAMES)
    assert [r["class_index"] for r in loaded] == list(range(10))
    for rec in loaded:
        assert rec["canonical_label_en"].strip()
        assert rec["display_label_vi"].strip()


def test_image_validation_and_corrupted_empty_handling(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw" / "color"
    cls0 = EXPECTED_CLASS_NAMES[0]
    _make_patterned_image(raw_dir / cls0 / "valid.jpg", seed=1, fmt="JPEG")
    (raw_dir / cls0 / "empty.jpg").write_bytes(b"")
    (raw_dir / cls0 / "corrupted.jpg").write_bytes(b"not-an-image-payload")
    _make_patterned_image(raw_dir / "Unexpected___Class" / "extra.jpg", seed=2, fmt="JPEG")

    df = scan_raw_dataset(raw_dir, project_root=tmp_path, max_workers=1)
    assert len(df) == 4
    # Portable relative paths without drive letters
    assert all(not p.startswith(("/", "C:", "D:")) for p in df["relative_path"])

    by_name = df.set_index("original_filename")
    assert by_name.loc["valid.jpg", "readability_status"] == "ok"
    assert by_name.loc["valid.jpg", "inclusion_status"] == "included"
    assert by_name.loc["empty.jpg", "exclusion_reason"] == "empty_file"
    assert by_name.loc["corrupted.jpg", "exclusion_reason"] == "corrupted_image"
    assert by_name.loc["extra.jpg", "exclusion_reason"] == "unexpected_class_label"


def test_exact_file_pixel_duplicates_and_conflicting_quarantine(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw" / "color"
    cls0, cls1, cls2 = EXPECTED_CLASS_NAMES[0], EXPECTED_CLASS_NAMES[1], EXPECTED_CLASS_NAMES[2]

    # Same-label exact file copy
    img_a = raw_dir / cls0 / "aaa___GCREC 1.jpg"
    img_b = raw_dir / cls0 / "bbb___GCREC 2.jpg"
    _make_patterned_image(img_a, seed=10, fmt="PNG")
    img_b.write_bytes(img_a.read_bytes())

    # Same-label pixel-identical across different encodings (PNG vs BMP)
    img_c = raw_dir / cls1 / "ccc___RS_Erly.B 1.png"
    img_d = raw_dir / cls1 / "ddd___RS_Erly.B 2.bmp"
    _make_patterned_image(img_c, seed=20, fmt="PNG")
    with Image.open(img_c) as im:
        im.save(img_d, format="BMP")

    # Conflicting-label exact duplicate across classes -> quarantine ALL
    img_e = raw_dir / cls1 / "eee___X 1.png"
    img_f = raw_dir / cls2 / "fff___X 2.png"
    _make_patterned_image(img_e, seed=30, fmt="PNG")
    img_f.parent.mkdir(parents=True, exist_ok=True)
    img_f.write_bytes(img_e.read_bytes())

    df = scan_raw_dataset(raw_dir, project_root=tmp_path, max_workers=1)
    df["leaf_group_id"] = ""
    df["metadata_match_method"] = "unresolved"
    # Prefer img_b via verified metadata priority over img_a
    df.loc[df["original_filename"] == "bbb___GCREC 2.jpg", "metadata_match_method"] = "direct_leaf_map"
    df.loc[df["original_filename"] == "bbb___GCREC 2.jpg", "leaf_group_id"] = f"{cls0}:::1.0"

    df_dup, summary = detect_exact_duplicates(df)
    by_name = df_dup.set_index("original_filename")

    assert summary["same_label_duplicates_excluded"] == 2
    assert summary["conflicting_label_samples_quarantined"] == 2
    # Metadata-prioritized representative retained
    assert by_name.loc["bbb___GCREC 2.jpg", "inclusion_status"] == "included"
    assert by_name.loc["aaa___GCREC 1.jpg", "exclusion_reason"] == "exact_duplicate_same_label"
    # Encoding-different pixel duplicate detected
    assert by_name.loc["ccc___RS_Erly.B 1.png", "inclusion_status"] == "included"
    assert by_name.loc["ddd___RS_Erly.B 2.bmp", "exclusion_reason"] == "exact_duplicate_same_label"
    # Conflicting-label pair completely quarantined
    assert by_name.loc["eee___X 1.png", "exclusion_reason"] == "exact_duplicate_conflicting_label"
    assert by_name.loc["fff___X 2.png", "exclusion_reason"] == "exact_duplicate_conflicting_label"


def test_perceptual_hash_near_duplicate_candidate_handling(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw" / "color"
    cls0 = EXPECTED_CLASS_NAMES[0]
    p1 = raw_dir / cls0 / "img1.png"
    p2 = raw_dir / cls0 / "img2.png"
    p3 = raw_dir / cls0 / "img3.png"

    # Base image & tiny brightness tweak (near duplicate) vs unrelated noise image
    rng = np.random.default_rng(77)
    base = rng.integers(20, 220, size=(64, 64, 3), dtype=np.uint8)
    p1.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(base, mode="RGB").save(p1, format="PNG")
    tweaked = np.clip(base.astype(np.int16) + 4, 0, 255).astype(np.uint8)
    Image.fromarray(tweaked, mode="RGB").save(p2, format="PNG")
    _make_patterned_image(p3, seed=999, fmt="PNG")

    df = scan_raw_dataset(raw_dir, project_root=tmp_path, max_workers=1)
    df["leaf_group_id"] = ""
    pairs = find_near_duplicate_pairs(df, max_phash_dist=8, chunk_size=2)
    assert len(pairs) == 1
    assert set([pairs.iloc[0]["sample_id_1"], pairs.iloc[0]["sample_id_2"]]) == {
        df.loc[df["original_filename"] == "img1.png", "sample_id"].iloc[0],
        df.loc[df["original_filename"] == "img2.png", "sample_id"].iloc[0],
    }
    sweep = evaluate_near_duplicate_thresholds(df, pairs)
    assert any(row["preset"] == "high_4_6" and row["total_pairs"] == 1 for row in sweep)


def test_metadata_mapping_collision_prevention_and_unresolved(tmp_path: Path) -> None:
    meta_dir = tmp_path / "metadata"
    csv_dir = meta_dir / "filtered_leafmaps"
    csv_dir.mkdir(parents=True)

    # Shared key across Blueberry and Tomato___healthy -> must pick Tomato___healthy only
    leaf_map = {
        "rs_hl 0448": ["Blueberry___healthy:::18.0", "Tomato___healthy:::112.0"],
        "com.g_fl 8310": ["Tomato___Target_Spot:::243.0"],
        "rs_erly.b 6341 (kelsee baranowski's conflicted copy 2015-10-06)": ["Tomato___Early_blight:::2.0"],
    }
    (meta_dir / "leaf-map.json").write_text(json.dumps(leaf_map), encoding="utf-8")

    # CSV-only entry for Bacterial_spot
    with (csv_dir / "Tomato___Bacterial_spot.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File Name", "Leaf #"])
        writer.writerow(["GCREC_Bact.Sp 9999.JPG", "77.0"])

    bundle = load_leaf_metadata(meta_dir)
    df = pd.DataFrame(
        [
            {"original_class_dir": "Tomato___healthy", "original_filename": "u1___RS_HL 0448.JPG"},
            {"original_class_dir": "Tomato___Target_Spot", "original_filename": "u2___Com.G_TgS_FL 8310.JPG"},
            {"original_class_dir": "Tomato___Early_blight", "original_filename": "u3___RS_Erly.B 6341.JPG"},
            {"original_class_dir": "Tomato___Bacterial_spot", "original_filename": "u4___GCREC_Bact.Sp 9999.JPG"},
            {"original_class_dir": "Tomato___healthy", "original_filename": "u5___GH_HL Leaf 259.1.JPG"},
            {"original_class_dir": "Tomato___Tomato_mosaic_virus", "original_filename": "u6___PSU_CG 2169.JPG"},
        ]
    )
    matched, audit = match_leaf_metadata(df, bundle)
    assert matched["metadata_match_method"].tolist() == [
        "direct_leaf_map",
        "verified_alias",
        "verified_alias",
        "verified_csv",
        "verified_filename_group",
        "unresolved",
    ]
    assert matched["leaf_group_id"].tolist() == [
        "Tomato___healthy:::112.0",
        "Tomato___Target_Spot:::243.0",
        "Tomato___Early_blight:::2.0",
        "Tomato___Bacterial_spot:::77.0",
        "fn::gh_hl::leaf_259",
        "",
    ]
    assert audit["alias_collisions_detected"] == 0


def test_union_find_deterministic_split_integrity_and_class_weights() -> None:
    uf = UnionFind(4)
    uf.union(0, 1)
    uf.union(2, 3)
    assert uf.find(0) == uf.find(1)
    assert uf.find(0) != uf.find(2)

    # Build a balanced synthetic 10-class manifest with grouped pairs and singletons
    rows = []
    idx_counter = 1
    for c_idx, cls_name in enumerate(EXPECTED_CLASS_NAMES):
        # Create 10 groups of 2 images each per class = 20 images/class = 200 images total
        for g in range(10):
            for m in range(2):
                sid = f"PV_TOM_{idx_counter:05d}"
                rows.append(
                    {
                        "sample_id": sid,
                        "relative_path": f"data/raw/color/{cls_name}/img_{idx_counter}.jpg",
                        "original_class_dir": cls_name,
                        "class_index": c_idx,
                        "class_label": cls_name,
                        "file_sha256": f"sha_{idx_counter}",
                        "pixel_hash": f"pix_{idx_counter}",
                        "leaf_group_id": f"{cls_name}:::leaf_{g}",
                        "inclusion_status": "included",
                    }
                )
                idx_counter += 1

    df = pd.DataFrame(rows)
    accepted_pairs = pd.DataFrame(
        [
            {
                "sample_id_1": "PV_TOM_00001",
                "sample_id_2": "PV_TOM_00003",
                "same_class": True,
                "phash_dist": 2,
                "dhash_dist": 3,
            }
        ]
    )
    grouped, ug_summary = build_unified_groups(df, accepted_pairs)
    assert ug_summary["final_unified_groups_count"] == 99  # 100 leaf groups minus 1 merged edge

    split_df = assign_stratified_group_splits(grouped)
    train_df = split_df[split_df["split"] == "train"]
    val_df = split_df[split_df["split"] == "val"]
    test_df = split_df[split_df["split"] == "test"]

    checks = verify_split_integrity(
        full_manifest_df=grouped,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        accepted_pairs_df=accepted_pairs,
        expected_num_classes=10,
    )
    assert checks["all_hard_checks_passed"] is True

    # Class weights must depend ONLY on train_df
    weights_payload = compute_train_class_weights(train_df, build_class_mapping_records())
    n_train = len(train_df)
    for rec in weights_payload["weights"]:
        expected_w = round(n_train / (10 * rec["train_count"]), 6)
        assert rec["class_weight"] == pytest.approx(expected_w, abs=1e-6)


def test_dataset_loading_and_transforms(tmp_path: Path) -> None:
    img1 = tmp_path / "data" / "raw" / "color" / EXPECTED_CLASS_NAMES[0] / "a.jpg"
    img2 = tmp_path / "data" / "raw" / "color" / EXPECTED_CLASS_NAMES[1] / "b.jpg"
    _make_patterned_image(img1, seed=101, fmt="JPEG", size=(256, 256))
    _make_patterned_image(img2, seed=102, fmt="JPEG", size=(256, 256))

    manifest_df = pd.DataFrame(
        [
            {"relative_path": img1.relative_to(tmp_path).as_posix(), "class_index": 0},
            {"relative_path": img2.relative_to(tmp_path).as_posix(), "class_index": 1},
        ]
    )

    eval_ds = TomatoLeafDataset(
        manifest_df,
        transform=get_eval_transforms(160),
        project_root=tmp_path,
    )
    x_eval_a, lbl_a = eval_ds[0]
    x_eval_b, _ = eval_ds[0]
    assert x_eval_a.shape == (3, 160, 160)
    assert x_eval_a.dtype == torch.float32
    assert lbl_a == 0
    assert torch.equal(x_eval_a, x_eval_b)

    torch.manual_seed(42)
    train_ds = TomatoLeafDataset(
        manifest_df,
        transform=get_transforms_for_model("mobilenet_v3_small", "train"),
        project_root=tmp_path,
    )
    x_tr_a, _ = train_ds[0]
    x_tr_b, _ = train_ds[0]
    assert x_tr_a.shape == (3, 224, 224)
    assert not torch.equal(x_tr_a, x_tr_b)
