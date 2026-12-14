# Dataset Audit Report — Phase 2

## 1. Source, Version & Scope

- **Dataset:** PlantVillage — Original Color/RGB Tomato Leaf Subset (`raw/color/Tomato___*`)
- **Upstream Repository:** https://github.com/spMohanty/PlantVillage-Dataset.git (`master` branch)
- **Verified Commit SHA:** `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`
- **License & Citation:** `CC BY-SA 3.0` (per upstream `README_HF.md`; repository root has no standalone `LICENSE` file). Citation: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016), *Frontiers in Plant Science*, Vol. 7, DOI `10.3389/fpls.2016.01419`.
- **Redistribution Policy:** Raw images (`data/raw/`) remain excluded from Git. Derivative sample grids (`sample_grid.png`, `augmentation_examples.png`, `near_duplicate_candidates.png`) retain explicit PlantVillage attribution and should be reviewed prior to public GitHub publication.

---

## 2. Full Dataset Inventory & Validation

All `18,160` files under `data/raw/color/` were inspected (`scripts/prepare_dataset.py` + `src/data_processing.py`) without modifying or deleting any raw image:

- **Original Image Count:** `18,160`
- **Readable & Valid Images:** `18,160` (`100.00%`)
- **Corrupted / Empty / Invalid-Dimension / Unexpected-Class Images:** `0`
- **Observed Dimensions & Color Mode (all `18,160` images):** `256x256` (`100.00%`), `RGB` (`100.00%`)
- **File Extensions:** `.JPG` (`18,006`), `.jpg` (`153`), `.jpeg` (`1`)
- **Clean Retained File Size Stats:** min `3.36 KiB`, median `15.51 KiB`, mean `15.49 KiB`, max `28.10 KiB`

---

## 3. Leaf-Group Metadata Reconciliation

Three metadata sources were audited and reconciled (`load_leaf_metadata`, `match_leaf_metadata`):
1. `data/raw/metadata/leaf-map.json` (`40,328` total keys across all crops).
2. Nine class-specific CSVs in `data/raw/metadata/filtered_leafmaps/Tomato___*.csv` (`12,820` total rows; `0` rows missing from `leaf-map.json`; `0` conflicts with `leaf-map.json`).
3. Original image filenames.

**Collision Prevention Rule:** `321` keys in `leaf-map.json` touching Tomato also map to other crops (e.g., `rs_hl 0448` maps to both `Blueberry___healthy:::18.0` and `Tomato___healthy:::112.0`). All lookups strictly require entries starting with `<original_class_dir>:::`, resulting in `0` alias collisions and `0` contradictory assignments.

| Match Method | Images | Coverage (%) | Distinct Leaf Groups | Notes |
|---|---:|---:|---:|---|
| `direct_leaf_map` | 11,411 | 62.84% | 2,854 | Exact normalized stem match in `leaf-map.json` |
| `verified_alias` | 1,405 | 7.74% | 352 | `Tomato___Target_Spot` (`Com.G_TgS_FL` -> `com.g_fl`, `1,404`) + `Tomato___Early_blight` conflicted copy (`RS_Erly.B 6341`, `1`) |
| `verified_csv` | 0 | 0.00% | 0 | Covered completely by `leaf-map.json` |
| `verified_filename_group` | 1,579 | 8.69% | 1,070 | Verified `GH_HL Leaf <N>` (`590` in `healthy`, `2` in `Late_blight`) and `GHLB* Leaf <N>` (`987` in `Late_blight`) |
| **Total Resolved** | **14,395** | **79.27%** | **4,276** | *(4,275 distinct groups retained after exact dedup)* |
| `unresolved` | 3,765 | 20.73% | — | `TYLCV` (`2,619`), `Septoria_leaf_spot` (`771`), `Tomato_mosaic_virus` (`373`), `healthy` (`2`: `CG1`, `2700323949_95aa2eaa01_o`) |

**Cross-Class Filename Group Finding:** Two `GH_HL Leaf` pairs share leaf numbers across `Tomato___Late_blight` and `Tomato___healthy`: `fn::gh_hl::leaf_170` (`PV_TOM_04731` & `PV_TOM_17439`) and `fn::gh_hl::leaf_173` (`PV_TOM_04638` & `PV_TOM_16695`). Both pairs are preserved as-is without altering original labels and kept together within single splits (`UG_01638` in `val`, `UG_01609` in `test`).

---

## 4. Exact & Near-Duplicate Audit

### Exact Duplicates (`file_sha256` and `pixel_hash`)
- **Same-Label Exact Duplicate Clusters:** `14` clusters (`28` images total; `14` excess duplicates excluded, `14` deterministic representatives retained: `8` excluded in `Tomato___Late_blight`, `6` excluded in `Tomato___healthy`). All `14` clusters had identical `file_sha256` and `pixel_hash` (`0` encoding-only exact pixel duplicates).
- **Conflicting-Label Exact Duplicate Clusters:** `0` (`0` quarantined).
- **Representative Selection Rule:** Highest metadata reliability rank (`direct_leaf_map` > `verified_alias` > `verified_csv` > `verified_filename_group` > `unresolved`), breaking ties by lexicographically smallest `relative_path`.

### Near-Duplicate Audit (Vectorized pHash + dHash)
Across all `18,146` retained images, vectorized chunked XOR + popcount Hamming search found `2,119` candidate pairs with `pHash <= 8`. Candidate threshold sweep:

| Preset | Max pHash | Max dHash | Total Pairs | Same-Class | Cross-Class | Clusters | Max Cluster Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `strict_0_2` | 0 | 2 | 0 | 0 | 0 | 0 | 1 |
| `high_2_4` | 2 | 4 | 0 | 0 | 0 | 0 | 1 |
| **`high_4_6` (Selected)** | **4** | **6** | **6** | **6** | **0** | **6** | **2** |
| `moderate_6_8` | 6 | 8 | 61 | 60 | 1 | 58 | 3 |
| `broad_8_10` | 8 | 10 | 241 | 225 | 16 | 204 | 7 |

Visual inspection (`outputs/plots/near_duplicate_candidates.png`) confirmed:
- Cross-class `pHash == 4` pairs have `dHash >= 14` and depict genuinely distinct leaves against similar studio backgrounds.
- Accepted `pHash <= 4 & dHash <= 6` pairs (`6` pairs, all in `Tomato___Tomato_Yellow_Leaf_Curl_Virus`) are genuine photographs of the same physical leaf that lacked `leaf-map.json` entries. All `6` pairs were grouped together in unified grouping and retained (not discarded).
- Boundary pairs (`pHash <= 8`, `2,113` non-accepted pairs) are preserved in `outputs/near_duplicate_audit.csv` for transparency.

---

## 5. Unified Grouping & Frozen 70 / 15 / 15 Splits

Union-Find combined `4,275` retained verified leaf groups and `6` accepted near-duplicate pairs into **`8,035` final unified groups** (`18,146` clean retained images):

- **Verified Leaf Groups (`verified_leaf_group`):** `4,274` groups (`14,378` images)
- **Mixed Leaf + Near-Duplicate (`mixed_leaf_and_duplicate`):** `1` group (`3` images)
- **Duplicate-Derived Only (`duplicate_derived_group`):** `5` groups (`10` images)
- **Unresolved Singletons (`unresolved_singleton`):** `3,755` groups (`3,755` images — singleton split units, NOT verified unique physical leaves)
- **Largest Unified Group:** `UG_00796` (`17` images, `Tomato___Late_blight` time-series leaf)

Deterministic chi-square stratified group allocation (`seed=42`, `data/manifests/train.csv`, `val.csv`, `test.csv`):
- **Train:** `12,699` images (`69.98%`, `5,624` unified groups)
- **Validation:** `2,724` images (`15.01%`, `1,207` unified groups)
- **Test:** `2,723` images (`15.01%`, `1,204` unified groups)

### Hard Leakage & Integrity Audit (`outputs/leakage_audit_report.json`)
- Overlap across `(train, val, test)` for `sample_id`, `relative_path`, `file_sha256`, `pixel_hash`, verified `leaf_group_id`, `unified_group_id`, and accepted near-duplicate edges: **`0`** across all checks.
- All `10` classes present in every split (`69.75%–70.10%` train, `14.95%–15.13%` val, `14.80%–15.13%` test).
- Excluded samples in splits: `0`. Exact count reconciliation: `True`.
- Ambiguous boundary pairs (`pHash <= 6`: `149` cross-split pairs; `pHash <= 8`: `990` cross-split pairs) remain unmerged by design to prevent false giant components.

---

## 6. Known Limitations

1. **Incomplete Physical-Leaf Metadata:** `3,765` original images (`20.73%`, including all `373` `Tomato___Tomato_mosaic_virus` images and `2,619` `TYLCV` images) lack verified physical-leaf IDs. While exact and high-confidence near-duplicates among them were grouped, **complete physical-leaf independence cannot be guaranteed** for unresolved subsets.
2. **Controlled Studio Background:** PlantVillage images were photographed under controlled laboratory/studio lighting on detached leaves; model generalization to field conditions is out of scope.
3. **Class Imbalance:** Clean retained counts range from `5,357` (`TYLCV`) down to `373` (`Tomato___Tomato_mosaic_virus`, ratio `14.36x`).
