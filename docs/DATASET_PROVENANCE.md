# Dataset Provenance & Initial Inventory (Phase 1)

## 1. Source & Acquisition Metadata

- **Dataset:** PlantVillage — Tomato RGB/Color Subset Only
- **Upstream Repository:** https://github.com/spMohanty/PlantVillage-Dataset.git
- **Branch:** `master`
- **Verified Commit SHA:** `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`
- **Acquisition Timestamp (UTC):** `2026-12-14T03:59:23.781637+00:00`
- **Acquisition Method:** Incremental Git sparse checkout (`scripts/download_dataset.py`) fetching only the 10 `raw/color/Tomato___*` directories plus upstream metadata (`leaf-map.json`, `CITATION.cff`, `README.md`, `README_HF.md`, and `leaf_grouping/filtered_leafmaps/Tomato___*.csv`). Grayscale and segmented derivatives were explicitly excluded.
- **Provenance Artifact:** `data/dataset_provenance.json`

### Metadata SHA-256 Checksums

- `leaf-map.json`: `3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b`
- `CITATION.cff`: `f3f5f112ef9d6b24b095c413d3e3e4364ee33384775de5d21fd199fa6f682ad3`
- `README.md`: `2a034a168ceae23facb6869b7309a255f2b4e5204ca4ae7431ad5f7fe4f64e1e`
- `README_HF.md`: `dc70d48f21e142ae9f82070607a6cbf9f761c91446c3edc4b0a752737115be02`

---

## 2. Citation & Redistribution Conditions

- **License Note:** `CC BY-SA 3.0` as declared in the upstream `README_HF.md` metadata header. Note that the upstream GitHub repository root does not contain a standalone `LICENSE` file.
- **Redistribution Policy:** Raw dataset images under `data/raw/` are excluded from Git tracking via `.gitignore` and are not redistributed inside this code repository.
- **Required Citation:**

```bibtex
@article{Mohanty_Hughes_Salathé_2016,
    title   = {Using deep learning for image-based plant disease detection},
    volume  = {7},
    DOI     = {10.3389/fpls.2016.01419},
    journal = {Frontiers in Plant Science},
    author  = {Mohanty, Sharada P. and Hughes, David P. and Salathé, Marcel},
    year    = {2016},
    month   = {Sep}
}
```

---

## 3. Actual Class Inventory

- **Total Class Directories:** `10` (0 missing, 0 unexpected)
- **Total Images:** `18,160`
- **Total Raw Size:** `287,949,515` bytes (`274.61 MB`)
- **File Extensions:** `.JPG` (`18,006`), `.jpg` (`153`), `.jpeg` (`1`)
- **Class Imbalance Ratio (max / min):** `5,357 / 373 = 14.36x`

| Class Directory | Image Count | Share (%) |
|---|---:|---:|
| `Tomato___Bacterial_spot` | 2,127 | 11.71% |
| `Tomato___Early_blight` | 1,000 | 5.51% |
| `Tomato___Late_blight` | 1,909 | 10.51% |
| `Tomato___Leaf_Mold` | 952 | 5.24% |
| `Tomato___Septoria_leaf_spot` | 1,771 | 9.75% |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 1,676 | 9.23% |
| `Tomato___Target_Spot` | 1,404 | 7.73% |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5,357 | 29.50% |
| `Tomato___Tomato_mosaic_virus` | 373 | 2.05% |
| `Tomato___healthy` | 1,591 | 8.76% |
| **Total** | **18,160** | **100.00%** |

---

## 4. Representative Readability & Format Check

- **Sampling Strategy:** Deterministic sample of 30 images per class (`random.Random(42)`), totaling `300` images.
- **Full Decode Check (`PIL.Image.open` + `.load()`):** `300 / 300` succeeded (`0` read errors).
- **Dimensions Observed:** `256x256` (`300 / 300`).
- **Color Modes Observed:** `RGB` (`300 / 300`).
- *(Full 18,160-image readability, exact hash duplicate, and perceptual hash near-duplicate audits will be executed in Phase 2.)*

---

## 5. Leaf-Group Metadata & Leakage-Control Assessment

- **Available Upstream Metadata:**
  - `leaf-map.json` (`40,328` total entries across PlantVillage)
  - `leaf_grouping/filtered_leafmaps/Tomato___*.csv` (`9` of `10` Tomato classes; `Tomato___Tomato_mosaic_virus.csv` is absent upstream)
- **Original Train/Test Manifests:** The raw Tomato color subset has no official deep-learning train/val/test split manifest (`data_distribution_for_SVM` upstream is a legacy SVM split only and was not used).
- **Observed `leaf-map.json` Coverage Across the 18,160 Tomato Images:**
  - **Exact stem match:** `11,411 / 18,160` (`62.84%`).
  - **Verified Target Spot prefix alias (`com.g_tgs_fl ` -> `com.g_fl `):** recovers all `1,404` `Tomato___Target_Spot` images (`351` distinct leaf groups), raising verified `leaf-map.json` coverage to **`12,815 / 18,160` (`70.57%`)** across **`3,250`** distinct Tomato leaf groups.
  - **Unmatched images:** **`5,345 / 18,160` (`29.43%`)** lack entries in `leaf-map.json`:
    - `Tomato___Tomato_mosaic_virus`: `373 / 373` unmatched (`psu_cg` prefix; absent from `leaf-map.json` and `filtered_leafmaps/`)
    - `Tomato___Tomato_Yellow_Leaf_Curl_Virus`: `2,619 / 5,357` unmatched (`uf.grc_ylcv_lab` prefix)
    - `Tomato___Late_blight`: `989 / 1,909` unmatched (`ghlb2 leaf`, `ghlb2es leaf`, `ghlb_ps leaf ...`)
    - `Tomato___Septoria_leaf_spot`: `771 / 1,771` unmatched (`jr_sept.l.s`, `keller.st_cg`)
    - `Tomato___healthy`: `592 / 1,591` unmatched (`gh_hl leaf`, `cg1`, `2700323949_95aa2eaa01_o`)
    - `Tomato___Early_blight`: `1 / 1,000` unmatched (upstream conflicted-copy key in `leaf-map.json`)
- **Phase 2 Implications:** Because `29.43%` of Tomato images lack `leaf-map.json` identifiers, Phase 2 must combine `leaf-map.json` groups (including the verified Target Spot alias), exact/near-duplicate perceptual hash clusters, and any verifiable filename leaf-ID patterns (e.g., `gh_hl leaf` / `ghlb2 leaf`), while honestly reporting any remaining unresolved leaf identities rather than claiming 100% physical-leaf isolation.
