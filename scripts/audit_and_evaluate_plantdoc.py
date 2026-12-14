"""Run Phase 6.5A external PlantDoc audit, V1 baseline evaluation, and Val robustness diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.external_evaluation import (
    analyze_overconfidence_and_thresholds,
    evaluate_v1_on_plantdoc,
    run_external_plantdoc_audit,
    run_plantvillage_val_robustness,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run external PlantDoc audit, V1 baseline evaluation, and PlantVillage Val robustness diagnostics."
    )
    parser.parse_args()
    print("=== 1. PLANTDOC DATA AUDIT & LEAKAGE-FREE SPLITTING ===")
    audit_res = run_external_plantdoc_audit()
    compact_audit = {
        k: v
        for k, v in audit_res.items()
        if k not in {"exact_duplicate_clusters_sample", "near_duplicate_edges", "plantvillage_near_overlap_pairs"}
    }
    print(json.dumps(compact_audit, indent=2, ensure_ascii=False))

    print("\n=== 2. FROZEN V1 EXTERNAL BASELINE EVALUATION (PLANTDOC TEST) ===")
    eval_res = evaluate_v1_on_plantdoc()
    print(json.dumps(eval_res, indent=2, ensure_ascii=False))

    print("\n=== 3. OVERCONFIDENCE & 0.70 THRESHOLD ANALYSIS ===")
    oc_res = analyze_overconfidence_and_thresholds()
    print(json.dumps(oc_res, indent=2, ensure_ascii=False))

    print("\n=== 4. BOUNDED ROBUSTNESS DIAGNOSTIC (PLANTVILLAGE VAL N=100) ===")
    rob_res = run_plantvillage_val_robustness()
    print(json.dumps(rob_res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
