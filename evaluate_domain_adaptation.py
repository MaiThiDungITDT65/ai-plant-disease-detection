"""CLI entry point for retrospective Phase 6.5B V2 evaluation after deployment selection is frozen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.domain_adaptation_eval import run_final_v2_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen V2 checkpoint on held-out PlantVillage & PlantDoc tests."
    )
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU intra-op threads.")
    parser.add_argument(
        "--reproduction-mode",
        action="store_true",
        help="Evaluate locally reproduced V1/V2 checkpoints into isolated reproduction directory without touching original results.",
    )
    parser.add_argument(
        "--reproduction-run-id",
        type=str,
        default=None,
        help="Run identifier matching outputs/reproductions/<id>/domain_adaptation/.",
    )
    parser.add_argument(
        "--reproduction-dir",
        type=str,
        default=None,
        help="Explicit isolated reproduction directory (must not equal outputs/domain_adaptation).",
    )
    parser.add_argument(
        "--parent-v1-checkpoint",
        type=str,
        default=None,
        help="Path to locally reproduced parent V1 checkpoint (.pt).",
    )
    parser.add_argument(
        "--v2-checkpoint",
        type=str,
        default=None,
        help="Optional path to locally reproduced V2 checkpoint (.pt).",
    )
    parser.add_argument(
        "--v1-selection-json",
        type=str,
        default=None,
        help="Optional local V1 model_selection.json for SHA-256 provenance check.",
    )
    parser.add_argument(
        "--expected-parent-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 of --parent-v1-checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_final_v2_evaluation(
        threads=args.threads,
        reproduction_mode=args.reproduction_mode,
        reproduction_dir=args.reproduction_dir,
        reproduction_run_id=args.reproduction_run_id,
        parent_v1_checkpoint=args.parent_v1_checkpoint,
        v2_checkpoint=args.v2_checkpoint,
        expected_parent_sha256=args.expected_parent_sha256,
        v1_selection_json=args.v1_selection_json,
    )
    print(json.dumps(
        {
            "v2_checkpoint_sha256": summary["v2_checkpoint_sha256"],
            "selected_deployment_version": summary["deployment_decision"]["selected_deployment_version"],
            "comparison_table": summary["comparison_table"],
            "paired_analysis": summary["paired_analysis"],
            "temperature_scaling_T": summary["temperature_scaling"]["fitted_temperature"],
            "gradcam_hooks_remaining": summary["gradcam_verification"]["hooks_remaining"],
            "cpu_e2e_bs1_mean_ms": summary["inference_benchmark"]["end_to_end_classification_bs1"]["mean_ms"],
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
