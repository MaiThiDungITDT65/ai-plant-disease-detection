"""CLI entry point for Phase 6.5B mixed-domain MobileNetV3-Small V2 training & selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RANDOM_SEED
from src.domain_adaptation import (
    _resolve_reproduction_dirs,
    benchmark_v2_cpu_training,
    evaluate_and_freeze_v1_val_baseline,
    run_v2_domain_adaptation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mixed-domain fine-tuning of MobileNetV3-Small V2 from frozen V1 on CPU."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Maximum V2 fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU intra-op threads.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Deterministic random seed.")
    parser.add_argument("--backbone-lr", type=float, default=5e-5, help="LR for unfrozen features[10..12].")
    parser.add_argument("--classifier-lr", type=float, default=1.5e-4, help="LR for classifier head.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience.")
    parser.add_argument("--resume", action="store_true", help="Resume from last V2 checkpoint.")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Run frozen checks, 1024px cache, V1 validation baseline, and short CPU benchmark only.",
    )
    parser.add_argument(
        "--reproduction-mode",
        action="store_true",
        help="Opt in to isolated reproduction mode using locally reproduced V1 checkpoint provenance instead of hardcoded original hashes.",
    )
    parser.add_argument(
        "--reproduction-run-id",
        type=str,
        default=None,
        help="Run identifier for isolated reproduction outputs under outputs/reproductions/<id>/ and models/reproductions/<id>/.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional isolated reproduction output directory (must not overwrite outputs/domain_adaptation).",
    )
    parser.add_argument(
        "--parent-v1-checkpoint",
        type=str,
        default=None,
        help="Path to locally reproduced V1 MobileNetV3-Small checkpoint (.pt) in reproduction mode.",
    )
    parser.add_argument(
        "--v1-selection-json",
        type=str,
        default=None,
        help="Optional local V1 model_selection.json whose checkpoint_sha256 must match --parent-v1-checkpoint.",
    )
    parser.add_argument(
        "--expected-parent-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 of --parent-v1-checkpoint in reproduction mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.prepare_only:
        baseline_out = None
        bench_out = None
        if args.reproduction_mode:
            _, da_train_dir, _, _, _ = _resolve_reproduction_dirs(
                reproduction_run_id=args.reproduction_run_id,
                output_dir=args.output_dir,
            )
            baseline_out = da_train_dir / "v1_validation_baseline.json"
            bench_out = da_train_dir / "v2_training_benchmark.json"
        baseline = evaluate_and_freeze_v1_val_baseline(
            reproduction_mode=args.reproduction_mode,
            parent_v1_checkpoint=args.parent_v1_checkpoint,
            expected_parent_sha256=args.expected_parent_sha256,
            v1_selection_json=args.v1_selection_json,
            out_path=baseline_out,
        )
        print("=== V1 VALIDATION BASELINE FROZEN ===")
        print(json.dumps({k: v for k, v in baseline.items() if k != "plantdoc_val"}, indent=2))
        print("PD Val metrics:", {k: v for k, v in baseline["plantdoc_val"].items() if k != "per_class"})
        bench = benchmark_v2_cpu_training(
            threads=args.threads,
            batch_size=args.batch_size,
            parent_v1_checkpoint=args.parent_v1_checkpoint,
            out_path=bench_out,
        )
        print("\n=== V2 CPU TRAINING BENCHMARK ===")
        print(json.dumps(bench, indent=2))
        return

    cli_str = " ".join(["python", "train_domain_adaptation.py", *sys.argv[1:]])
    res = run_v2_domain_adaptation(
        epochs=args.epochs,
        batch_size=args.batch_size,
        threads=args.threads,
        num_workers=args.num_workers,
        seed=args.seed,
        backbone_lr=args.backbone_lr,
        classifier_lr=args.classifier_lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        resume=args.resume,
        cli_command=cli_str,
        reproduction_mode=args.reproduction_mode,
        parent_v1_checkpoint=args.parent_v1_checkpoint,
        expected_parent_sha256=args.expected_parent_sha256,
        v1_selection_json=args.v1_selection_json,
        reproduction_run_id=args.reproduction_run_id,
        output_dir=args.output_dir,
    )
    print("\n=== V2 CHECKPOINT SELECTION & FROZEN DEPLOYMENT DECISION ===")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
