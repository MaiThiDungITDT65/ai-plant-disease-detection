"""Phase 3 CLI entry point for baseline, benchmarking, training, and model selection."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BATCH_SIZE,
    CLASS_MAPPING_PATH,
    MANIFESTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
)
from src.metrics import evaluate_majority_baseline
from src.trainer import (
    TRAINING_OUTPUTS_DIR,
    TrainRunConfig,
    finalize_phase3_comparison_and_selection,
    run_real_training_benchmark,
    train_model_run,
    verify_frozen_protocol,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and validate plant disease classification models.")
    parser.add_argument(
        "--model",
        required=True,
        choices=["mobilenet_v3_small", "custom_cnn", "baseline", "benchmark", "finalize"],
        help="Target action or model architecture.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=["frozen", "finetune", "scratch"],
        help="Training stage ('frozen'/'finetune' for mobilenet_v3_small; 'scratch' for custom_cnn).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU intra-op threads.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override classifier/primary learning rate.",
    )
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=1e-4,
        help="Learning rate for unfrozen MobileNetV3-Small feature blocks in Stage 2.",
    )
    parser.add_argument(
        "--classifier-lr",
        type=float,
        default=None,
        help="Learning rate for classification head (defaults: 1e-3 Stage 1 / Custom CNN; 3e-4 Stage 2).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Deterministic random seed.")
    parser.add_argument("--resume", action="store_true", help="Resume from last resumable checkpoint.")
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Optional checkpoint path to initialize Stage 2 fine-tuning.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TRAINING_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cli_command = "python " + " ".join(shlex.quote(a) for a in sys.argv)

    if args.model == "baseline":
        verify_frozen_protocol()
        res = evaluate_majority_baseline(
            train_manifest=MANIFESTS_DIR / "train.csv",
            val_manifest=MANIFESTS_DIR / "val.csv",
            class_mapping_path=CLASS_MAPPING_PATH,
        )
        out_path = TRAINING_OUTPUTS_DIR / "majority_baseline_validation.json"
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Majority baseline validation saved -> {out_path}")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.model == "benchmark":
        res = run_real_training_benchmark()
        print(f"Real training benchmark saved -> {TRAINING_OUTPUTS_DIR / 'training_benchmark.json'}")
        return

    if args.model == "finalize":
        summary = finalize_phase3_comparison_and_selection()
        print("Phase 3 comparison, model selection, curves, and reload verification completed.")
        print(json.dumps(summary["final_model_selection"], indent=2, ensure_ascii=False))
        return

    if args.model == "mobilenet_v3_small":
        stage = args.stage or "frozen"
        if stage not in {"frozen", "finetune"}:
            raise ValueError("mobilenet_v3_small requires --stage frozen or --stage finetune.")

        if stage == "frozen":
            epochs = args.epochs if args.epochs is not None else 5
            patience = args.patience if args.patience is not None else 3
            cls_lr = args.learning_rate or args.classifier_lr or 1e-3
            run_name = "mobilenet_frozen"
            best_ckpt = MODELS_DIR / "mobilenet_v3_small_stage1_best.pt"
            hist_csv = TRAINING_OUTPUTS_DIR / "mobilenet_frozen_history.csv"
            cfg_json = TRAINING_OUTPUTS_DIR / "mobilenet_frozen_config.json"
            init_from = None
        else:
            epochs = args.epochs if args.epochs is not None else 10
            patience = args.patience if args.patience is not None else 3
            cls_lr = args.learning_rate or args.classifier_lr or 3e-4
            run_name = "mobilenet_finetune"
            best_ckpt = MODELS_DIR / "mobilenet_v3_small_stage2_best.pt"
            hist_csv = TRAINING_OUTPUTS_DIR / "mobilenet_finetune_history.csv"
            cfg_json = TRAINING_OUTPUTS_DIR / "mobilenet_config.json"
            init_from = args.init_from or str(MODELS_DIR / "mobilenet_v3_small_stage1_best.pt")

        cfg = TrainRunConfig(
            model_name="mobilenet_v3_small",
            stage=stage,
            run_name=run_name,
            epochs=epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_threads=args.threads,
            backbone_lr=args.backbone_lr,
            classifier_lr=cls_lr,
            weight_decay=args.weight_decay,
            patience=patience,
            seed=args.seed,
            init_from=init_from,
            cli_command=cli_command,
        )
        summary = train_model_run(
            cfg=cfg,
            best_checkpoint_path=best_ckpt,
            history_csv_path=hist_csv,
            config_json_path=cfg_json,
            resume=args.resume,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.model == "custom_cnn":
        stage = args.stage or "scratch"
        if stage != "scratch":
            raise ValueError("custom_cnn only supports --stage scratch.")
        epochs = args.epochs if args.epochs is not None else 15
        patience = args.patience if args.patience is not None else 4
        lr = args.learning_rate or args.classifier_lr or 1e-3

        cfg = TrainRunConfig(
            model_name="custom_cnn",
            stage="scratch",
            run_name="custom_cnn",
            epochs=epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_threads=args.threads,
            backbone_lr=lr,
            classifier_lr=lr,
            weight_decay=args.weight_decay,
            patience=patience,
            seed=args.seed,
            cli_command=cli_command,
        )
        summary = train_model_run(
            cfg=cfg,
            best_checkpoint_path=MODELS_DIR / "custom_cnn_best.pt",
            history_csv_path=TRAINING_OUTPUTS_DIR / "custom_cnn_history.csv",
            config_json_path=TRAINING_OUTPUTS_DIR / "custom_cnn_config.json",
            resume=args.resume,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
