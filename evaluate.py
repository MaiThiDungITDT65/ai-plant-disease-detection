"""Phase 4 CLI entry point for held-out test evaluation, Grad-CAM audit, and CPU benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import EVAL_OUTPUTS_DIR, run_phase4_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 held-out test evaluation, Grad-CAM verification, and CPU benchmark."
    )
    parser.parse_args()
    summary = run_phase4_evaluation()
    print(f"Phase 4 evaluation completed -> {EVAL_OUTPUTS_DIR / 'evaluation_summary.json'}")
    print(json.dumps(summary["model_comparison"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
