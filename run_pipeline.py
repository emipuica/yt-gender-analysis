"""One-command pipeline runner for the YouTube gender engagement analysis.

Runs the analysis phases in order, each reading the previous phase's outputs:

    Phase 2  preprocessing & EDA      (src.preprocessor)
    Phase 3  feature engineering      (src.features)
    Phase 4  ML modeling              (src.models)
    Phase 5  result visualizations    (src.visualizer)

Phase 1 (data collection) is **not** run by default because it consumes YouTube
API quota and requires a valid API key; pass ``--collect`` to include it.

Usage:
    python run_pipeline.py                 # phases 2-5 on already-collected data
    python run_pipeline.py --collect       # phases 1-5 (re-collects from YouTube)
    python run_pipeline.py --from features  # resume from a given phase onward

Each phase checks that its required input exists and stops with a clear message
if a prior phase has not been run.
"""

from __future__ import annotations

import argparse
import sys
import time

import config


# Ordered phase registry: key -> (human label, callable).
def _phase_collect() -> None:
    from src.collector import run_collection
    run_collection()


def _phase_preprocess() -> None:
    from src.preprocessor import run_preprocessing
    run_preprocessing()


def _phase_features() -> None:
    from src.features import run_feature_engineering
    run_feature_engineering()


def _phase_models() -> None:
    from src.models import run_all
    run_all()


def _phase_visualize() -> None:
    from src.visualizer import generate_all
    generate_all()


PHASES: list[tuple[str, str, "callable"]] = [
    ("collect", "Phase 1 — Data collection", _phase_collect),
    ("preprocess", "Phase 2 — Preprocessing & EDA", _phase_preprocess),
    ("features", "Phase 3 — Feature engineering", _phase_features),
    ("models", "Phase 4 — ML modeling", _phase_models),
    ("visualize", "Phase 5 — Result visualizations", _phase_visualize),
]
PHASE_KEYS = [key for key, _, _ in PHASES]


def main(argv: list[str] | None = None) -> int:
    """Parse args and run the selected pipeline phases in order.

    Args:
        argv: Optional argument list (defaults to ``sys.argv``).

    Returns:
        Process exit code (0 on success, 1 if a phase failed).
    """
    parser = argparse.ArgumentParser(description="Run the analysis pipeline end to end.")
    parser.add_argument(
        "--collect", action="store_true",
        help="also run Phase 1 data collection (consumes YouTube API quota).",
    )
    parser.add_argument(
        "--from", dest="from_phase", choices=PHASE_KEYS, default=None,
        help="start from this phase onward (default: preprocess, or collect with --collect).",
    )
    args = parser.parse_args(argv)

    if args.from_phase is not None:
        start = PHASE_KEYS.index(args.from_phase)
    else:
        start = 0 if args.collect else PHASE_KEYS.index("preprocess")

    selected = PHASES[start:]
    print("Pipeline plan:", " -> ".join(label for _, label, _ in selected))

    overall_start = time.perf_counter()
    for key, label, fn in selected:
        print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
        phase_start = time.perf_counter()
        try:
            fn()
        except FileNotFoundError as exc:
            print(f"\n[STOP] {label} is missing an input:\n{exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # surface any phase failure clearly
            print(f"\n[ERROR] {label} failed: {exc}", file=sys.stderr)
            return 1
        print(f"\n[OK] {label} done in {time.perf_counter() - phase_start:.1f}s")

    print(f"\n{'=' * 70}\nPipeline complete in {time.perf_counter() - overall_start:.1f}s")
    print(f"Results in: {config.RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
