"""
train.py
========
Main execution script for the Titanic Passenger Survival ensemble pipeline.

Usage
-----
    python train.py --train_path data/train.csv \\
                    --test_path  data/test.csv  \\
                    --output_dir models/         \\
                    --optuna_trials 50           \\
                    --n_folds 5                  \\
                    --log_level INFO

Outputs
-------
- models/xgboost_model.joblib
- models/lightgbm_model.joblib
- models/catboost_model.joblib
- models/preprocessor.joblib
- models/trainer_meta.joblib
- models/submission.csv
- logs/train_<timestamp>.log
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# ── Local imports ─────────────────────────────────────────────────────────────
# Ensure project root is on sys.path when invoked directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import (
    DataValidationError,
    EnsembleMetrics,
    TitanicDataPreprocessor,
    TitanicTrainer,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
_LOG_FILE = LOG_DIR / f"train_{_TIMESTAMP}.log"

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure root logger with both console and rotating file handlers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(_FORMATTER)
    console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # File handler
    file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(_FORMATTER)
    file_handler.setLevel(logging.DEBUG)  # Always write DEBUG to file

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Titanic Survival — Production ML Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default="data/train.csv",
        help="Path to the training CSV file.",
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="data/test.csv",
        help="Path to the test CSV file (for Kaggle submission generation).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Directory to save trained model artefacts.",
    )
    parser.add_argument(
        "--optuna_trials",
        type=int,
        default=30,
        help="Number of Optuna trials per base learner.",
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of stratified K-fold splits.",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Global random seed for reproducibility.",
    )
    parser.add_argument(
        "--blend_weights",
        type=float,
        nargs=3,
        default=None,
        metavar=("W_XGB", "W_LGBM", "W_CAT"),
        help=(
            "Optional manual blend weights [xgb, lgbm, cat] that sum to 1. "
            "If not provided, weights are optimised on OOF predictions."
        ),
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging verbosity.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_data(path: str) -> pd.DataFrame:
    """Load CSV data with basic validation."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Data file not found: {path!r}. "
            "Download the Titanic dataset from https://www.kaggle.com/c/titanic/data"
        )
    df = pd.read_csv(p)
    logger.info("Loaded '%s' — shape: %s", p.name, df.shape)
    return df


def validate_train_data(df: pd.DataFrame) -> None:
    """Perform basic schema validation on training data."""
    required = {"Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
                "Parch", "Ticket", "Fare", "Cabin", "Embarked"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise DataValidationError(
            f"Training CSV is missing columns: {missing_cols}"
        )
    if df["Survived"].isnull().any():
        raise DataValidationError("'Survived' column contains null values.")
    survival_values = set(df["Survived"].unique())
    if not survival_values.issubset({0, 1}):
        raise DataValidationError(
            f"'Survived' must be binary (0/1). Found values: {survival_values}"
        )
    logger.info(
        "Training data validated. Survival rate: %.2f%%",
        df["Survived"].mean() * 100,
    )


# ---------------------------------------------------------------------------
# Artefact persistence
# ---------------------------------------------------------------------------


def save_artefacts(
    output_dir: Path,
    preprocessor: TitanicDataPreprocessor,
    trainer: TitanicTrainer,
    metrics: EnsembleMetrics,
) -> None:
    """Persist all model artefacts and metadata to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preprocessor
    preprocessor_path = output_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path, compress=3)
    logger.info("Preprocessor saved → %s", preprocessor_path)

    # Individual models
    for name, model in trainer.final_models.items():
        safe_name = name.lower().replace(" ", "_")
        model_path = output_dir / f"{safe_name}_model.joblib"
        joblib.dump(model, model_path, compress=3)
        logger.info("%s model saved → %s", name, model_path)

    # Trainer meta (weights, thresholds)
    trainer_meta = {
        "optimised_weights": trainer.optimised_weights.tolist(),
        "model_names": list(trainer.final_models.keys()),
        "n_splits": trainer.n_splits,
        "random_state": trainer.random_state,
        "metrics": metrics.as_dict(),
    }
    meta_path = output_dir / "trainer_meta.joblib"
    joblib.dump(trainer_meta, meta_path, compress=3)
    logger.info("Trainer metadata saved → %s", meta_path)

    # Human-readable metrics JSON
    metrics_path = output_dir / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics.as_dict(), f, indent=2)
    logger.info("Metrics JSON saved → %s", metrics_path)


# ---------------------------------------------------------------------------
# Submission generation
# ---------------------------------------------------------------------------


def generate_submission(
    test_df: pd.DataFrame,
    preprocessor: TitanicDataPreprocessor,
    trainer: TitanicTrainer,
    metrics: EnsembleMetrics,
    output_dir: Path,
) -> None:
    """Generate a Kaggle-compatible submission CSV."""
    logger.info("Generating submission predictions for %d test passengers...", len(test_df))

    X_test = preprocessor.transform(test_df)
    proba = trainer.predict_proba(X_test)
    preds = (proba >= metrics.threshold).astype(int)

    submission = pd.DataFrame(
        {"PassengerId": test_df["PassengerId"], "Survived": preds}
    )
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    logger.info(
        "Submission saved → %s | Predicted survival rate: %.2f%%",
        submission_path,
        preds.mean() * 100,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: EnsembleMetrics,
    model_results: list,
) -> None:
    """Print a rich evaluation summary to stdout."""
    sep = "=" * 65

    print(f"\n{sep}")
    print("  TITANIC SURVIVAL ENSEMBLE — EVALUATION REPORT")
    print(sep)

    print("\n📊 Individual Base Learner OOF ROC-AUC:")
    for result in model_results:
        bar = "█" * int(result.cv_roc_auc * 20)
        print(f"  {result.name:<12} {bar:<20} {result.cv_roc_auc:.4f}")

    print(f"\n🏆 Ensemble Blended OOF Metrics (threshold={metrics.threshold:.2f}):")
    print(f"  ROC-AUC   : {metrics.roc_auc:.4f}")
    print(f"  Precision : {metrics.precision:.4f}")
    print(f"  Recall    : {metrics.recall:.4f}")
    print(f"  F1-Score  : {metrics.f1:.4f}")

    print("\n📋 Classification Report:")
    report = classification_report(
        y_true, y_pred, target_names=["Did Not Survive", "Survived"]
    )
    print(report)

    print("🔢 Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(f"  TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"  FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")
    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    global logger
    args = parse_args()
    logger = setup_logging(args.log_level)

    start_time = time.time()
    logger.info("━━━ Titanic ML Pipeline — START ━━━")
    logger.info("Configuration: %s", vars(args))

    output_dir = Path(args.output_dir)

    # ── 1. Load & validate data ───────────────────────────────────────────
    train_df = load_data(args.train_path)
    validate_train_data(train_df)

    X_raw = train_df.drop(columns=["Survived", "PassengerId"])
    y = train_df["Survived"].values.astype(int)

    # ── 2. Feature engineering + preprocessing ────────────────────────────
    logger.info("Step 1/4: Feature engineering and preprocessing...")
    preprocessor = TitanicDataPreprocessor()
    X = preprocessor.fit_transform(X_raw, y)
    logger.info("Feature matrix shape after preprocessing: %s", X.shape)
    logger.info("Feature names: %s", preprocessor.feature_names)

    # ── 3. Model training with Optuna HPO + K-Fold CV ────────────────────
    logger.info("Step 2/4: Hyperparameter optimisation + ensemble training...")
    trainer = TitanicTrainer(
        n_splits=args.n_folds,
        optuna_trials=args.optuna_trials,
        random_state=args.random_state,
        blend_weights=args.blend_weights,
    )
    final_models, metrics = trainer.train(X, y)

    # ── 4. Evaluation report ─────────────────────────────────────────────
    logger.info("Step 3/4: Generating evaluation report...")
    blended_proba = trainer.predict_proba(X)
    y_pred = (blended_proba >= metrics.threshold).astype(int)
    print_evaluation_report(y, y_pred, metrics, trainer.model_results)

    # ── 5. Save artefacts ────────────────────────────────────────────────
    logger.info("Step 4/4: Persisting model artefacts...")
    save_artefacts(output_dir, preprocessor, trainer, metrics)

    # ── 6. Optional: generate Kaggle submission ───────────────────────────
    test_path = Path(args.test_path)
    if test_path.exists():
        test_df = load_data(args.test_path)
        generate_submission(test_df, preprocessor, trainer, metrics, output_dir)
    else:
        logger.warning(
            "Test file not found at '%s'. Skipping submission generation.", args.test_path
        )

    elapsed = time.time() - start_time
    logger.info("━━━ Pipeline complete in %.1f seconds ━━━", elapsed)
    logger.info("Log file written to: %s", _LOG_FILE)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
