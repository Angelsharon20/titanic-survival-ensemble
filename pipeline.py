"""
pipeline.py
===========
Production-grade ML pipeline for the Titanic Passenger Survival Study.

Contains:
    - TitanicDataPreprocessor : Feature engineering + Scikit-Learn column transformers.
    - TitanicTrainer          : Stratified K-Fold CV, Optuna tuning, ensemble blending.

Author : Senior ML Engineering Team
License: MIT
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class PipelineNotFittedError(RuntimeError):
    """Raised when transform/predict is called before fit."""


class DataValidationError(ValueError):
    """Raised when input data fails schema checks."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TITLE_MAP: Dict[str, str] = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mrs": "Mrs",
    "Master": "Master",
    "Dr": "Rare",
    "Rev": "Rare",
    "Col": "Rare",
    "Major": "Rare",
    "Mlle": "Miss",
    "Countess": "Rare",
    "Ms": "Miss",
    "Lady": "Rare",
    "Jonkheer": "Rare",
    "Don": "Rare",
    "Dona": "Rare",
    "Mme": "Mrs",
    "Capt": "Rare",
    "Sir": "Rare",
}

FARE_BIN_LABELS: List[str] = ["Low", "Medium", "High", "Very_High"]
DECK_LABELS: List[str] = ["A", "B", "C", "D", "E", "F", "G", "T", "Unknown"]

REQUIRED_COLUMNS: List[str] = [
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]

NUMERIC_FEATURES: List[str] = [
    "Age",
    "Fare",
    "FamilySize",
    "Age_Class",
    "Fare_Per_Person",
]

CATEGORICAL_FEATURES: List[str] = [
    "Pclass",
    "Sex",
    "Embarked",
    "Title",
    "IsAlone",
    "Deck",
    "FareBin",
]


# ---------------------------------------------------------------------------
# Custom Sklearn Transformers
# ---------------------------------------------------------------------------


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer that applies Titanic-specific feature engineering.

    Steps
    -----
    1. Extract title from passenger name and map to unified categories.
    2. Impute missing Age using median grouped by Title.
    3. Impute missing Fare using median grouped by Pclass.
    4. Impute missing Embarked with the mode.
    5. Extract Deck from the first letter of Cabin; fill unknowns.
    6. Compute FamilySize = SibSp + Parch + 1.
    7. Compute IsAlone flag.
    8. Compute Age_Class interaction.
    9. Compute Fare_Per_Person = Fare / FamilySize.
    10. Bin Fare into quartile-based categorical bins.
    """

    def __init__(self) -> None:
        self._age_medians: Dict[str, float] = {}
        self._fare_medians: Dict[int, float] = {}
        self._embarked_mode: str = "S"
        self._fare_bin_edges: np.ndarray = np.array([])
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_title(name: str) -> str:
        """Pull the title token from a passenger name string."""
        parts = name.split(",")
        if len(parts) < 2:
            return "Mr"
        title_part = parts[1].split(".")[0].strip()
        return TITLE_MAP.get(title_part, "Rare")

    def _compute_age_medians(self, df: pd.DataFrame) -> Dict[str, float]:
        """Compute median Age per title on training data."""
        return (
            df.groupby("Title")["Age"]
            .median()
            .fillna(df["Age"].median())
            .to_dict()
        )

    def _compute_fare_medians(self, df: pd.DataFrame) -> Dict[int, float]:
        """Compute median Fare per passenger class on training data."""
        return (
            df.groupby("Pclass")["Fare"]
            .median()
            .fillna(df["Fare"].median())
            .to_dict()
        )

    @staticmethod
    def _extract_deck(cabin: Any) -> str:
        """Extract deck letter from Cabin string; return 'Unknown' if missing."""
        if pd.isna(cabin) or str(cabin).strip() == "":
            return "Unknown"
        first_letter = str(cabin).strip()[0].upper()
        return first_letter if first_letter in list("ABCDEFGT") else "Unknown"

    # ------------------------------------------------------------------
    # Sklearn API
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TitanicFeatureEngineer":
        """Learn imputation statistics from training data."""
        self._validate_columns(X)
        df = X.copy()

        df["Title"] = df["Name"].apply(self._extract_title)

        self._age_medians = self._compute_age_medians(df)
        self._fare_medians = self._compute_fare_medians(df)
        self._embarked_mode = str(df["Embarked"].mode()[0]) if not df["Embarked"].mode().empty else "S"

        # Learn fare bin edges on training set (quartile-based)
        fares = df["Fare"].fillna(df["Fare"].median())
        self._fare_bin_edges = np.nanpercentile(fares, [0, 25, 50, 75, 100])
        self._fare_bin_edges[0] -= 0.001  # ensure left boundary is inclusive

        self._is_fitted = True
        logger.debug("TitanicFeatureEngineer fitted successfully.")
        return self

    def transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Apply feature engineering to X."""
        if not self._is_fitted:
            raise PipelineNotFittedError(
                "TitanicFeatureEngineer must be fitted before calling transform."
            )
        self._validate_columns(X)
        df = X.copy()

        # --- Title ---
        df["Title"] = df["Name"].apply(self._extract_title)

        # --- Impute Age by Title median ---
        global_age_median = np.median(list(self._age_medians.values()))
        df["Age"] = df.apply(
            lambda row: self._age_medians.get(row["Title"], global_age_median)
            if pd.isna(row["Age"])
            else row["Age"],
            axis=1,
        )

        # --- Impute Fare by Pclass median ---
        global_fare_median = np.median(list(self._fare_medians.values()))
        df["Fare"] = df.apply(
            lambda row: self._fare_medians.get(row["Pclass"], global_fare_median)
            if pd.isna(row["Fare"])
            else row["Fare"],
            axis=1,
        )

        # --- Impute Embarked ---
        df["Embarked"] = df["Embarked"].fillna(self._embarked_mode)

        # --- Deck ---
        df["Deck"] = df["Cabin"].apply(self._extract_deck)

        # --- Family Size and IsAlone ---
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

        # --- Interaction: Age * Pclass ---
        df["Age_Class"] = df["Age"] * df["Pclass"]

        # --- Fare per person ---
        df["Fare_Per_Person"] = df["Fare"] / df["FamilySize"]

        # --- Fare bins (apply learned edges) ---
        df["FareBin"] = pd.cut(
            df["Fare"],
            bins=self._fare_bin_edges,
            labels=FARE_BIN_LABELS,
            include_lowest=True,
        ).astype(str).replace("nan", "Low")

        logger.debug("TitanicFeatureEngineer transform complete. Shape: %s", df.shape)
        return df

    @staticmethod
    def _validate_columns(df: pd.DataFrame) -> None:
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise DataValidationError(
                f"Input DataFrame is missing required columns: {missing}"
            )


# ---------------------------------------------------------------------------
# Preprocessing Pipeline Builder
# ---------------------------------------------------------------------------


@dataclass
class TitanicDataPreprocessor:
    """
    Orchestrates the full preprocessing pipeline.

    Parameters
    ----------
    numeric_features  : list of numeric column names after engineering.
    categorical_features : list of categorical column names after engineering.

    Attributes
    ----------
    feature_engineer : TitanicFeatureEngineer
    sk_pipeline      : sklearn.pipeline.Pipeline (ColumnTransformer + scalers/encoders)
    label_encoders   : per-column LabelEncoder dict for categorical features
    """

    numeric_features: List[str] = field(default_factory=lambda: NUMERIC_FEATURES)
    categorical_features: List[str] = field(default_factory=lambda: CATEGORICAL_FEATURES)

    def __post_init__(self) -> None:
        self.feature_engineer = TitanicFeatureEngineer()
        self.label_encoders: Dict[str, LabelEncoder] = {
            col: LabelEncoder() for col in self.categorical_features
        }
        self._numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        self._is_fitted: bool = False

    def fit_transform(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """Fit on training data and return transformed feature matrix."""
        logger.info("Fitting preprocessor on data of shape %s.", df.shape)

        # Step 1 — Custom feature engineering
        engineered = self.feature_engineer.fit(df).transform(df)

        # Step 2 — Encode categoricals
        for col in self.categorical_features:
            if col not in engineered.columns:
                raise DataValidationError(f"Engineered column '{col}' not found after feature engineering.")
            engineered[col] = self.label_encoders[col].fit_transform(
                engineered[col].astype(str)
            )

        # Step 3 — Scale numerics
        num_array = self._numeric_pipeline.fit_transform(
            engineered[self.numeric_features]
        )

        cat_array = engineered[self.categorical_features].values.astype(np.float32)
        X = np.hstack([num_array, cat_array])

        self._is_fitted = True
        logger.info("Preprocessor fit_transform complete. Output shape: %s", X.shape)
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted preprocessor."""
        if not self._is_fitted:
            raise PipelineNotFittedError("Call fit_transform before transform.")

        engineered = self.feature_engineer.transform(df)

        for col in self.categorical_features:
            le = self.label_encoders[col]
            series = engineered[col].astype(str)
            # Handle unseen labels by mapping to the most frequent seen class
            known_classes = set(le.classes_)
            fallback = le.classes_[0]
            series = series.apply(lambda v: v if v in known_classes else fallback)
            engineered[col] = le.transform(series)

        num_array = self._numeric_pipeline.transform(engineered[self.numeric_features])
        cat_array = engineered[self.categorical_features].values.astype(np.float32)
        return np.hstack([num_array, cat_array])

    @property
    def feature_names(self) -> List[str]:
        return self.numeric_features + self.categorical_features


# ---------------------------------------------------------------------------
# Optuna Objective Functions
# ---------------------------------------------------------------------------


def _xgb_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1,
    }
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        model = XGBClassifier(**params)
        model.fit(X[train_idx], y[train_idx], eval_set=[(X[val_idx], y[val_idx])], verbose=False)
        preds = model.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], preds))
    return float(np.mean(scores))


def _lgbm_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        model = LGBMClassifier(**params)
        model.fit(X[train_idx], y[train_idx], eval_set=[(X[val_idx], y[val_idx])])
        preds = model.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], preds))
    return float(np.mean(scores))


def _catboost_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> float:
    params = {
        "iterations": trial.suggest_int("iterations", 200, 800),
        "depth": trial.suggest_int("depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "random_seed": 42,
        "verbose": False,
        "allow_writing_files": False,
    }
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        model = CatBoostClassifier(**params)
        model.fit(X[train_idx], y[train_idx], eval_set=(X[val_idx], y[val_idx]))
        preds = model.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], preds))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    """Container for a single trained model and its OOF predictions."""

    name: str
    model: Any
    best_params: Dict[str, Any]
    oof_predictions: np.ndarray
    cv_roc_auc: float


@dataclass
class EnsembleMetrics:
    """Aggregated evaluation metrics for the blended ensemble."""

    roc_auc: float
    precision: float
    recall: float
    f1: float
    threshold: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "roc_auc": round(self.roc_auc, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "threshold": round(self.threshold, 4),
        }


class TitanicTrainer:
    """
    Manages the full model training lifecycle.

    Workflow
    --------
    1. Run Optuna HPO for each base learner (XGBoost, LightGBM, CatBoost).
    2. Train each tuned model with Stratified K-Fold and collect OOF predictions.
    3. Blend OOF predictions using an optimised linear weighting.
    4. Retrain each model on the full training set with best params.
    5. Compute and return EnsembleMetrics on the blended OOF stack.

    Parameters
    ----------
    n_splits     : Number of CV folds (default 5).
    optuna_trials: Number of Optuna trials per model (default 30).
    random_state : Global random seed.
    blend_weights: Optional manual blend weights [xgb, lgbm, cat].
                   If None, weights are optimised on OOF stack.
    """

    def __init__(
        self,
        n_splits: int = 5,
        optuna_trials: int = 30,
        random_state: int = 42,
        blend_weights: Optional[List[float]] = None,
    ) -> None:
        self.n_splits = n_splits
        self.optuna_trials = optuna_trials
        self.random_state = random_state
        self.blend_weights = blend_weights

        self.cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        self.model_results: List[ModelResult] = []
        self.final_models: Dict[str, Any] = {}
        self.optimised_weights: np.ndarray = np.array([])
        self._is_trained: bool = False

    # ------------------------------------------------------------------
    # Optuna tuning
    # ------------------------------------------------------------------

    def _tune_model(
        self,
        name: str,
        objective_fn: Any,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Dict[str, Any]:
        logger.info("Starting Optuna HPO for %s (%d trials)...", name, self.optuna_trials)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(
            lambda trial: objective_fn(trial, X, y, self.cv),
            n_trials=self.optuna_trials,
            show_progress_bar=False,
        )
        logger.info(
            "%s best ROC-AUC: %.4f | params: %s",
            name,
            study.best_value,
            study.best_params,
        )
        return study.best_params

    # ------------------------------------------------------------------
    # OOF training
    # ------------------------------------------------------------------

    def _train_oof(
        self,
        name: str,
        model_cls: Any,
        params: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
    ) -> ModelResult:
        """Train model with stratified K-fold, collecting OOF predictions."""
        oof = np.zeros(len(y))
        logger.info("Training %s with %d-fold CV...", name, self.n_splits)

        for fold, (train_idx, val_idx) in enumerate(self.cv.split(X, y), 1):
            model = model_cls(**params)

            if name == "XGBoost":
                model.fit(
                    X[train_idx], y[train_idx],
                    eval_set=[(X[val_idx], y[val_idx])],
                    verbose=False,
                )
            elif name == "LightGBM":
                model.fit(
                    X[train_idx], y[train_idx],
                    eval_set=[(X[val_idx], y[val_idx])],
                )
            elif name == "CatBoost":
                model.fit(
                    X[train_idx], y[train_idx],
                    eval_set=(X[val_idx], y[val_idx]),
                )
            else:
                model.fit(X[train_idx], y[train_idx])

            oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]
            fold_auc = roc_auc_score(y[val_idx], oof[val_idx])
            logger.debug("  Fold %d — ROC-AUC: %.4f", fold, fold_auc)

        cv_auc = roc_auc_score(y, oof)
        logger.info("%s — Overall OOF ROC-AUC: %.4f", name, cv_auc)

        # Retrain on full dataset
        final_model = model_cls(**params)
        if name == "XGBoost":
            final_model.fit(X, y, verbose=False)
        elif name == "LightGBM":
            final_model.fit(X, y)
        elif name == "CatBoost":
            final_model.fit(X, y)
        else:
            final_model.fit(X, y)

        return ModelResult(
            name=name,
            model=final_model,
            best_params=params,
            oof_predictions=oof,
            cv_roc_auc=cv_auc,
        )

    # ------------------------------------------------------------------
    # Blend weight optimisation
    # ------------------------------------------------------------------

    @staticmethod
    def _optimise_weights(
        oof_matrix: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        Find blend weights that maximise OOF ROC-AUC via constrained
        Nelder-Mead optimisation (weights sum to 1, all non-negative).
        """
        from scipy.optimize import minimize

        n_models = oof_matrix.shape[1]
        init_weights = np.ones(n_models) / n_models

        def neg_auc(w: np.ndarray) -> float:
            blended = oof_matrix @ w
            return -roc_auc_score(y, blended)

        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bounds = [(0.0, 1.0)] * n_models

        result = minimize(
            neg_auc,
            init_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        weights = np.clip(result.x, 0, 1)
        weights /= weights.sum()
        logger.info("Optimised blend weights: %s", dict(zip(["XGB", "LGBM", "CAT"], weights)))
        return weights

    # ------------------------------------------------------------------
    # Main training entry point
    # ------------------------------------------------------------------

    def train(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[Dict[str, Any], EnsembleMetrics]:
        """
        Full training pipeline.

        Returns
        -------
        final_models   : dict of {model_name: fitted model}
        ensemble_metrics : EnsembleMetrics on OOF blend
        """
        y_arr = np.asarray(y)

        # ---- XGBoost ----
        xgb_base_params = {
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": self.random_state,
            "n_jobs": -1,
        }
        xgb_best = self._tune_model("XGBoost", _xgb_objective, X, y_arr)
        xgb_params = {**xgb_base_params, **xgb_best}
        xgb_result = self._train_oof("XGBoost", XGBClassifier, xgb_params, X, y_arr)
        self.model_results.append(xgb_result)

        # ---- LightGBM ----
        lgbm_base_params = {
            "random_state": self.random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        lgbm_best = self._tune_model("LightGBM", _lgbm_objective, X, y_arr)
        lgbm_params = {**lgbm_base_params, **lgbm_best}
        lgbm_result = self._train_oof("LightGBM", LGBMClassifier, lgbm_params, X, y_arr)
        self.model_results.append(lgbm_result)

        # ---- CatBoost ----
        cat_base_params = {
            "random_seed": self.random_state,
            "verbose": False,
            "allow_writing_files": False,
        }
        cat_best = self._tune_model("CatBoost", _catboost_objective, X, y_arr)
        cat_params = {**cat_base_params, **cat_best}
        cat_result = self._train_oof("CatBoost", CatBoostClassifier, cat_params, X, y_arr)
        self.model_results.append(cat_result)

        # ---- Blend OOF predictions ----
        oof_matrix = np.column_stack(
            [r.oof_predictions for r in self.model_results]
        )

        if self.blend_weights is not None:
            weights = np.array(self.blend_weights, dtype=float)
            weights /= weights.sum()
            logger.info("Using manual blend weights: %s", weights)
        else:
            weights = self._optimise_weights(oof_matrix, y_arr)

        self.optimised_weights = weights
        blended_oof = oof_matrix @ weights

        # ---- Find optimal decision threshold via F1 ----
        best_threshold, best_f1 = 0.5, 0.0
        for thresh in np.arange(0.3, 0.71, 0.01):
            preds = (blended_oof >= thresh).astype(int)
            f1 = f1_score(y_arr, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh

        final_preds = (blended_oof >= best_threshold).astype(int)

        metrics = EnsembleMetrics(
            roc_auc=roc_auc_score(y_arr, blended_oof),
            precision=precision_score(y_arr, final_preds, zero_division=0),
            recall=recall_score(y_arr, final_preds, zero_division=0),
            f1=best_f1,
            threshold=best_threshold,
        )

        self.final_models = {r.name: r.model for r in self.model_results}
        self._is_trained = True

        logger.info("=== Ensemble OOF Metrics ===")
        for k, v in metrics.as_dict().items():
            logger.info("  %-12s: %.4f", k, v)

        return self.final_models, metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Blend predictions from all final models using optimised weights."""
        if not self._is_trained:
            raise PipelineNotFittedError("Call train() before predict_proba().")
        preds = np.column_stack(
            [m.predict_proba(X)[:, 1] for m in self.final_models.values()]
        )
        return preds @ self.optimised_weights

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions using specified threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)
