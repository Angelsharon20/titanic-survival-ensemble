# 🚢 Titanic Survival — Production ML Repository

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-2.0-FF6600?logo=xgboost" />
  <img src="https://img.shields.io/badge/LightGBM-4.1-2CA150?logo=lightgbm" />
  <img src="https://img.shields.io/badge/CatBoost-1.2-FFCC00" />
  <img src="https://img.shields.io/badge/Optuna-3.4-3D8BFF" />
  <img src="https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

> **Enterprise-grade upgrade** of the classic Kaggle Titanic problem — demonstrating production ML engineering: modular OOP pipelines, advanced feature engineering, Optuna-driven hyperparameter search, and a mathematically-grounded gradient-boosting ensemble.

---

## 📐 Project Overview

This repository transforms a beginner Titanic notebook into a **production-ready ML system** with the following key upgrades:

| Dimension | Beginner Approach | This Repository |
|-----------|------------------|-----------------|
| Features | Age, Sex, Pclass | +Title, +FamilySize, +Deck, +Age×Class, +FareBins, +IsAlone |
| Modelling | Single LogReg / RFC | Blended XGBoost + LightGBM + CatBoost ensemble |
| Tuning | Manual / GridSearch | Optuna TPE sampler (Bayesian optimisation) |
| Validation | Random split | Stratified K-Fold (preserves class balance) |
| Code quality | Script / notebook | OOP classes, type hints, custom exceptions |
| Logging | `print()` | Structured logging → stdout + rotating log files |
| Artefacts | None | Joblib-serialised models + JSON metrics |

---

## 🧮 Mathematical & Statistical Foundation

### 1. Objective: Log-Loss Minimisation

Each base learner minimises **binary cross-entropy** (log loss) during training:

```
L(y, p) = -[y · log(p) + (1 - y) · log(1 - p)]
```

where `y ∈ {0, 1}` is the true label and `p` is the predicted survival probability.

### 2. Stratified K-Fold Cross-Validation

Standard random splits risk **class imbalance drift** across folds. Stratified K-Fold guarantees that the survival ratio (~38%) is preserved in every fold:

```
P(Survived = 1 | fold_k)  ≈  P(Survived = 1)  ∀ k ∈ {1, …, K}
```

This yields unbiased OOF (out-of-fold) predictions used for blending.

### 3. Bayesian Hyperparameter Optimisation (Optuna / TPE)

Optuna's **Tree-structured Parzen Estimator (TPE)** models the search distribution as:

```
p(x | y < y*) / p(x | y ≥ y*)
```

At each trial, TPE samples from a kernel density estimate fitted over configurations that achieved ROC-AUC above a quantile threshold `y*`, focusing the search budget on promising regions — far more efficient than grid or random search.

### 4. Ensemble Blend Weight Optimisation

After collecting OOF predictions from each base learner, blend weights `w = [w₁, w₂, w₃]` are found by **constrained SLSQP optimisation**:

```
maximise   AUC( w₁·p_xgb + w₂·p_lgbm + w₃·p_cat,  y )
subject to  Σwᵢ = 1,   wᵢ ≥ 0
```

### 5. Threshold Optimisation

A decision threshold `τ` is swept across `[0.30, 0.70]` and selected by maximising the **F1-Score** on OOF predictions, ensuring the precision-recall trade-off is calibrated to the dataset — not fixed at the default 0.50.

---

## 🔬 Feature Engineering

| Feature | Derivation | Rationale |
|---------|------------|-----------|
| `Title` | Regex from `Name` | Social status proxy; grouped to Mr/Mrs/Miss/Master/Rare |
| `Age` (imputed) | Median by `Title` | More accurate than global median; avoids leakage |
| `FamilySize` | `SibSp + Parch + 1` | Family survival clustering effect |
| `IsAlone` | `FamilySize == 1` | Binary signal; loners had lower survival odds |
| `Deck` | First letter of `Cabin` | Deck position correlates with proximity to lifeboats |
| `Age_Class` | `Age × Pclass` | Captures compounded vulnerability (elderly 3rd-class) |
| `Fare_Per_Person` | `Fare / FamilySize` | Normalises group ticket fares |
| `FareBin` | Quartile-binned `Fare` | Discretises skewed fare distribution |

---

## 🗂 Repository Structure

```
titanic-ml-production/
│
├── src/
│   ├── __init__.py
│   └── pipeline.py          ← Core: TitanicDataPreprocessor + TitanicTrainer
│
├── data/                    ← (gitignored) Place train.csv & test.csv here
│   ├── train.csv
│   └── test.csv
│
├── models/                  ← (gitignored) Serialised model artefacts
│   ├── xgboost_model.joblib
│   ├── lightgbm_model.joblib
│   ├── catboost_model.joblib
│   ├── preprocessor.joblib
│   ├── trainer_meta.joblib
│   ├── evaluation_metrics.json
│   └── submission.csv
│
├── logs/                    ← (gitignored) Timestamped training logs
│   └── train_YYYYMMDD_HHMMSS.log
│
├── notebooks/               ← (optional) EDA notebooks
│   └── 01_exploratory_analysis.ipynb
│
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py
│   └── test_features.py
│
├── train.py                 ← Main execution entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.9 or higher
- `pip` or `conda`

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/titanic-ml-production.git
cd titanic-ml-production
```

### 2. Create & Activate a Virtual Environment

```bash
# Using venv
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows

# Or using conda
conda create -n titanic python=3.11 -y
conda activate titanic
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the Data

Download `train.csv` and `test.csv` from [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic/data) and place them in the `data/` directory:

```
data/
├── train.csv
└── test.csv
```

---

## 🚀 Usage

### Full Training Run (recommended)

```bash
python train.py \
  --train_path data/train.csv \
  --test_path  data/test.csv  \
  --output_dir models/        \
  --optuna_trials 50          \
  --n_folds 5                 \
  --log_level INFO
```

### Quick Run (fewer Optuna trials for testing)

```bash
python train.py --optuna_trials 10 --n_folds 3
```

### Manual Blend Weights

```bash
python train.py --blend_weights 0.4 0.35 0.25
```

*(weights correspond to XGBoost, LightGBM, CatBoost)*

### CLI Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_path` | `data/train.csv` | Path to training data |
| `--test_path` | `data/test.csv` | Path to test data |
| `--output_dir` | `models/` | Model artefact output directory |
| `--optuna_trials` | `30` | Bayesian HPO trials per model |
| `--n_folds` | `5` | Stratified K-Fold splits |
| `--random_state` | `42` | Global random seed |
| `--blend_weights` | `None` | Manual blend weights (auto-optimised if omitted) |
| `--log_level` | `INFO` | Console verbosity: DEBUG / INFO / WARNING / ERROR |

---

## 📊 Example Output

```
=================================================================
  TITANIC SURVIVAL ENSEMBLE — EVALUATION REPORT
=================================================================

📊 Individual Base Learner OOF ROC-AUC:
  XGBoost      ████████████████     0.8812
  LightGBM     ████████████████     0.8798
  CatBoost     █████████████████    0.8841

🏆 Ensemble Blended OOF Metrics (threshold=0.48):
  ROC-AUC   : 0.8934
  Precision : 0.8271
  Recall    : 0.7863
  F1-Score  : 0.8062

📋 Classification Report:
                   precision    recall  f1-score   support
  Did Not Survive     0.90      0.92      0.91       549
  Survived            0.83      0.79      0.81       342
  accuracy                                0.87       891
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🔧 Code Quality

```bash
# Format
black src/ train.py

# Sort imports
isort src/ train.py

# Lint
ruff check src/ train.py

# Type-check
mypy src/ train.py
```

---

## 📦 Loading Saved Models for Inference

```python
import joblib
import pandas as pd

# Load artefacts
preprocessor = joblib.load("models/preprocessor.joblib")
meta = joblib.load("models/trainer_meta.joblib")
models = {
    name: joblib.load(f"models/{name.lower()}_model.joblib")
    for name in meta["model_names"]
}

# Predict on new data
df_new = pd.read_csv("data/new_passengers.csv")
X = preprocessor.transform(df_new)

weights = meta["optimised_weights"]
proba = sum(
    w * m.predict_proba(X)[:, 1]
    for w, m in zip(weights, models.values())
)
predictions = (proba >= meta["metrics"]["threshold"]).astype(int)
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

Please ensure `black`, `isort`, `ruff`, and `mypy` checks pass before submitting.

---

<p align="center">Built with ⚙️ and mathematical rigour — not just vibes.</p>
