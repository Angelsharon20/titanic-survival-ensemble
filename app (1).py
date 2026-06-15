"""
app.py
======
Streamlit web application for the Titanic Passenger Survival Predictor.

Run locally:
    streamlit run app.py

The app operates in two modes:
  1. DEMO MODE  — pre-trained weights are baked in; no model files needed.
  2. MODEL MODE — loads joblib artefacts from models/ if they exist.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
MODELS_AVAILABLE = (MODELS_DIR / "preprocessor.joblib").exists()

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Main background */
    .stApp { background-color: #0d1117; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #161b22; }

    /* Cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card h2 { margin: 0; font-size: 2.2rem; }
    .metric-card p  { margin: 0; color: #8b949e; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase; }

    .survived   { border-color: #3fb950; color: #3fb950; }
    .perished   { border-color: #f85149; color: #f85149; }
    .neutral    { border-color: #58a6ff; color: #58a6ff; }

    /* Section headers */
    .section-header {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #8b949e;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid #30363d;
        padding-bottom: 0.3rem;
    }

    /* Factor pills */
    .pill-green { background:#1a3a1f; color:#3fb950; border-radius:20px; padding:3px 12px; font-size:0.82rem; display:inline-block; margin:2px; }
    .pill-red   { background:#3a1a1a; color:#f85149; border-radius:20px; padding:3px 12px; font-size:0.82rem; display:inline-block; margin:2px; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Demo-mode prediction logic (logistic scoring from historical statistics)
# ---------------------------------------------------------------------------

# Coefficients approximated from historical Titanic data patterns.
# These give realistic survival probabilities without requiring trained models.
_DEMO_BASE_LOG_ODDS = -1.2

_DEMO_COEFF: Dict[str, float] = {
    # Sex
    "female": +2.50,
    "male": -1.10,
    # Pclass
    "pclass_1": +1.20,
    "pclass_2": +0.40,
    "pclass_3": -0.80,
    # Title
    "title_master": +1.60,
    "title_miss": +2.10,
    "title_mrs": +2.30,
    "title_mr": -0.90,
    "title_rare": +0.50,
    # Age bands
    "age_child": +1.20,
    "age_young": +0.30,
    "age_middle": -0.10,
    "age_senior": -0.50,
    # Family
    "family_alone": -0.30,
    "family_small": +0.40,
    "family_large": -0.60,
    # Embarked
    "embarked_c": +0.40,
    "embarked_s": -0.10,
    "embarked_q": +0.05,
    # Deck
    "deck_abc": +0.60,
    "deck_de": +0.20,
    "deck_fg": -0.20,
    "deck_unknown": -0.10,
    # Fare quartile
    "fare_high": +0.50,
    "fare_medium": +0.10,
    "fare_low": -0.30,
}


def demo_predict(inputs: Dict) -> Tuple[float, List[Tuple[str, float, str]]]:
    """Logistic regression approximation for demo mode."""
    log_odds = _DEMO_BASE_LOG_ODDS
    factors: List[Tuple[str, float, str]] = []

    sex = inputs["sex"].lower()
    log_odds += _DEMO_COEFF.get(sex, 0)
    factors.append(("Sex", _DEMO_COEFF.get(sex, 0), sex.capitalize()))

    pclass_key = f"pclass_{inputs['pclass']}"
    log_odds += _DEMO_COEFF.get(pclass_key, 0)
    factors.append(("Class", _DEMO_COEFF.get(pclass_key, 0), f"Class {inputs['pclass']}"))

    title_key = f"title_{inputs['title'].lower()}"
    log_odds += _DEMO_COEFF.get(title_key, 0)
    factors.append(("Title", _DEMO_COEFF.get(title_key, 0), inputs["title"]))

    age = inputs["age"]
    if age < 12:
        ak, al = "age_child", "Child (<12)"
    elif age < 30:
        ak, al = "age_young", "Young Adult"
    elif age < 55:
        ak, al = "age_middle", "Middle-Aged"
    else:
        ak, al = "age_senior", "Senior (55+)"
    log_odds += _DEMO_COEFF.get(ak, 0)
    factors.append(("Age", _DEMO_COEFF.get(ak, 0), al))

    family_size = inputs["sibsp"] + inputs["parch"] + 1
    if family_size == 1:
        fk, fl = "family_alone", "Travelling Alone"
    elif family_size <= 4:
        fk, fl = "family_small", "Small Family (2-4)"
    else:
        fk, fl = "family_large", "Large Family (5+)"
    log_odds += _DEMO_COEFF.get(fk, 0)
    factors.append(("Family", _DEMO_COEFF.get(fk, 0), fl))

    emb_key = f"embarked_{inputs['embarked'].lower()}"
    log_odds += _DEMO_COEFF.get(emb_key, 0)
    factors.append(("Embarked", _DEMO_COEFF.get(emb_key, 0), f"Port {inputs['embarked']}"))

    deck_letter = inputs.get("deck", "Unknown")
    if deck_letter in ("A", "B", "C"):
        dk, dl = "deck_abc", f"Deck {deck_letter} (Upper)"
    elif deck_letter in ("D", "E"):
        dk, dl = "deck_de", f"Deck {deck_letter} (Mid)"
    elif deck_letter in ("F", "G"):
        dk, dl = "deck_fg", f"Deck {deck_letter} (Lower)"
    else:
        dk, dl = "deck_unknown", "Deck Unknown"
    log_odds += _DEMO_COEFF.get(dk, 0)
    factors.append(("Deck", _DEMO_COEFF.get(dk, 0), dl))

    fare = inputs["fare"]
    if fare < 10:
        fak, fal = "fare_low", "Low Fare (<£10)"
    elif fare < 30:
        fak, fal = "fare_medium", "Medium Fare"
    else:
        fak, fal = "fare_high", "High Fare (>£30)"
    log_odds += _DEMO_COEFF.get(fak, 0)
    factors.append(("Fare", _DEMO_COEFF.get(fak, 0), fal))

    prob = 1 / (1 + np.exp(-log_odds))
    return float(prob), factors


# ---------------------------------------------------------------------------
# Model-mode prediction (uses saved joblib artefacts)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading ensemble models…")
def load_models():
    import joblib
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    meta = joblib.load(MODELS_DIR / "trainer_meta.joblib")
    models = {
        name: joblib.load(MODELS_DIR / f"{name.lower()}_model.joblib")
        for name in meta["model_names"]
    }
    return preprocessor, models, meta


def model_predict(inputs: Dict):
    preprocessor, models, meta = load_models()

    # Build a single-row DataFrame matching the raw training schema
    title_to_name = {
        "Mr": "Doe, Mr. John",
        "Mrs": "Doe, Mrs. Jane",
        "Miss": "Doe, Miss. Jane",
        "Master": "Doe, Master. Jack",
        "Rare": "Doe, Dr. John",
    }
    family_size = inputs["sibsp"] + inputs["parch"] + 1
    fake_ticket_fare = inputs["fare"] * family_size

    row = pd.DataFrame([{
        "Pclass": inputs["pclass"],
        "Name": title_to_name.get(inputs["title"], "Doe, Mr. John"),
        "Sex": inputs["sex"].lower(),
        "Age": inputs["age"],
        "SibSp": inputs["sibsp"],
        "Parch": inputs["parch"],
        "Ticket": "A/5 21171",
        "Fare": fake_ticket_fare,
        "Cabin": "" if inputs.get("deck", "Unknown") == "Unknown" else f"{inputs['deck']}42",
        "Embarked": inputs["embarked"],
    }])

    X = preprocessor.transform(row)
    weights = np.array(meta["optimised_weights"])
    proba = sum(
        w * m.predict_proba(X)[:, 1]
        for w, m in zip(weights, models.values())
    )
    return float(proba[0])


# ---------------------------------------------------------------------------
# Historical examples
# ---------------------------------------------------------------------------

HISTORICAL_EXAMPLES = {
    "🟢 Rose DeWitt Bukater (1st class, female)": {
        "pclass": 1, "sex": "Female", "age": 17, "sibsp": 0,
        "parch": 1, "fare": 512.0, "embarked": "S",
        "title": "Miss", "deck": "B",
    },
    "🔴 Jack Dawson (3rd class, male)": {
        "pclass": 3, "sex": "Male", "age": 20, "sibsp": 0,
        "parch": 0, "fare": 7.9, "embarked": "S",
        "title": "Mr", "deck": "Unknown",
    },
    "🟢 Child in 2nd class": {
        "pclass": 2, "sex": "Male", "age": 8, "sibsp": 1,
        "parch": 2, "fare": 26.0, "embarked": "S",
        "title": "Master", "deck": "Unknown",
    },
    "🔴 Elderly 3rd-class man": {
        "pclass": 3, "sex": "Male", "age": 62, "sibsp": 0,
        "parch": 0, "fare": 7.25, "embarked": "Q",
        "title": "Mr", "deck": "Unknown",
    },
    "🟢 Wealthy woman (1st class, Deck A)": {
        "pclass": 1, "sex": "Female", "age": 38, "sibsp": 1,
        "parch": 0, "fare": 71.0, "embarked": "C",
        "title": "Mrs", "deck": "A",
    },
}

# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding: 1.5rem 0 0.5rem 0;">
        <span style="font-size:3rem;">🚢</span>
        <h1 style="margin:0; font-size:2.2rem; font-weight:700; color:#e6edf3;">
            Titanic Survival Predictor
        </h1>
        <p style="color:#8b949e; margin-top:0.3rem; font-size:1rem;">
            Production ML Ensemble · XGBoost + LightGBM + CatBoost
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODELS_AVAILABLE:
    st.info(
        "**Demo Mode** — Running with historical logistic approximation. "
        "Train the full ensemble with `python train.py` and place artefacts in `models/` "
        "for exact ensemble predictions.",
        icon="ℹ️",
    )

st.markdown("---")

# ── Sidebar — Passenger inputs ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧳 Passenger Details")

    # Historical example loader
    example_choice = st.selectbox(
        "Load a historical example",
        options=["— custom passenger —"] + list(HISTORICAL_EXAMPLES.keys()),
    )
    example = HISTORICAL_EXAMPLES.get(example_choice, {})

    st.markdown('<div class="section-header">Demographics</div>', unsafe_allow_html=True)
    title = st.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"],
                         index=["Mr", "Mrs", "Miss", "Master", "Rare"].index(example.get("title", "Mr")))
    sex = st.radio("Sex", ["Male", "Female"],
                   index=0 if example.get("sex", "Male") == "Male" else 1,
                   horizontal=True)
    age = st.slider("Age", 1, 80, int(example.get("age", 30)))

    st.markdown('<div class="section-header">Ticket & Cabin</div>', unsafe_allow_html=True)
    pclass = st.selectbox("Passenger Class", [1, 2, 3],
                          index=int(example.get("pclass", 3)) - 1)
    fare = st.number_input("Fare Paid (£)", min_value=0.0, max_value=600.0,
                           value=float(example.get("fare", 14.0)), step=0.5)
    deck = st.selectbox("Deck (from Cabin)",
                        ["Unknown", "A", "B", "C", "D", "E", "F", "G"],
                        index=["Unknown", "A", "B", "C", "D", "E", "F", "G"].index(
                            example.get("deck", "Unknown")))

    st.markdown('<div class="section-header">Family</div>', unsafe_allow_html=True)
    sibsp = st.number_input("Siblings / Spouses aboard", 0, 8, int(example.get("sibsp", 0)))
    parch = st.number_input("Parents / Children aboard", 0, 6, int(example.get("parch", 0)))

    st.markdown('<div class="section-header">Embarkation</div>', unsafe_allow_html=True)
    embarked = st.radio("Port of Embarkation",
                        ["S", "C", "Q"],
                        format_func=lambda x: {"S": "S — Southampton", "C": "C — Cherbourg", "Q": "Q — Queenstown"}[x],
                        index=["S", "C", "Q"].index(example.get("embarked", "S")))

    predict_btn = st.button("⚡ Predict Survival", use_container_width=True, type="primary")

# ---------------------------------------------------------------------------
# Prediction & Results
# ---------------------------------------------------------------------------

inputs = {
    "pclass": pclass, "sex": sex, "age": age,
    "sibsp": sibsp, "parch": parch, "fare": fare,
    "embarked": embarked, "title": title, "deck": deck,
}

# Auto-predict on load; re-predict on button press
if "last_prob" not in st.session_state:
    st.session_state.last_prob = None
    st.session_state.last_factors = None
    st.session_state.last_inputs = None

if predict_btn or st.session_state.last_prob is None:
    with st.spinner("Running ensemble prediction…"):
        try:
            if MODELS_AVAILABLE:
                prob = model_predict(inputs)
                factors = None
                mode_label = "Ensemble Model"
            else:
                prob, factors = demo_predict(inputs)
                mode_label = "Demo (logistic approx.)"
            st.session_state.last_prob = prob
            st.session_state.last_factors = factors
            st.session_state.last_inputs = inputs.copy()
            st.session_state.mode_label = mode_label
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

prob = st.session_state.last_prob
factors = st.session_state.last_factors
mode_label = st.session_state.get("mode_label", "Demo")
family_size = inputs["sibsp"] + inputs["parch"] + 1

# ── Top metrics row ───────────────────────────────────────────────────────────
survived = prob >= 0.5
outcome_cls = "survived" if survived else "perished"
outcome_emoji = "✅" if survived else "❌"
outcome_text = "SURVIVED" if survived else "PERISHED"

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""<div class="metric-card {outcome_cls}">
            <p>Prediction</p>
            <h2>{outcome_emoji} {outcome_text}</h2>
        </div>""",
        unsafe_allow_html=True,
    )

with col2:
    bar_fill = int(prob * 20)
    bar = "█" * bar_fill + "░" * (20 - bar_fill)
    st.markdown(
        f"""<div class="metric-card neutral">
            <p>Survival Probability</p>
            <h2>{prob:.1%}</h2>
        </div>""",
        unsafe_allow_html=True,
    )

with col3:
    confidence = abs(prob - 0.5) / 0.5
    conf_label = "High" if confidence > 0.6 else "Medium" if confidence > 0.3 else "Low"
    st.markdown(
        f"""<div class="metric-card neutral">
            <p>Confidence</p>
            <h2>{conf_label} ({confidence:.0%})</h2>
        </div>""",
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        f"""<div class="metric-card neutral">
            <p>Family Size</p>
            <h2>{"Alone" if family_size == 1 else f"{family_size} people"}</h2>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Probability gauge ─────────────────────────────────────────────────────────
gauge_col, factors_col = st.columns([1, 1])

with gauge_col:
    st.markdown("#### Survival Probability Gauge")
    pct = prob * 100
    color = "#3fb950" if survived else "#f85149"

    gauge_html = f"""
    <div style="background:#161b22; border:1px solid #30363d; border-radius:10px; padding:1.5rem;">
        <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
            <span style="color:#8b949e; font-size:0.8rem;">0%  Certain Death</span>
            <span style="color:#8b949e; font-size:0.8rem;">100%  Certain Survival</span>
        </div>
        <div style="background:#0d1117; border-radius:8px; height:28px; overflow:hidden; border:1px solid #30363d; position:relative;">
            <div style="width:{pct:.1f}%; background:linear-gradient(90deg,{color}88,{color}); height:100%; border-radius:8px; transition:width 0.5s;"></div>
            <div style="position:absolute; left:50%; top:0; bottom:0; width:2px; background:#8b949e44;"></div>
            <span style="position:absolute; left:{max(5, min(pct-2, 88)):.0f}%; top:50%; transform:translateY(-50%); color:#fff; font-weight:700; font-size:0.9rem;">{pct:.1f}%</span>
        </div>
        <div style="margin-top:6px; text-align:center; color:{color}; font-weight:600; font-size:1.1rem;">
            {outcome_emoji} {outcome_text}
        </div>
        <div style="text-align:center; color:#8b949e; font-size:0.75rem; margin-top:4px;">
            Mode: {mode_label}
        </div>
    </div>
    """
    st.markdown(gauge_html, unsafe_allow_html=True)

# ── Survival factors ──────────────────────────────────────────────────────────
with factors_col:
    st.markdown("#### Key Survival Factors")
    if factors:
        sorted_factors = sorted(factors, key=lambda x: abs(x[1]), reverse=True)
        pills_html = '<div style="background:#161b22; border:1px solid #30363d; border-radius:10px; padding:1.2rem;">'
        for fname, fval, flabel in sorted_factors:
            pill_cls = "pill-green" if fval >= 0 else "pill-red"
            sign = "+" if fval >= 0 else ""
            pills_html += (
                f'<div style="display:flex; justify-content:space-between; '
                f'align-items:center; margin-bottom:8px;">'
                f'<span style="color:#8b949e; font-size:0.82rem; width:70px;">{fname}</span>'
                f'<span class="{pill_cls}">{flabel}</span>'
                f'<span style="color:{"#3fb950" if fval>=0 else "#f85149"}; font-size:0.82rem; font-weight:600;">{sign}{fval:.2f}</span>'
                f'</div>'
            )
        pills_html += "</div>"
        st.markdown(pills_html, unsafe_allow_html=True)
    else:
        st.info("Factor breakdown is available in Demo Mode only. Ensemble model outputs final blended probability.")

# ---------------------------------------------------------------------------
# Historical context & statistics
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown("#### 📜 Historical Survival Statistics")

stat_cols = st.columns(5)
stats = [
    ("Overall", "38.4%", "#58a6ff"),
    ("Women", "74.2%", "#3fb950"),
    ("Men", "18.9%", "#f85149"),
    ("1st Class", "62.9%", "#3fb950"),
    ("3rd Class", "24.2%", "#f85149"),
]
for col, (label, value, color) in zip(stat_cols, stats):
    with col:
        st.markdown(
            f'<div class="metric-card" style="border-color:{color}; color:{color}; padding:0.8rem;">'
            f'<p>{label}</p><h2 style="font-size:1.6rem;">{value}</h2></div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center; color:#30363d; font-size:0.75rem;">'
    "Titanic ML · XGBoost + LightGBM + CatBoost Ensemble · Optuna HPO · Stratified K-Fold"
    "</p>",
    unsafe_allow_html=True,
)
