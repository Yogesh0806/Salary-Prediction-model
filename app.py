"""
Income Prediction System
========================
End-to-end ML application: CatBoostClassifier on the UCI Adult Census dataset
(binary classification: <=50K vs >50K), served through a 3-page Streamlit app.

Run:        streamlit run app.py
Train only: python app.py --train

The model is trained once, saved to ./artifacts and reloaded on every restart.
It is never retrained on a Streamlit interaction (only on first run if the
artifacts are missing/invalid, or when the user explicitly clicks "Retrain").
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
import streamlit as st
from catboost import CatBoostClassifier, Pool
import catboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("income-app")

# =============================================================================
# CONFIGURATION
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "catboost_income_model.cbm"
META_PATH = ARTIFACT_DIR / "model_metadata.json"
DATASET_CANDIDATES = [
    "adult 3.csv", "adult_3.csv", "data/adult 3.csv", "data/adult_3.csv",
    "files/adult 3.csv", "files/adult_3.csv",
]
SCHEMA_VERSION = 1

TARGET = "income"
CLASS_MAPPING = {"<=50K": 0, ">50K": 1}          # label -> class id
INV_CLASS_MAPPING = {v: k for k, v in CLASS_MAPPING.items()}
POSITIVE_CLASS = ">50K"
DECISION_THRESHOLD = 0.5

# Model inputs. Order here == order used in training AND prediction.
CAT_FEATURES = ["workclass", "education", "marital-status", "occupation"]
NUM_FEATURES = ["age", "capital-gain", "capital-loss", "hours-per-week"]
FEATURES = [
    "age", "workclass", "education", "marital-status", "occupation",
    "capital-gain", "capital-loss", "hours-per-week",
]

# Columns deliberately NOT used as inputs, with the reason (shown in the app).
EXCLUDED_FEATURES = {
    "race": "Sensitive attribute",
    "gender": "Sensitive attribute",
    "native-country": "Potential proxy for ethnicity / national origin; 2% missing; ~90% one value",
    "relationship": "Husband/Wife values are a direct proxy for gender and overlap with marital-status",
    "fnlwgt": "Census sampling weight, not a property of the person",
    "educational-num": "Redundant: a 1-to-1 numeric code of `education`",
}

# Logical input ranges (also enforced at prediction time).
NUM_RANGES = {
    "age": (17, 90),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356),
    "hours-per-week": (1, 99),
}

TRAIN_PARAMS = dict(
    iterations=500,
    learning_rate=0.08,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    verbose=False,
    allow_writing_files=False,
)
TEST_SIZE = 0.2
SPLIT_SEED = 42
CV_FOLDS = 5

MISSING_TOKENS = {"?", "", "nan", "none", "null", "na", "n/a"}

NICE = {
    "age": "Age", "workclass": "Workclass", "education": "Education",
    "marital-status": "Marital status", "occupation": "Occupation",
    "capital-gain": "Capital gain", "capital-loss": "Capital loss",
    "hours-per-week": "Hours per week",
}

PAGES = ["Home", "Prediction", "Model Insights"]
PAGE_LABELS = {
    "Home": ":material/home: Home",
    "Prediction": ":material/online_prediction: Prediction",
    "Model Insights": ":material/monitoring: Model Insights",
}


# =============================================================================
# 1. DATA LOADING
# =============================================================================
def find_dataset() -> Path:
    """Locate the dataset next to app.py (several accepted names)."""
    for rel in DATASET_CANDIDATES:
        p = APP_DIR / rel
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Dataset not found. Place 'adult 3.csv' (or 'adult_3.csv') in the same folder as app.py."
    )


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 2. DATASET VALIDATION
# =============================================================================
def validate_dataset(df: pd.DataFrame) -> dict:
    """Explicit schema checks. Raises ValueError on anything that would corrupt training."""
    required = FEATURES + [TARGET] + list(EXCLUDED_FEATURES)
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    if TARGET in FEATURES:
        raise ValueError("Target column must never be a model input.")

    labels = set(
        df[TARGET].astype(str).str.strip().str.rstrip(".").unique()
    )
    unexpected = labels - set(CLASS_MAPPING)
    if unexpected:
        raise ValueError(f"Unexpected target labels in '{TARGET}': {sorted(unexpected)}")
    if len(labels) < 2:
        raise ValueError("Target has fewer than two classes.")

    report = {"rows": int(len(df)), "columns": list(df.columns), "target": TARGET,
              "labels": sorted(labels), "range_violations": {}}
    for col, (lo, hi) in NUM_RANGES.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        bad = int(((vals < lo) | (vals > hi)).sum())
        report["range_violations"][col] = bad
    return report


# =============================================================================
# 3. PREPROCESSING
# =============================================================================
def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Stateless cleaning (nothing here is *learned* from the data distribution):
    whitespace/label normalisation, '?' -> Unknown, target normalisation and
    exact-duplicate removal. Learned steps live in fit_preprocessor().
    """
    out = df.copy()
    info = {"rows_in": int(len(out))}

    obj_cols = [c for c in out.columns if c not in NUM_FEATURES + ["fnlwgt", "educational-num"]]
    for c in obj_cols:
        s = out[c].where(out[c].notna(), "").astype(str)
        s = s.str.replace(r"\s+", " ", regex=True).str.strip()
        s = s.where(~s.str.lower().isin(MISSING_TOKENS), "Unknown")
        out[c] = s

    # Canonical spelling for case-variants (e.g. 'private' vs 'Private').
    for c in CAT_FEATURES:
        lower = out[c].str.lower()
        canon = out[c].groupby(lower).agg(lambda x: x.value_counts().idxmax())
        out[c] = lower.map(canon)

    out[TARGET] = out[TARGET].str.rstrip(".").str.strip()
    out = out[out[TARGET].isin(CLASS_MAPPING)].copy()

    for c in NUM_FEATURES + ["fnlwgt", "educational-num"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    info["unknown_counts"] = {c: int((out[c] == "Unknown").sum()) for c in CAT_FEATURES}
    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    info["duplicates_removed"] = int(before - len(out))
    info["rows_out"] = int(len(out))
    return out, info


def fit_preprocessor(X_train: pd.DataFrame) -> dict:
    """Learn preprocessing parameters from TRAINING data only."""
    prep = {
        "num_medians": {c: float(pd.to_numeric(X_train[c], errors="coerce").median()) for c in NUM_FEATURES},
        "cat_levels": {c: sorted(X_train[c].astype(str).unique().tolist()) for c in CAT_FEATURES},
        "cat_modes": {c: str(X_train[c].astype(str).mode().iloc[0]) for c in CAT_FEATURES},
    }
    return prep


def apply_preprocessor(X: pd.DataFrame, prep: dict) -> pd.DataFrame:
    """Return a frame with exactly FEATURES, in order, with fixed dtypes."""
    missing = [c for c in FEATURES if c not in X.columns]
    if missing:
        raise KeyError(f"Missing input features: {missing}")
    out = X[FEATURES].copy()
    for c in NUM_FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(prep["num_medians"][c]).astype("float64")
    for c in CAT_FEATURES:
        s = out[c].where(out[c].notna(), "Unknown").astype(str)
        out[c] = s.astype(object)
    return out


def inspect_outliers(X_train: pd.DataFrame) -> dict:
    """Report (never delete) IQR outliers; extreme values like 99999 capital gain are valid census values."""
    rep = {}
    for c in NUM_FEATURES:
        s = X_train[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((s < lo) | (s > hi)).sum())
        rep[c] = {"min": float(s.min()), "median": float(s.median()), "max": float(s.max()),
                  "iqr_outliers": n, "pct": round(100 * n / len(s), 2)}
    return rep


# =============================================================================
# 4. MODEL TRAINING
# =============================================================================
def make_model() -> CatBoostClassifier:
    return CatBoostClassifier(**TRAIN_PARAMS)


def compute_metrics(y_true, proba, threshold: float = DECISION_THRESHOLD) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
    }


def cross_validate_model(X_train: pd.DataFrame, y_train: pd.Series, progress=None) -> dict:
    """5-fold stratified CV on the TRAINING split only; preprocessing is re-fit inside each fold."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    folds = []
    for i, (tr, va) in enumerate(skf.split(X_train, y_train), start=1):
        Xtr, Xva = X_train.iloc[tr], X_train.iloc[va]
        prep = fit_preprocessor(Xtr)
        model = make_model()
        model.fit(apply_preprocessor(Xtr, prep), y_train.iloc[tr], cat_features=CAT_FEATURES)
        proba = model.predict_proba(apply_preprocessor(Xva, prep))[:, 1]
        folds.append(compute_metrics(y_train.iloc[va], proba))
        if progress:
            progress(0.15 + 0.6 * i / CV_FOLDS, f"Cross-validation fold {i}/{CV_FOLDS}")
    summary = {
        m: {"mean": float(np.mean([f[m] for f in folds])), "std": float(np.std([f[m] for f in folds]))}
        for m in folds[0]
    }
    return {"folds": folds, "summary": summary}


def evaluate_model(model: CatBoostClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate on the untouched test set."""
    idx = list(model.classes_).index(CLASS_MAPPING[POSITIVE_CLASS])
    proba = model.predict_proba(X_test)[:, idx]
    pred = (proba >= DECISION_THRESHOLD).astype(int)
    p, r, f, s = precision_recall_fscore_support(y_test, pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    return {
        "metrics": compute_metrics(y_test, proba),
        "confusion_matrix": cm.tolist(),   # rows = actual, cols = predicted, order [<=50K, >50K]
        "per_class": {
            INV_CLASS_MAPPING[k]: {"precision": float(p[k]), "recall": float(r[k]),
                                   "f1": float(f[k]), "support": int(s[k])}
            for k in (0, 1)
        },
        "majority_baseline_accuracy": float(max(np.mean(y_test == 0), np.mean(y_test == 1))),
        "positive_rate_test": float(np.mean(y_test == 1)),
    }


def train_pipeline(progress=None) -> dict:
    """Full pipeline: load -> validate -> clean -> split -> fit -> CV -> evaluate -> persist."""
    progress = progress or (lambda f, m: None)
    t0 = time.time()

    progress(0.02, "Loading and validating dataset")
    path = find_dataset()
    raw = load_dataset(path)
    val_report = validate_dataset(raw)

    progress(0.06, "Cleaning data")
    df, clean_info = clean_dataset(raw)

    # education ordering for the UI (from the dataset's own numeric code)
    edu_order = (df.groupby("education")["educational-num"].median().sort_values().index.tolist())

    X = df[FEATURES]
    y = df[TARGET].map(CLASS_MAPPING).astype(int)

    progress(0.09, "Stratified 80/20 split")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
    )

    prep = fit_preprocessor(X_train_raw)               # learned on train only
    X_train = apply_preprocessor(X_train_raw, prep)
    X_test = apply_preprocessor(X_test_raw, prep)
    outliers = inspect_outliers(X_train)

    progress(0.12, "Cross-validating on the training split")
    cv = cross_validate_model(X_train_raw.reset_index(drop=True), y_train.reset_index(drop=True), progress)

    progress(0.78, "Training final CatBoost model")
    model = make_model()
    model.fit(X_train, y_train, cat_features=CAT_FEATURES)

    progress(0.92, "Evaluating on the untouched test set")
    ev = evaluate_model(model, X_test, y_test)

    importances = model.get_feature_importance(Pool(X_train, y_train, cat_features=CAT_FEATURES))
    fi = sorted(
        ({"feature": f, "importance": float(v)} for f, v in zip(FEATURES, importances)),
        key=lambda d: -d["importance"],
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": "CatBoostClassifier",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": round(time.time() - t0, 1),
        "versions": {"catboost": catboost.__version__, "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "dataset": {
            "file": path.name, "sha256": file_sha256(path),
            "raw_rows": val_report["rows"], "rows_after_cleaning": clean_info["rows_out"],
            "duplicates_removed": clean_info["duplicates_removed"],
            "unknown_counts": clean_info["unknown_counts"],
            "range_violations": val_report["range_violations"],
            "class_distribution": {k: int((y == v).sum()) for k, v in CLASS_MAPPING.items()},
        },
        "split": {"test_size": TEST_SIZE, "random_state": SPLIT_SEED, "stratified": True,
                  "n_train": int(len(X_train)), "n_test": int(len(X_test))},
        "features": FEATURES,
        "feature_types": {f: ("categorical" if f in CAT_FEATURES else "numeric") for f in FEATURES},
        "cat_features": CAT_FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
        "preprocessing": prep,
        "numeric_ranges": {k: list(v) for k, v in NUM_RANGES.items()},
        "education_order": edu_order,
        "target": {"name": TARGET, "class_mapping": CLASS_MAPPING, "positive_class": POSITIVE_CLASS},
        "decision_threshold": DECISION_THRESHOLD,
        "training_config": {**TRAIN_PARAMS, "cv_folds": CV_FOLDS,
                            "class_weights": "none (probabilities left uncalibrated-by-weighting)"},
        "outlier_inspection": outliers,
        "cv_results": cv,
        "test": ev,
        "feature_importance": fi,
    }
    progress(0.97, "Saving model and metadata")
    save_artifacts(model, meta)
    progress(1.0, "Done")
    logger.info("Training complete in %.1fs", time.time() - t0)
    return meta


# =============================================================================
# 5. MODEL PERSISTENCE
# =============================================================================
def save_artifacts(model: CatBoostClassifier, meta: dict) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_model = MODEL_PATH.with_suffix(".tmp.cbm")
    tmp_meta = META_PATH.with_suffix(".tmp.json")
    model.save_model(str(tmp_model))
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_model, MODEL_PATH)
    os.replace(tmp_meta, META_PATH)


def load_artifacts() -> tuple[CatBoostClassifier, dict]:
    """Load model + metadata and verify they belong together and match the code's schema."""
    if not (MODEL_PATH.is_file() and META_PATH.is_file()):
        raise FileNotFoundError("Model artifacts not found.")
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Artifact schema version mismatch.")
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    if list(model.feature_names_) != meta["features"] or meta["features"] != FEATURES:
        raise ValueError("Saved model features do not match the application schema.")
    if sorted(int(c) for c in model.classes_) != [0, 1]:
        raise ValueError("Unexpected class labels in saved model.")
    return model, meta


# =============================================================================
# 6. PREDICTION
# =============================================================================
def validate_input(record: dict, meta: dict) -> pd.DataFrame:
    """Validate a single raw input against the training schema and return a model-ready row."""
    if set(record) != set(meta["features"]):
        raise ValueError(f"Input fields must be exactly: {meta['features']}")
    for c in NUM_FEATURES:
        try:
            v = float(record[c])
        except (TypeError, ValueError):
            raise ValueError(f"'{c}' must be a number.")
        lo, hi = meta["numeric_ranges"][c]
        if not np.isfinite(v) or not (lo <= v <= hi):
            raise ValueError(f"'{c}' must be between {lo} and {hi}.")
    for c in CAT_FEATURES:
        if str(record[c]) not in meta["preprocessing"]["cat_levels"][c]:
            raise ValueError(f"'{record[c]}' is not a known value for '{c}'.")
    row = apply_preprocessor(pd.DataFrame([record]), meta["preprocessing"])
    assert list(row.columns) == meta["features"]
    return row


def predict_income(model: CatBoostClassifier, meta: dict, record: dict) -> dict:
    row = validate_input(record, meta)
    idx = list(model.classes_).index(CLASS_MAPPING[POSITIVE_CLASS])
    p_high = float(model.predict_proba(row)[0, idx])
    cls = int(p_high >= meta["decision_threshold"])
    return {"label": INV_CLASS_MAPPING[cls], "p_high": p_high, "p_low": 1.0 - p_high, "input": row.iloc[0].to_dict()}


# =============================================================================
# 7. ARTIFACT BOOTSTRAP (cached)
# =============================================================================
def _stamp() -> int:
    return MODEL_PATH.stat().st_mtime_ns + META_PATH.stat().st_mtime_ns


@st.cache_resource(show_spinner=False)
def _cached_bundle(stamp: int):
    return load_artifacts()


def run_training_with_ui() -> None:
    bar = st.progress(0.0, text="Starting…")
    train_pipeline(lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
    bar.empty()
    st.cache_resource.clear()


def get_bundle() -> tuple[CatBoostClassifier, dict]:
    """Load saved artifacts; (re)train once only if they're missing or unusable."""
    try:
        return _cached_bundle(_stamp())
    except Exception as exc:          # missing / corrupt / mismatched artifacts
        logger.warning("Artifacts unavailable (%s); training a new model.", exc)
    st.markdown(
        "<div class='card'><b>First run:</b> training the CatBoost model (one-time, about 1–3 minutes). "
        "It is saved to <code>artifacts/</code> and reused on every restart.</div>",
        unsafe_allow_html=True,
    )
    try:
        run_training_with_ui()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    return _cached_bundle(_stamp())


# =============================================================================
# 8. STYLING
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');
:root{
  --bg:#0b1220; --surface:#111a2e; --surface2:#0f1a30; --border:rgba(148,163,184,.16);
  --text:#e6ebf5; --muted:#93a0b8; --cyan:#22d3ee; --blue:#3b82f6;
}
html, body, .stApp, [data-testid="stAppViewContainer"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:radial-gradient(1100px 520px at 12% -8%, rgba(34,211,238,.10), transparent 60%),
        radial-gradient(900px 480px at 100% 0%, rgba(59,130,246,.12), transparent 55%), var(--bg); color:var(--text);}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{display:none !important;}
.block-container{max-width:1180px; padding-top:1.4rem; padding-bottom:4rem;}
h1,h2,h3,h4{font-family:'Sora','Inter',sans-serif; color:var(--text); letter-spacing:-.01em;}
p, li, span, label{color:var(--text);}
.muted{color:var(--muted);}
code{background:rgba(148,163,184,.14); color:#bae6fd; padding:.1rem .35rem; border-radius:6px;}

/* navigation */
[data-testid="stButtonGroup"]{justify-content:center;}
[data-testid="stButtonGroup"] button{background:rgba(17,26,46,.8); border:1px solid var(--border); color:var(--muted);
  border-radius:999px !important; padding:.35rem 1.1rem; font-weight:600; font-size:.9rem;}
[data-testid="stButtonGroup"] button p{color:inherit;}
[data-testid="stButtonGroup"] button[kind*="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"]{
  background:linear-gradient(135deg, rgba(34,211,238,.22), rgba(59,130,246,.28)); color:#e6ffff; border-color:rgba(34,211,238,.5);}

/* cards */
.card{background:linear-gradient(180deg, rgba(20,31,54,.92), rgba(15,24,42,.92)); border:1px solid var(--border);
  border-radius:18px; padding:1.25rem 1.4rem; box-shadow:0 10px 30px rgba(2,6,23,.35); margin-bottom:1rem;}
.card h3, .card h4{margin-top:0;}
[class*="st-key-grp_"]{background:linear-gradient(180deg, rgba(20,31,54,.92), rgba(15,24,42,.92)); border:1px solid var(--border);
  border-radius:18px; padding:1rem 1.2rem .6rem; margin-bottom:.9rem; box-shadow:0 10px 30px rgba(2,6,23,.30);}
.grp-title{font-family:'Sora',sans-serif; font-weight:600; font-size:.95rem; color:#cfe9ff; margin-bottom:.5rem; display:flex; gap:.5rem; align-items:center;}
.grp-title i{display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--cyan); box-shadow:0 0 12px var(--cyan);}

/* hero */
.eyebrow{display:inline-flex; gap:.5rem; align-items:center; padding:.3rem .8rem; border-radius:999px; font-size:.78rem; font-weight:600;
  letter-spacing:.06em; text-transform:uppercase; color:#9be7f7; background:rgba(34,211,238,.08); border:1px solid rgba(34,211,238,.28);}
.hero-title{font-family:'Sora',sans-serif; font-weight:800; font-size:3.1rem; line-height:1.05; margin:1rem 0 .8rem;}
.hero-title span{background:linear-gradient(90deg,#22d3ee,#60a5fa); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero-sub{color:#b4c0d6; font-size:1.02rem; line-height:1.65; max-width:560px;}
.hero-visual{background:linear-gradient(180deg, rgba(17,26,46,.9), rgba(11,18,32,.9)); border:1px solid var(--border); border-radius:22px;
  padding:.6rem; box-shadow:0 18px 50px rgba(2,6,23,.5);}
.hero-visual svg{width:100%; height:auto; display:block;}
@keyframes flow{to{stroke-dashoffset:-24;}}
.flow{animation:flow 2.4s linear infinite;}

/* chips, tiles, steps */
.chip{display:inline-block; padding:.3rem .75rem; margin:.2rem .3rem .2rem 0; border-radius:999px; border:1px solid var(--border);
  background:rgba(148,163,184,.08); font-size:.82rem; color:#cbd5e1;}
.tile{background:rgba(15,26,48,.9); border:1px solid var(--border); border-radius:16px; padding:1rem 1.1rem; height:100%;}
.tile .k{color:var(--muted); font-size:.74rem; letter-spacing:.07em; text-transform:uppercase; font-weight:600;}
.tile .v{font-family:'Sora',sans-serif; font-size:1.65rem; font-weight:700; margin-top:.25rem; color:#f1f5ff;}
.tile .s{color:var(--muted); font-size:.78rem; margin-top:.15rem;}
.steps{display:flex; gap:.6rem; flex-wrap:wrap; align-items:stretch;}
.step{flex:1 1 150px; background:rgba(15,26,48,.9); border:1px solid var(--border); border-radius:14px; padding:.85rem .9rem; position:relative;}
.step b{display:block; font-size:.9rem; margin-bottom:.2rem;}
.step small{color:var(--muted); font-size:.78rem; line-height:1.4; display:block;}
.step .n{position:absolute; top:-10px; left:12px; background:linear-gradient(135deg,#22d3ee,#3b82f6); color:#04121f; font-weight:700;
  font-size:.72rem; border-radius:999px; padding:.05rem .5rem;}
.dev-row{display:flex; justify-content:space-between; gap:1rem; padding:.45rem 0; border-bottom:1px dashed var(--border); font-size:.92rem;}
.dev-row:last-child{border-bottom:none;} .dev-row span:first-child{color:var(--muted);}

/* result card */
.result{border-radius:20px; padding:1.5rem 1.5rem 1.3rem; border:1px solid rgba(34,211,238,.35);
  background:linear-gradient(160deg, rgba(14,58,74,.65), rgba(15,24,42,.95)); box-shadow:0 18px 45px rgba(2,6,23,.55), 0 0 40px rgba(34,211,238,.08);}
.result.low{border-color:rgba(96,165,250,.35); background:linear-gradient(160deg, rgba(23,37,84,.6), rgba(15,24,42,.95)); box-shadow:0 18px 45px rgba(2,6,23,.55), 0 0 40px rgba(59,130,246,.08);}
.result .lab{color:var(--muted); font-size:.74rem; letter-spacing:.08em; text-transform:uppercase; font-weight:600;}
.result .big{font-family:'Sora',sans-serif; font-weight:800; font-size:2rem; margin:.3rem 0 .2rem; line-height:1.15;}
.result .big em{font-style:normal; color:var(--cyan);} .result.low .big em{color:#93c5fd;}
.prob{margin-top:1rem;} .prob .row{display:flex; justify-content:space-between; font-size:.85rem; color:#c5d0e4; margin-bottom:.3rem;}
.bar{height:10px; background:rgba(148,163,184,.18); border-radius:999px; overflow:hidden;}
.bar > div{height:100%; border-radius:999px; background:linear-gradient(90deg,#22d3ee,#3b82f6);}
.note{color:var(--muted); font-size:.8rem; line-height:1.55; margin-top:1rem;}
.placeholder{border:1px dashed rgba(148,163,184,.3); border-radius:20px; padding:2.2rem 1.4rem; text-align:center; color:var(--muted);}

/* inputs */
[data-testid="stWidgetLabel"] p{color:#9fb0cb !important; font-size:.82rem !important; font-weight:500 !important;}
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"]{background:var(--surface2) !important;
  border-color:rgba(148,163,184,.22) !important; border-radius:12px !important;}
div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"]:focus-within{border-color:var(--cyan) !important; box-shadow:0 0 0 1px rgba(34,211,238,.35);}
[data-testid="stNumberInput"] button{background:transparent !important; color:var(--muted) !important;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"]{
  background:linear-gradient(135deg,#22d3ee,#3b82f6) !important; border:none !important; color:#03111c !important; font-weight:700 !important;
  border-radius:12px !important; padding:.55rem 1.4rem !important; box-shadow:0 8px 24px rgba(34,211,238,.25); transition:transform .12s ease, box-shadow .12s ease;}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover{transform:translateY(-1px); box-shadow:0 12px 30px rgba(34,211,238,.35);}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p{color:#03111c !important;}
[data-testid="stBaseButton-secondary"]{border-radius:12px !important; background:rgba(17,26,46,.8) !important; border:1px solid var(--border) !important;}
[data-testid="stForm"]{border:none !important; padding:0 !important;}
[data-testid="stExpander"]{border:1px solid var(--border) !important; border-radius:14px !important; background:rgba(15,24,42,.6);}
.table{width:100%; border-collapse:collapse; font-size:.88rem;} .table th{color:var(--muted); font-weight:600; text-align:left; padding:.45rem .6rem; border-bottom:1px solid var(--border);}
.table td{padding:.45rem .6rem; border-bottom:1px solid rgba(148,163,184,.08);}
.footer{text-align:center; color:var(--muted); font-size:.78rem; margin-top:2.5rem;}
@media (max-width: 900px){ .hero-title{font-size:2.3rem;} }
</style>
"""


def html(s: str) -> None:
    """Render raw HTML safely through Markdown (strip indentation/blank lines that break HTML blocks)."""
    cleaned = "\n".join(line.strip() for line in s.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def tile(label: str, value: str, sub: str = "") -> str:
    return f"<div class='tile'><div class='k'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


HERO_SVG = """
<svg viewBox="0 0 560 430" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Features flow into a CatBoost model that outputs an income class">
<defs>
<linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#3b82f6"/></linearGradient>
<linearGradient id="m" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#14304f"/><stop offset="1" stop-color="#0d1a30"/></linearGradient>
<filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
</defs>
<text x="28" y="46" fill="#7f90ab" font-size="11" font-family="Inter,sans-serif" letter-spacing="1.5">INPUT FEATURES</text>
<text x="285" y="46" fill="#7f90ab" font-size="11" font-family="Inter,sans-serif" letter-spacing="1.5" text-anchor="middle">TRAINED MODEL</text>
<text x="472" y="46" fill="#7f90ab" font-size="11" font-family="Inter,sans-serif" letter-spacing="1.5" text-anchor="middle">OUTPUT</text>
<g stroke="#22d3ee" stroke-opacity=".55" stroke-width="1.5" fill="none" stroke-dasharray="4 8" class="flow">
<path d="M152 87 C185 87 185 200 215 200"/><path d="M152 137 C185 137 185 200 215 200"/><path d="M152 187 C185 187 185 200 215 200"/>
<path d="M152 237 C185 237 185 200 215 200"/><path d="M152 287 C185 287 185 200 215 200"/>
<path d="M355 200 C385 200 385 157 410 157"/><path d="M355 200 C385 200 385 257 410 257"/>
</g>
<g font-family="Inter,sans-serif" font-size="12" fill="#cfe0f5">
<rect x="28" y="70" width="124" height="34" rx="10" fill="#12213b" stroke="#24385c"/><text x="44" y="91">age</text>
<rect x="28" y="120" width="124" height="34" rx="10" fill="#12213b" stroke="#24385c"/><text x="44" y="141">education</text>
<rect x="28" y="170" width="124" height="34" rx="10" fill="#12213b" stroke="#24385c"/><text x="44" y="191">occupation</text>
<rect x="28" y="220" width="124" height="34" rx="10" fill="#12213b" stroke="#24385c"/><text x="44" y="241">hours / week</text>
<rect x="28" y="270" width="124" height="34" rx="10" fill="#12213b" stroke="#24385c"/><text x="44" y="291">capital gain</text>
</g>
<rect x="215" y="85" width="140" height="230" rx="22" fill="url(#m)" stroke="url(#g)" stroke-width="1.6" filter="url(#glow)"/>
<g stroke="#4aa8d8" stroke-width="1.2" fill="none" opacity=".9">
<path d="M245 140 L231 170 M245 140 L259 170 M231 170 L223 200 M231 170 L239 200 M259 170 L251 200 M259 170 L267 200"/>
<path d="M285 140 L271 170 M285 140 L299 170 M271 170 L263 200 M271 170 L279 200 M299 170 L291 200 M299 170 L307 200" transform="translate(0,0)"/>
<path d="M325 140 L311 170 M325 140 L339 170 M311 170 L303 200 M311 170 L319 200 M339 170 L331 200 M339 170 L347 200"/>
</g>
<g fill="#22d3ee">
<circle cx="245" cy="140" r="5"/><circle cx="285" cy="140" r="5"/><circle cx="325" cy="140" r="5"/>
</g>
<g fill="#3b82f6">
<circle cx="231" cy="170" r="4"/><circle cx="259" cy="170" r="4"/><circle cx="271" cy="170" r="4"/><circle cx="299" cy="170" r="4"/><circle cx="311" cy="170" r="4"/><circle cx="339" cy="170" r="4"/>
</g>
<g fill="#7dd3fc" opacity=".85">
<circle cx="223" cy="200" r="3"/><circle cx="239" cy="200" r="3"/><circle cx="251" cy="200" r="3"/><circle cx="267" cy="200" r="3"/>
<circle cx="263" cy="200" r="3"/><circle cx="279" cy="200" r="3"/><circle cx="291" cy="200" r="3"/><circle cx="307" cy="200" r="3"/>
<circle cx="303" cy="200" r="3"/><circle cx="319" cy="200" r="3"/><circle cx="331" cy="200" r="3"/><circle cx="347" cy="200" r="3"/>
</g>
<text x="285" y="250" fill="#f1f5ff" font-size="19" font-weight="700" font-family="Sora,Inter,sans-serif" text-anchor="middle">CatBoost</text>
<text x="285" y="270" fill="#8fa3c2" font-size="11" font-family="Inter,sans-serif" text-anchor="middle">gradient-boosted trees</text>
<text x="285" y="288" fill="#8fa3c2" font-size="11" font-family="Inter,sans-serif" text-anchor="middle">native categorical handling</text>
<g font-family="Inter,sans-serif">
<rect x="410" y="127" width="124" height="60" rx="14" fill="#0e3a4a" stroke="#22d3ee" stroke-opacity=".7"/>
<text x="428" y="153" fill="#e6ffff" font-size="20" font-weight="700" font-family="Sora,Inter,sans-serif">&gt;50K</text>
<rect x="428" y="165" width="88" height="6" rx="3" fill="#0a2633"/><rect x="428" y="165" width="58" height="6" rx="3" fill="url(#g)"/>
<rect x="410" y="227" width="124" height="60" rx="14" fill="#142447" stroke="#3b82f6" stroke-opacity=".6"/>
<text x="428" y="253" fill="#e6eeff" font-size="20" font-weight="700" font-family="Sora,Inter,sans-serif">&lt;=50K</text>
<rect x="428" y="265" width="88" height="6" rx="3" fill="#0d1733"/><rect x="428" y="265" width="30" height="6" rx="3" fill="#3b82f6"/>
</g>
<text x="472" y="318" fill="#7f90ab" font-size="10.5" font-family="Inter,sans-serif" text-anchor="middle">income class + probability</text>
<line x1="28" y1="350" x2="532" y2="350" stroke="#1d2c49"/>
<text x="280" y="384" fill="#8fa3c2" font-size="12" font-family="Inter,sans-serif" text-anchor="middle">Census attributes  →  trained CatBoost model  →  income category</text>
</svg>
"""


# =============================================================================
# 9. PAGES
# =============================================================================
def go_to(page: str) -> None:
    st.session_state["page"] = page


def fmt_pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def page_home(meta: dict) -> None:
    left, right = st.columns([1.08, 1], gap="large")
    with left:
        html("""
        <div class="eyebrow">● Supervised learning · Tabular classification</div>
        <div class="hero-title">Welcome to the <span>Income Prediction System</span></div>
        <p class="hero-sub">An end-to-end Machine Learning application that uses supervised learning to classify income categories based on demographic,
        educational, and employment-related attributes. The project focuses on building a reliable classification model, applying appropriate
        preprocessing techniques, and delivering real-time predictions through an interactive interface.</p>
        """)
        st.button("Start Prediction  →", type="primary", on_click=go_to, args=("Prediction",), key="cta_start")
    with right:
        html(f"<div class='hero-visual'>{HERO_SVG}</div>")

    t = meta["test"]["metrics"]
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(tile("Records used", f"{meta['dataset']['rows_after_cleaning']:,}", "after removing exact duplicates"), unsafe_allow_html=True)
    c2.markdown(tile("Input features", str(len(meta["features"])), "no race / gender"), unsafe_allow_html=True)
    c3.markdown(tile("Test ROC-AUC", f"{t['roc_auc']:.3f}", "held-out 20% test set"), unsafe_allow_html=True)
    c4.markdown(tile("Algorithm", "CatBoost", "CatBoostClassifier"), unsafe_allow_html=True)

    st.write("")
    a, b = st.columns([1.3, 1], gap="large")
    with a:
        html("""
        <div class="card"><h3>Project objective</h3>
        <p class="muted">Predict whether an individual's annual income falls in <b>&lt;=50K</b> or <b>&gt;50K</b> (binary classification) from the UCI Adult Census data.
        The dataset has income <i>categories</i>, not salaries, so the app never produces a numeric salary.</p>
        <h4 style="margin-top:1.1rem">Technology stack</h4>
        <span class="chip">Python</span><span class="chip">Pandas</span><span class="chip">NumPy</span><span class="chip">CatBoost</span>
        <span class="chip">Scikit-learn</span><span class="chip">Streamlit</span><span class="chip">Plotly</span></div>
        """)
    with b:
        html("""
        <div class="card"><h3>Developer</h3>
        <div class="dev-row"><span>Name</span><span>Yogesh Yadav</span></div>
        <div class="dev-row"><span>Education</span><span>B.Tech Data Science</span></div>
        <div class="dev-row"><span>College</span><span>Sushila Devi Bansal College of Engineering</span></div>
        <div class="dev-row"><span>Location</span><span>Indore, Madhya Pradesh, India</span></div></div>
        """)

    html("""
    <div class="card"><h3>Workflow</h3><div class="steps" style="margin-top:.9rem">
    <div class="step"><span class="n">1</span><b>Load &amp; validate</b><small>Schema and target checks</small></div>
    <div class="step"><span class="n">2</span><b>Clean</b><small>'?' → Unknown, duplicates removed</small></div>
    <div class="step"><span class="n">3</span><b>Stratified split</b><small>80% train / 20% test</small></div>
    <div class="step"><span class="n">4</span><b>CatBoost + 5-fold CV</b><small>Native categorical features</small></div>
    <div class="step"><span class="n">5</span><b>Evaluate</b><small>Untouched test set</small></div>
    <div class="step"><span class="n">6</span><b>Predict</b><small>Saved model, schema-checked</small></div>
    </div></div>
    """)


def page_prediction(model: CatBoostClassifier, meta: dict) -> None:
    html("""<h2 style="margin-bottom:.2rem">Predict income category</h2>
    <p class="muted" style="margin-top:0">Enter the attributes below. Only the features the trained model actually uses are shown.</p>""")

    lv = meta["preprocessing"]["cat_levels"]
    modes = meta["preprocessing"]["cat_modes"]
    med = meta["preprocessing"]["num_medians"]
    r = meta["numeric_ranges"]
    edu_opts = [e for e in meta["education_order"] if e in lv["education"]]

    def sel(label, col, key, options=None):
        options = options or lv[col]
        return st.selectbox(label, options, index=options.index(modes[col]) if modes[col] in options else 0, key=key)

    form_col, res_col = st.columns([1.55, 1], gap="large")
    with form_col:
        with st.form("predict_form", border=False):
            with st.container(key="grp_person"):
                html("<div class='grp-title'><i></i>Personal &amp; education</div>")
                c1, c2 = st.columns(2)
                with c1:
                    age = st.slider("Age (years)", r["age"][0], r["age"][1], int(round(med["age"])), key="in_age")
                with c2:
                    education = sel("Education", "education", "in_edu", edu_opts)
            with st.container(key="grp_work"):
                html("<div class='grp-title'><i></i>Employment</div>")
                c1, c2 = st.columns(2)
                with c1:
                    workclass = sel("Workclass", "workclass", "in_wc")
                with c2:
                    occupation = sel("Occupation", "occupation", "in_occ")
                hours = st.slider("Hours per week", r["hours-per-week"][0], r["hours-per-week"][1],
                                  int(round(med["hours-per-week"])), key="in_hours")
            with st.container(key="grp_household"):
                html("<div class='grp-title'><i></i>Marital status</div>")
                marital = sel("Marital status", "marital-status", "in_marital")
            with st.container(key="grp_money"):
                html("<div class='grp-title'><i></i>Capital income</div>")
                c1, c2 = st.columns(2)
                with c1:
                    gain = st.number_input("Capital gain (USD)", r["capital-gain"][0], r["capital-gain"][1], 0, step=100, key="in_gain")
                with c2:
                    loss = st.number_input("Capital loss (USD)", r["capital-loss"][0], r["capital-loss"][1], 0, step=50, key="in_loss")
            submitted = st.form_submit_button("Predict Income", type="primary")

    if submitted:
        record = {"age": age, "workclass": workclass, "education": education, "marital-status": marital,
                  "occupation": occupation, "capital-gain": gain, "capital-loss": loss, "hours-per-week": hours}
        try:
            st.session_state["last_prediction"] = predict_income(model, meta, record)
        except ValueError as e:
            st.session_state.pop("last_prediction", None)
            st.error(f"Invalid input: {e}")

    with res_col:
        pred = st.session_state.get("last_prediction")
        if not pred:
            html("""<div class="placeholder"><div style="font-size:1.6rem">◎</div>
            <b>No prediction yet</b><br>Fill in the form and press <b>Predict Income</b>.</div>""")
        else:
            high = pred["label"] == POSITIVE_CLASS
            lab = "&gt;50K" if high else "&lt;=50K"
            p = pred["p_high"]
            border = abs(p - meta["decision_threshold"]) < 0.10
            html(f"""
            <div class="result {'high' if high else 'low'}">
              <div class="lab">Prediction</div>
              <div class="big">Income Category: <em>{lab}</em></div>
              <div class="prob">
                <div class="row"><span>Model-estimated probability of &gt;50K</span><b>{fmt_pct(p)}</b></div>
                <div class="bar"><div style="width:{p*100:.1f}%"></div></div>
                <div class="row" style="margin-top:.6rem"><span>Model-estimated probability of &lt;=50K</span><b>{fmt_pct(pred['p_low'])}</b></div>
              </div>
              <div class="note">{'The estimate is close to the 50% decision boundary, so treat it as uncertain. ' if border else ''}
              This is a statistical estimate learned from historical census data, not a guaranteed outcome or a measure of the model's confidence.
              It does not predict an actual salary.</div>
            </div>
            """)
            with st.expander("Inputs sent to the model"):
                st.dataframe(pd.DataFrame([pred["input"]]).rename(columns=NICE), hide_index=True, width="stretch")


def plotly_base(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1"), margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def page_insights(meta: dict) -> None:
    ds, sp, tm = meta["dataset"], meta["split"], meta["test"]["metrics"]
    html("""<h2 style="margin-bottom:.2rem">Model insights</h2>
    <p class="muted" style="margin-top:0">Every number on this page was produced by the training run saved in <code>artifacts/</code>.</p>""")

    c = st.columns(5)
    c[0].markdown(tile("Algorithm", "CatBoost", "CatBoostClassifier"), unsafe_allow_html=True)
    c[1].markdown(tile("Dataset size", f"{ds['raw_rows']:,}", f"{ds['rows_after_cleaning']:,} after dedup"), unsafe_allow_html=True)
    c[2].markdown(tile("Train / test", f"{sp['n_train']:,} / {sp['n_test']:,}", "stratified 80 / 20"), unsafe_allow_html=True)
    c[3].markdown(tile("Input features", str(len(meta["features"])), f"{len(meta['cat_features'])} categorical · {len(NUM_FEATURES)} numeric"), unsafe_allow_html=True)
    c[4].markdown(tile("Trained", meta["trained_at_utc"][:10], f"in {meta['training_seconds']:.0f}s"), unsafe_allow_html=True)

    st.write("")
    html("<h3>Test-set performance</h3>")
    m = st.columns(4)
    m[0].markdown(tile("Accuracy", fmt_pct(tm["accuracy"]), f"majority baseline {fmt_pct(meta['test']['majority_baseline_accuracy'])}"), unsafe_allow_html=True)
    m[1].markdown(tile("Precision (&gt;50K)", fmt_pct(tm["precision"]), "of predicted &gt;50K, share correct"), unsafe_allow_html=True)
    m[2].markdown(tile("Recall (&gt;50K)", fmt_pct(tm["recall"]), "of actual &gt;50K, share found"), unsafe_allow_html=True)
    m[3].markdown(tile("F1 (&gt;50K)", fmt_pct(tm["f1"]), "harmonic mean"), unsafe_allow_html=True)
    st.write("")
    m = st.columns(3)
    m[0].markdown(tile("Balanced accuracy", fmt_pct(tm["balanced_accuracy"]), "mean recall of both classes"), unsafe_allow_html=True)
    m[1].markdown(tile("ROC-AUC", f"{tm['roc_auc']:.4f}", "ranking quality"), unsafe_allow_html=True)
    m[2].markdown(tile("PR-AUC", f"{tm['pr_auc']:.4f}", f"no-skill baseline ≈ {meta['test']['positive_rate_test']:.3f}"), unsafe_allow_html=True)

    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        html("<h3>Confusion matrix</h3>")
        cm = np.array(meta["test"]["confusion_matrix"])
        labels = ["<=50K", ">50K"]
        rowpct = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"{cm[i, j]:,}<br>{rowpct[i, j]*100:.1f}% of actual" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=rowpct, x=[f"Pred {l}" for l in labels], y=[f"Actual {l}" for l in labels],
                                   text=text, texttemplate="%{text}", colorscale=[[0, "#0f1a30"], [1, "#22b8e0"]],
                                   showscale=False, hoverinfo="skip", zmin=0, zmax=1))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(plotly_base(fig), width="stretch", config={"displayModeBar": False})
    with b:
        html("<h3>Feature importance</h3>")
        fi = sorted(meta["feature_importance"], key=lambda d: d["importance"])
        fig = go.Figure(go.Bar(x=[d["importance"] for d in fi], y=[NICE.get(d["feature"], d["feature"]) for d in fi],
                               orientation="h", marker=dict(color="#22b8e0"), hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
        fig.update_xaxes(title="CatBoost PredictionValuesChange", gridcolor="rgba(148,163,184,.12)")
        st.plotly_chart(plotly_base(fig), width="stretch", config={"displayModeBar": False})

    cv = meta["cv_results"]["summary"]
    pc = meta["test"]["per_class"]
    rows_cv = "".join(
        f"<tr><td>{n}</td><td>{cv[k]['mean']:.4f} ± {cv[k]['std']:.4f}</td></tr>"
        for n, k in [("Accuracy", "accuracy"), ("Precision (>50K)", "precision"), ("Recall (>50K)", "recall"),
                     ("F1 (>50K)", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]
    )
    rows_pc = "".join(
        f"<tr><td>{k}</td><td>{v['precision']:.3f}</td><td>{v['recall']:.3f}</td><td>{v['f1']:.3f}</td><td>{v['support']:,}</td></tr>"
        for k, v in pc.items()
    ).replace("<=", "&lt;=").replace(">50K</td><td>", "&gt;50K</td><td>")
    a, b = st.columns(2, gap="large")
    with a:
        html(f"<div class='card'><h4>{CV_FOLDS}-fold cross-validation (training split)</h4><table class='table'><tr><th>Metric</th><th>Mean ± std</th></tr>{rows_cv}</table></div>")
    with b:
        html(f"<div class='card'><h4>Per-class test results</h4><table class='table'><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>{rows_pc}</table></div>")

    a, b = st.columns([1, 1.1], gap="large")
    with a:
        html("""<div class="card"><h4>Why CatBoost?</h4>
        <p class="muted" style="font-size:.9rem">It handles categorical columns natively (no label or arbitrary integer encoding), works well on structured tabular data,
        can learn non-linear feature interactions, needs little manual preprocessing and exposes feature importance.
        This project trains <b>only</b> CatBoost, so it makes no claim that CatBoost beats other algorithms; the measured results above are what matter.</p></div>""")
        excl = "".join(f"<tr><td><code>{k}</code></td><td>{v}</td></tr>" for k, v in meta["excluded_features"].items())
        html(f"<div class='card'><h4>Columns not used as inputs</h4><table class='table'>{excl}</table></div>")
    with b:
        st.markdown("<div class='card' style='padding-bottom:.4rem'><h4>Training configuration</h4>", unsafe_allow_html=True)
        st.json({"split": meta["split"], "model_parameters": meta["training_config"],
                 "categorical_features": meta["cat_features"], "decision_threshold": meta["decision_threshold"],
                 "class_mapping": meta["target"]["class_mapping"], "library_versions": meta["versions"]}, expanded=False)
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Data preparation summary"):
        st.write(f"Raw rows: **{ds['raw_rows']:,}** · exact duplicates removed: **{ds['duplicates_removed']}** · "
                 f"class counts: {ds['class_distribution']}")
        st.write("Values converted from '?' to **Unknown**:", ds["unknown_counts"])
        st.write("Outlier inspection on the training split (IQR rule; flagged, **not** removed, because values such as a 99,999 capital gain are valid census entries):")
        st.dataframe(pd.DataFrame(meta["outlier_inspection"]).T, width="stretch")
    with st.expander("Retrain model"):
        st.caption("Retraining re-runs the full pipeline (about 1–3 minutes) and overwrites the saved artifacts.")
        if st.button("Retrain now", key="retrain"):
            run_training_with_ui()
            st.rerun()
    html("<div class='footer'>For learning and demonstration only. Not for decisions about real people.</div>")


# =============================================================================
# 10. MAIN
# =============================================================================
def main() -> None:
    st.set_page_config(page_title="Income Prediction System", page_icon="◎", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)

    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = "Home"

    model, meta = get_bundle()

    st.segmented_control("Navigation", PAGES, key="page", format_func=PAGE_LABELS.get, label_visibility="collapsed")
    if st.session_state.get("page") not in PAGES:     # user deselected the active tab
        st.session_state["page"] = "Home"
        st.rerun()
    st.write("")

    page = st.session_state["page"]
    if page == "Home":
        page_home(meta)
    elif page == "Prediction":
        page_prediction(model, meta)
    else:
        page_insights(meta)


def _in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if _in_streamlit():
    main()
elif __name__ == "__main__":
    if "--train" in sys.argv:
        m = train_pipeline(lambda f, msg: print(f"[{f:4.0%}] {msg}"))
        print(json.dumps(m["test"]["metrics"], indent=2))
    else:
        print("Run the app with:  streamlit run app.py\nTrain only with:    python app.py --train")
