# =============================================================================
# api.py - FastAPI service for the IEEE-CIS fraud detection model
#
# PURPOSE
#   Expose the trained LightGBM model (models/legacy/fraud_model.pkl) as a REST API
#   that returns a fraud decision and probability for one transaction.
#
# WHAT CHANGED IN THIS VERSION (1.1.0)
#   The original API accepted only a bare list of 379 numbers and silently
#   assumed they were in the model's internal order. A list in the wrong order
#   (for example the order used by app.py) produced wrong predictions with no
#   error. This version lets the client send features BY NAME and does the
#   ordering itself, using the names stored inside the model.
#
# LOGIC
#   1. POST /predict accepts {"features": {name: value, ...}} (recommended) or
#      the legacy {"features": [v1, v2, ...]} (model order, length-checked).
#   2. For the named form, values are placed in the model's own order, unknown
#      or missing names are rejected with HTTP 422, and null means "missing"
#      (NaN), which LightGBM handles natively.
#   3. The model output is turned into {fraud, probability, threshold} using
#      the same decision logic as the original file.
#
# IMPLEMENTATION
#   Small pure helper functions (names, row building, scoring) are kept apart
#   from the thin FastAPI endpoints, so the logic is easy to read and to test.
# =============================================================================
from typing import Dict, List, Optional, Tuple, Union

from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(__file__).resolve().parent / "models/legacy/fraud_model.pkl"

# fraud threshold value (max F1 on the validation fold)
FRAUD_THRESHOLD = 0.77

# how many names to list inside an error message
MAX_LISTED = 20

app = FastAPI(
    title="IEEE CIS Fraud Detection API",
    description="Real time fraud prediction API for IEEE CIS transaction data",
    version="1.1.0",
)

# load model at startup
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Failed to load model {e}")


class Transaction(BaseModel):
    # dict = values by feature name (recommended); list = legacy, model order
    features: Union[Dict[str, Optional[float]], List[float]]
    # dict form only: treat omitted features as missing (NaN) instead of error
    allow_missing: bool = False


# ----------------------------------------------------------------------------
# Helpers (no FastAPI inside, so they can be tested directly)
# ----------------------------------------------------------------------------
def get_feature_names(m) -> Optional[List[str]]:
    """Return the ordered feature names the model was trained with, or None."""
    names_fn = getattr(m, "feature_name", None)  # lightgbm.Booster
    if callable(names_fn):
        return list(names_fn())
    booster = getattr(m, "booster_", None)  # lightgbm sklearn wrapper
    if booster is not None:
        return list(booster.feature_name())
    names = getattr(m, "feature_names_in_", None)  # scikit-learn estimators
    if names is not None:
        return list(names)
    return None


def _preview(items: List[str]) -> str:
    """Format a short, readable list of names for an error message."""
    shown = ", ".join(items[:MAX_LISTED])
    extra = len(items) - MAX_LISTED
    return shown + (f" ... (+{extra} more)" if extra > 0 else "")


def row_from_dict(values: Dict[str, Optional[float]], names: List[str],
                  allow_missing: bool) -> List[float]:
    """Order a {name: value} dict by the model's names. Raises ValueError."""
    valid = set(names)

    # accept "card6_debit or credit" (used by app.py) for "card6_debit_or_credit"
    normalized: Dict[str, Optional[float]] = {}
    for key, val in values.items():
        key = key if key in valid else key.replace(" ", "_")
        if key in normalized:
            raise ValueError(f"Feature given more than once: {key}")
        normalized[key] = val

    unknown = sorted(k for k in normalized if k not in valid)
    if unknown:
        raise ValueError(f"Unknown feature names ({len(unknown)}): {_preview(unknown)}")

    missing = [n for n in names if n not in normalized]
    if missing and not allow_missing:
        raise ValueError(
            f"Missing {len(missing)} feature(s): {_preview(missing)}. "
            "Send them (use null for an unknown value) or set allow_missing=true."
        )

    # None / omitted -> NaN (LightGBM treats NaN as a missing value)
    return [np.nan if normalized.get(n) is None else float(normalized[n]) for n in names]


def row_from_list(values: List[float], names: Optional[List[str]]) -> List[float]:
    """Legacy positional input: only check the length. Raises ValueError."""
    if names is not None and len(values) != len(names):
        raise ValueError(
            f"Expected {len(names)} values in model order but got {len(values)}. "
            "Prefer sending features by name (GET /features lists the order)."
        )
    return list(values)


def score(m, row: List[float]) -> Tuple[int, Optional[float]]:
    """Run the model on one row and return (fraud 0/1, probability or None)."""
    input_array = np.array(row, dtype=float).reshape(1, -1)

    # predict probabilities & class labels
    raw_output = m.predict(input_array)

    if hasattr(m, "predict_proba"):
        prediction = int(raw_output[0])
        proba = float(m.predict_proba(input_array)[0][1])
    elif 0 <= raw_output[0] <= 1 and not isinstance(raw_output[0], (int, np.integer)):
        # lightgbm.Booster: predict() already returns the fraud probability
        proba = float(raw_output[0])
        prediction = 1 if proba >= FRAUD_THRESHOLD else 0
    else:
        prediction = int(raw_output[0])
        proba = None
    return prediction, proba


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/")
def root():
    """Health check: is the service up and is the model loaded?"""
    names = get_feature_names(model) if model is not None else None
    return {
        "status": "running",
        "model_loaded": model is not None,
        "n_features": len(names) if names is not None else None,
    }


@app.get("/features")
def features():
    """List the feature names in the exact order the model expects."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    names = get_feature_names(model)
    if names is None:
        raise HTTPException(status_code=501, detail="Model does not expose feature names")
    return {"count": len(names), "names": names}


@app.post("/predict")
def predict(data: Transaction):
    """Predict fraud for one transaction (features by name, or legacy list)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    names = get_feature_names(model)
    try:
        if isinstance(data.features, dict):
            if names is None:
                raise HTTPException(
                    status_code=501,
                    detail="Model does not expose feature names; send a list instead",
                )
            row = row_from_dict(data.features, names, data.allow_missing)
        else:
            row = row_from_list(data.features, names)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    prediction, proba = score(model, row)

    result = {"fraud": prediction}
    if proba is not None:
        result["probability"] = round(proba, 6)
        result["threshold"] = FRAUD_THRESHOLD
    return result
