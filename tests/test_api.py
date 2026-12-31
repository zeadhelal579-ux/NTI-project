# =============================================================================
# test_api.py - checks for the by-name input of api.py
#
# PURPOSE
#   Verify that features sent by name land in the right model position, that
#   bad input is rejected with HTTP 422, and that the fraud decision follows
#   the 0.77 threshold. A small stub model is used, so lightgbm is not needed.
#
# HOW TO RUN (from the project root, next to api.py)
#   python test_api.py          # plain runner, no extra packages
#   pytest -q test_api.py       # or with pytest
#
# IMPLEMENTATION
#   Endpoint functions are called directly (api.predict(...)) with real
#   Transaction objects, so request parsing by pydantic is exercised too.
# =============================================================================
import math

import numpy as np
from fastapi import HTTPException

import api

REAL_MODEL = api.model  # whatever api.py managed to load from models/

NAMES = ["TransactionDT", "TransactionAmt", "card1", "card6_debit_or_credit"]


class StubModel:
    """Mimics a lightgbm.Booster: feature_name() and predict() only."""

    def __init__(self, proba=0.1):
        self.proba = proba
        self.last_input = None

    def feature_name(self):
        return list(NAMES)

    def predict(self, x):
        self.last_input = np.array(x, dtype=float)
        return np.array([self.proba])


def use_model(m):
    """Swap the model used by api.py (returns the previous one)."""
    old, api.model = api.model, m
    return old


def call(features, **kw):
    """Call the /predict endpoint function with a Transaction payload."""
    return api.predict(api.Transaction(features=features, **kw))


def expect_http(code, fn):
    """Assert that fn() raises HTTPException with the given status code."""
    try:
        fn()
    except HTTPException as e:
        assert e.status_code == code, f"expected {code}, got {e.status_code}: {e.detail}"
        return str(e.detail)
    raise AssertionError(f"expected HTTP {code}, but no error was raised")


def test_by_name_is_ordered_like_the_model():
    m = StubModel()
    old = use_model(m)
    try:
        # keys deliberately NOT in model order
        call({"card6_debit_or_credit": 1, "card1": 10000, "TransactionAmt": 68.5, "TransactionDT": 86400})
        assert m.last_input.tolist() == [[86400.0, 68.5, 10000.0, 1.0]]
    finally:
        use_model(old)


def test_null_and_allow_missing_become_nan():
    m = StubModel()
    old = use_model(m)
    try:
        call({"TransactionDT": 1, "TransactionAmt": 2, "card1": None, "card6_debit_or_credit": 0})
        assert math.isnan(m.last_input[0][2])
        call({"TransactionDT": 1, "TransactionAmt": 2}, allow_missing=True)
        assert math.isnan(m.last_input[0][2]) and math.isnan(m.last_input[0][3])
    finally:
        use_model(old)


def test_missing_unknown_and_duplicate_names_are_422():
    old = use_model(StubModel())
    try:
        msg = expect_http(422, lambda: call({"TransactionDT": 1}))
        assert "Missing 3" in msg
        msg = expect_http(422, lambda: call({**dict.fromkeys(NAMES, 0), "oops": 1}))
        assert "oops" in msg
        msg = expect_http(422, lambda: call({**dict.fromkeys(NAMES, 0), "card6_debit or credit": 1}))
        assert "more than once" in msg
    finally:
        use_model(old)


def test_alias_with_spaces_is_accepted():
    m = StubModel()
    old = use_model(m)
    try:
        call({"TransactionDT": 1, "TransactionAmt": 2, "card1": 3, "card6_debit or credit": 4})
        assert m.last_input.tolist() == [[1.0, 2.0, 3.0, 4.0]]
    finally:
        use_model(old)


def test_legacy_list_still_works_and_length_is_checked():
    m = StubModel()
    old = use_model(m)
    try:
        call([1, 2, 3, 4])
        assert m.last_input.tolist() == [[1.0, 2.0, 3.0, 4.0]]
        msg = expect_http(422, lambda: call([1, 2, 3]))
        assert "Expected 4" in msg
    finally:
        use_model(old)


def test_threshold_decision_and_response_shape():
    old = use_model(StubModel(proba=0.90))
    try:
        r = call(dict.fromkeys(NAMES, 0))
        assert r == {"fraud": 1, "probability": 0.9, "threshold": 0.77}
        api.model.proba = 0.76
        assert call(dict.fromkeys(NAMES, 0))["fraud"] == 0
        api.model.proba = 0.77
        assert call(dict.fromkeys(NAMES, 0))["fraud"] == 1
    finally:
        use_model(old)


def test_features_and_root_endpoints():
    old = use_model(StubModel())
    try:
        assert api.features() == {"count": 4, "names": NAMES}
        assert api.root() == {"status": "running", "model_loaded": True, "n_features": 4}
    finally:
        use_model(old)


def test_model_not_loaded_is_503():
    old = use_model(None)
    try:
        expect_http(503, lambda: call({"TransactionDT": 1}))
        expect_http(503, api.features)
        assert api.root()["model_loaded"] is False
    finally:
        use_model(old)


def test_real_model_smoke():
    """Only runs when models/fraud_model.pkl really loaded (needs lightgbm)."""
    if REAL_MODEL is None:
        print("   (skipped: real model not loaded here)")
        return
    names = api.get_feature_names(REAL_MODEL)
    assert names is not None and len(names) > 0
    r = call(dict.fromkeys(names, None))  # all values unknown -> all NaN
    assert r["fraud"] in (0, 1) and 0.0 <= r["probability"] <= 1.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} checks passed")