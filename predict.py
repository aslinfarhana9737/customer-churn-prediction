"""
predict.py
----------
Loads the SAVED model + preprocessor and predicts churn for one customer.
Nothing is trained here.
"""

import os

import numpy as np
import pandas as pd

from preprocessing import (
    CATEGORY_OPTIONS,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PREPROCESSOR_PATH,
    load_preprocessor,
)

LOW_RISK_LIMIT = 0.30     # probability below this  -> Low
HIGH_RISK_LIMIT = 0.60    # probability from this up -> High (in between: Medium)


def load_artifacts():
    """Return (model, preprocessor). Raises FileNotFoundError if not trained yet."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run 'python train_model.py' first."
        )
    from tensorflow import keras  # imported here so other modules load fast

    model = keras.models.load_model(MODEL_PATH)
    preprocessor = load_preprocessor()
    return model, preprocessor


def validate_customer(data):
    """Check the input dictionary. Raises ValueError with a clear message."""
    missing = [c for c in FEATURE_COLUMNS if c not in data]
    if missing:
        raise ValueError("Missing input fields: " + ", ".join(missing))

    for col in NUMERIC_FEATURES:
        try:
            value = float(data[col])
        except (TypeError, ValueError):
            raise ValueError(f"'{col}' must be a number.")
        if np.isnan(value) or value < 0:
            raise ValueError(f"'{col}' must be zero or a positive number.")

    for col, allowed in CATEGORY_OPTIONS.items():
        if data[col] not in allowed:
            raise ValueError(f"'{col}' must be one of: {', '.join(allowed)}.")


def risk_level(probability):
    if probability < LOW_RISK_LIMIT:
        return "Low"
    if probability < HIGH_RISK_LIMIT:
        return "Medium"
    return "High"


def predict_churn(data, model, preprocessor):
    """Predict churn for one customer (a dict with the 16 form fields)."""
    validate_customer(data)
    row = pd.DataFrame([{c: data[c] for c in FEATURE_COLUMNS}])
    for col in NUMERIC_FEATURES:
        row[col] = row[col].astype(float)

    features = preprocessor.transform(row).astype("float32")   # same pipeline as training
    probability = float(np.asarray(model.predict(features, verbose=0)).ravel()[0])

    return {
        "prediction": "Churn" if probability >= 0.5 else "Not Churn",
        "probability": probability,
        "probability_percent": round(probability * 100, 2),
        "risk": risk_level(probability),
    }
