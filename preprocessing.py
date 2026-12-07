"""
preprocessing.py
----------------
Everything related to loading, cleaning and transforming the Telco dataset.

The SAME preprocessor object that is fitted here (on training data only) is
saved to models/preprocessor.pkl and re-used by predict.py, so the Predict
page transforms a customer exactly the way the training data was transformed.
"""

import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.keras")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# --------------------------------------------------------------------------
# Features (exactly the 16 inputs of the Customer Prediction form)
# --------------------------------------------------------------------------
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
TARGET = "Churn"          # "Yes" / "No" in the CSV
TARGET_FLAG = "ChurnFlag"  # 1 / 0 (created by clean_data)

# Allowed values for the categorical inputs (used by the form + validation)
CATEGORY_OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


# --------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------
def load_dataset(source=None):
    """Read the Telco CSV.

    `source` can be a file path, a file-like object (e.g. a Streamlit upload)
    or None (then the default dataset/ path is used).
    Raises FileNotFoundError / ValueError with a friendly message.
    """
    if source is None:
        source = DATASET_PATH
    if isinstance(source, (str, os.PathLike)) and not os.path.exists(source):
        raise FileNotFoundError(
            f"Dataset not found at '{source}'. Download the IBM Telco Customer "
            "Churn CSV from Kaggle and place it in the dataset/ folder."
        )
    try:
        df = pd.read_csv(source)
    except Exception as exc:  # unreadable / not a CSV
        raise ValueError(f"Could not read the CSV file: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in FEATURE_COLUMNS + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing)
        )
    return df


def clean_data(df):
    """Return a cleaned copy of the raw dataframe.

    - TotalCharges is text in the original file (blank for new customers):
      convert to numbers, blanks become NaN (imputed later, on training data).
    - SeniorCitizen 0/1 becomes "No"/"Yes" so it behaves like the other
      Yes/No inputs.
    - Adds ChurnFlag (1 = churned, 0 = stayed).
    """
    df = df.copy()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    for col in CATEGORICAL_FEATURES + [TARGET]:
        text = df[col].astype("object")
        df[col] = text.where(text.isna(), text.astype(str).str.strip())

    df = df[df[TARGET].isin(["Yes", "No"])].reset_index(drop=True)
    df[TARGET_FLAG] = (df[TARGET] == "Yes").astype(int)
    return df


# --------------------------------------------------------------------------
# Preprocessing pipeline
# --------------------------------------------------------------------------
def build_preprocessor():
    """Unfitted preprocessing pipeline.

    Numbers: fill missing with the median, then standardise.
    Categories: fill missing with the most common value, then one-hot encode
    (unknown categories at prediction time are ignored instead of crashing).
    """
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def prepare_train_test(df, test_size=0.2, seed=42):
    """Split 80:20 FIRST, then fit the preprocessor on the training part only.

    This prevents data leakage (the test set never influences the medians,
    means, scaling or encoding).
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_FLAG].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train).astype("float32")  # fit on train only
    X_test_t = preprocessor.transform(X_test).astype("float32")        # transform only
    return X_train_t, X_test_t, y_train, y_test, preprocessor


def save_preprocessor(preprocessor, path=PREPROCESSOR_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path=PREPROCESSOR_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Preprocessor not found. Run 'python train_model.py' first."
        )
    return joblib.load(path)
