"""
train_model.py
--------------
Builds, trains, evaluates and saves the Deep Neural Network.

Run:   python train_model.py
Optional: python train_model.py --data path/to/file.csv --epochs 30

Outputs (in models/):
    churn_model.keras   the trained network
    preprocessor.pkl    the fitted preprocessing pipeline
    metrics.json        real metrics computed on the 20% test set + history
"""

import argparse
import json
import os
import random
import sys

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing import (
    DATASET_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    clean_data,
    load_dataset,
    prepare_train_test,
    save_preprocessor,
)

SEED = 42
EPOCHS = 30
BATCH_SIZE = 32


def build_model(input_dim):
    """DNN: Input -> 64 ReLU -> Dropout 0.2 -> 32 ReLU -> 16 ReLU -> 1 Sigmoid."""
    from tensorflow import keras

    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(model, X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """Fit the model. 10% of the training rows are held out as validation data
    so the validation curves never touch the test set."""
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=2,
    )
    return history


def evaluate_model(model, X_test, y_test):
    """Real metrics on the untouched test set."""
    proba = model.predict(X_test, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "test_samples": int(len(y_test)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train the churn DNN")
    parser.add_argument("--data", default=DATASET_PATH, help="path to the Telco CSV")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    try:
        import tensorflow as tf
    except ImportError:
        sys.exit("TensorFlow is not installed. Run: pip install -r requirements.txt")

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # 1. Load + clean
    print(f"Loading dataset: {args.data}")
    try:
        df = clean_data(load_dataset(args.data))
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"ERROR: {err}")
    print(f"Rows: {len(df)}  |  churn rate: {df['ChurnFlag'].mean():.1%}")

    # 2. Split 80:20, fit preprocessing on train only
    X_train, X_test, y_train, y_test, preprocessor = prepare_train_test(df, seed=SEED)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    # 3. Build + train
    model = build_model(X_train.shape[1])
    model.summary()
    history = train_model(model, X_train, y_train, epochs=args.epochs)

    # 4. Evaluate on the test set
    metrics = evaluate_model(model, X_test, y_test)
    metrics["history"] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    metrics["epochs"] = args.epochs
    metrics["batch_size"] = BATCH_SIZE
    metrics["dataset_rows"] = int(len(df))

    # 5. Save everything
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    save_preprocessor(preprocessor)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Test-set results ===")
    for key in ("accuracy", "precision", "recall", "f1_score"):
        print(f"{key:>10}: {metrics[key]:.4f}")
    print("confusion matrix [[TN, FP], [FN, TP]]:", metrics["confusion_matrix"])
    print(f"\nSaved: {MODEL_PATH}\nSaved: {METRICS_PATH}")


if __name__ == "__main__":
    main()
