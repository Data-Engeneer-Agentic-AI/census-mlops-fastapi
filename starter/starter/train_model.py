# Script to train machine learning model.

import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    train_model,
)


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "census.csv"
MODEL_DIR = ROOT_DIR / "model"
SLICE_OUTPUT_PATH = ROOT_DIR / "slice_output.txt"


cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def save_object(obj, path):
    """Save a Python object using pickle."""
    with open(path, "wb") as file:
        pickle.dump(obj, file)


def compute_slice_metrics(
    data,
    feature,
    model,
    encoder,
    lb,
):
    """Compute model metrics for each value of a categorical feature."""
    output = []

    for value in sorted(data[feature].unique()):
        data_slice = data[data[feature] == value]

        X_slice, y_slice, _, _ = process_data(
            data_slice,
            categorical_features=cat_features,
            label="salary",
            training=False,
            encoder=encoder,
            lb=lb,
        )

        preds = inference(model, X_slice)

        precision, recall, fbeta = compute_model_metrics(
            y_slice,
            preds,
        )

        output.append(
            (
                value,
                len(data_slice),
                precision,
                recall,
                fbeta,
            )
        )

    return output


def main():
    """Train, evaluate, and save the Census classification model."""

    # Load data
    data = pd.read_csv(DATA_PATH)

    # Train-test split
    train, test = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["salary"],
    )

    # Process training data
    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=cat_features,
        label="salary",
        training=True,
    )

    # Process test data
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    # Train model
    model = train_model(X_train, y_train)

    # Model inference
    preds = inference(model, X_test)

    # Model metrics
    precision, recall, fbeta = compute_model_metrics(
        y_test,
        preds,
    )

    print("Model performance")
    print("-----------------")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {fbeta:.4f}")

    # Create model directory if needed
    MODEL_DIR.mkdir(exist_ok=True)

    # Save trained model and encoders
    save_object(model, MODEL_DIR / "model.pkl")
    save_object(encoder, MODEL_DIR / "encoder.pkl")
    save_object(lb, MODEL_DIR / "lb.pkl")

    print("\nSaved model files:")
    print(MODEL_DIR / "model.pkl")
    print(MODEL_DIR / "encoder.pkl")
    print(MODEL_DIR / "lb.pkl")

    # Compute slice performance for education
    slice_results = compute_slice_metrics(
        test,
        "education",
        model,
        encoder,
        lb,
    )

    with open(
        SLICE_OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        for (
            value,
            count,
            slice_precision,
            slice_recall,
            slice_fbeta,
        ) in slice_results:
            line = (
                f"education={value} | "
                f"count={count} | "
                f"precision={slice_precision:.4f} | "
                f"recall={slice_recall:.4f} | "
                f"f1={slice_fbeta:.4f}\n"
            )

            file.write(line)

    print(
        "\nSlice metrics saved to:",
        SLICE_OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
