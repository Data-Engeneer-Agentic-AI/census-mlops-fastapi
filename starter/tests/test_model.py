import numpy as np
from sklearn.ensemble import RandomForestClassifier

from starter.ml.model import (
    compute_model_metrics,
    inference,
    train_model,
)


def test_train_model():
    """Test that train_model returns a trained RandomForestClassifier."""
    X_train = np.array(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(X_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")


def test_inference():
    """Test that inference returns predictions of the expected shape."""
    X_train = np.array(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(X_train, y_train)

    predictions = inference(model, X_train)

    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == y_train.shape
    assert set(predictions).issubset({0, 1})


def test_compute_model_metrics():
    """Test precision, recall, and F1 metric computation."""
    y = np.array([0, 0, 1, 1])
    preds = np.array([0, 0, 1, 1])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == 1.0
    assert recall == 1.0
    assert fbeta == 1.0
