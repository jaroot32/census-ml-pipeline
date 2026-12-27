import numpy as np
from sklearn.ensemble import RandomForestClassifier
from starter.ml.model import (
    train_model,
    inference,
    compute_model_metrics,
    save_model,
    load_model,
)

X = np.random.rand(20, 3)
y = np.array([0, 1] * 10)


def test_train_model():
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)


def test_inference():
    model = train_model(X, y)
    preds = inference(model, X)
    assert len(preds) == len(y)


def test_compute_model_metrics():
    model = train_model(X, y)
    preds = inference(model, X)
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= fbeta <= 1


def test_save_and_load_model(tmp_path):
    model = train_model(X, y)
    save_model(model, tmp_path / "test_model.joblib")
    loaded_model = load_model(tmp_path / "test_model.joblib")
    assert isinstance(loaded_model, RandomForestClassifier)
