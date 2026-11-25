import os
import numpy as np
import pytest
from src.models.static_classifier import (
    StaticSignClassifier,
    augment_landmarks,
)

@pytest.mark.parametrize("model_type", ["svm", "rf"])
def test_static_classifier_pipeline_and_prediction(model_type, tmp_path):
    rng = np.random.default_rng(42)
    # إنشاء بيانات صناعية لـ 3 حروف (60 عينة × 63 ميزة)
    X = rng.normal(size=(60, 63))
    y = np.array(["alef"] * 20 + ["baa"] * 20 + ["taa"] * 20)

    clf = StaticSignClassifier(model_type=model_type, random_state=42)
    clf.train(X, y, copies=0)
    acc = clf.evaluate(X, y)

    assert 0.0 <= acc <= 1.0

    label, conf = clf.predict_with_confidence(X[0])
    assert label in {"alef", "baa", "taa"}
    assert 0.0 <= conf <= 1.0

    model_file = tmp_path / f"{model_type}_model.pkl"
    clf.save(str(model_file))
    assert os.path.exists(model_file)

    loaded_model = StaticSignClassifier.load(str(model_file))
    preds = loaded_model.predict(X[:5])
    assert len(preds) == 5
def test_augment_landmarks_shape_and_labels():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 63)).astype(np.float32)
    y = np.array(["alef"] * 5 + ["baa"] * 5)

    X_aug, y_aug = augment_landmarks(X, y, copies=2)

    assert X_aug.shape == (30, 63)
    assert y_aug.shape == (30,)
    assert np.array_equal(y_aug, np.tile(y, 3))



def test_augment_landmarks_wrist_is_zero():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 63)).astype(np.float32)
    y = np.array(["alef"] * 10)

    X_aug, _ = augment_landmarks(X, y, copies=2)

    # Skip original samples and check augmented samples only
    augmented_samples = X_aug[len(X):]
    landmarks = augmented_samples.reshape(-1, 21, 3)

    assert np.allclose(landmarks[:, 0, :], 0.0, atol=1e-7)



def test_augment_landmarks_finite_values():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 63)).astype(np.float32)
    y = np.array(["alef"] * 10)

    X_aug, _ = augment_landmarks(X, y, copies=2)

    assert np.all(np.isfinite(X_aug))


def test_augment_landmarks_invalid_shape():
    X = np.random.default_rng(42).normal(size=(10, 60))
    y = np.array(["alef"] * 10)

    with pytest.raises(ValueError):
        augment_landmarks(X, y)


def test_augment_landmarks_invalid_values():
    X = np.random.default_rng(42).normal(size=(10, 63))
    X[0, 0] = np.nan
    y = np.array(["alef"] * 10)

    with pytest.raises(ValueError):
        augment_landmarks(X, y)
def test_augment_landmarks_mismatched_labels():
    X = np.random.default_rng(42).normal(size=(10, 63))
    y = np.array(["alef"] * 9)

    with pytest.raises(ValueError):
        augment_landmarks(X, y)


def test_augment_landmarks_negative_copies():
    X = np.random.default_rng(42).normal(size=(10, 63))
    y = np.array(["alef"] * 10)

    with pytest.raises(ValueError):
        augment_landmarks(X, y, copies=-1)
