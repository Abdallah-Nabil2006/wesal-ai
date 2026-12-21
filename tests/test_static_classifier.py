import os
import numpy as np
import pytest
from src.models.static_classifier import StaticSignClassifier, augment_landmarks


def test_augment_landmarks_geometric_normalization_and_no_nan():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(10, 21, 3)).astype(np.float32)
    raw[:, 0, :] = 0.0
    norms = np.max(np.linalg.norm(raw, axis=2), axis=1, keepdims=True)
    X = (raw / norms[:, :, None]).reshape(10, 63)
    y = np.array(["alef"] * 5 + ["baa"] * 5)

    X_aug, y_aug = augment_landmarks(X, y, copies=2, random_state=42)

    # 1. التحقق من الأبعاد والتسميات
    assert X_aug.shape == (30, 63)
    assert y_aug.shape == (30,)
    assert np.all(np.isfinite(X_aug))

    # 2. التحقق من تطبيع HandExtractor للنسخ المولّدة (الرسغ = 0 والمقياس الإقليدي الأقصى = 1)
    aug_only = X_aug[10:].reshape(-1, 21, 3)
    assert np.allclose(aug_only[:, 0, :], 0.0, atol=1e-6)

    max_dists = np.max(np.linalg.norm(aug_only, axis=2), axis=1)
    assert np.allclose(max_dists, 1.0, atol=1e-5)


def test_augment_landmarks_handles_zero_and_edge_cases():
    # صفوف صفرية بالكامل للتأكد من عدم ظهور NaN عند القسمة على الصفر
    X_zeros = np.zeros((4, 63), dtype=np.float32)
    y_zeros = np.array(["alef", "alef", "baa", "baa"])

    X_aug, y_aug = augment_landmarks(X_zeros, y_zeros, copies=2, random_state=42)

    assert X_aug.shape == (12, 63)
    assert len(y_aug) == 12
    assert np.all(np.isfinite(X_aug))


@pytest.mark.parametrize("model_type", ["svm", "rf", "xgb"])
def test_static_classifier_pipeline_and_prediction(model_type, tmp_path):
    if model_type == "xgb":
        pytest.importorskip("xgboost")

    rng = np.random.default_rng(42)
    # إنشاء بيانات صناعية صغيرة وسريعة لـ 3 حروف (36 عينة × 63 ميزة)
    X = rng.normal(size=(36, 63)).astype(np.float32)
    y = np.array(["alef"] * 12 + ["baa"] * 12 + ["taa"] * 12)

    clf = StaticSignClassifier(model_type=model_type, random_state=42)
    clf.train(X, y, copies=1)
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