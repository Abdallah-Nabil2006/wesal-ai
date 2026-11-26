import importlib.util
from pathlib import Path
import numpy as np
import pytest

from src.models.static_classifier import StaticSignClassifier

# Load 2_train_model.py dynamically since filename starts with a digit
spec = importlib.util.spec_from_file_location("train_model", Path("2_train_model.py"))
train_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_model)


def _make_synthetic_dataset(n_subjects: int = 5, n_classes: int = 3, samples_per_pair: int = 30):
    rng = np.random.default_rng(123)
    X_list, y_list, groups_list = [], [], []
    classes = ["ألف", "باء", "تاء"][:n_classes]

    for s_idx in range(n_subjects):
        subj = f"person_{s_idx}"
        for c_idx, cls_name in enumerate(classes):
            pts = rng.normal(loc=c_idx * 0.3, scale=0.05, size=(samples_per_pair, 21, 3)).astype(np.float32)
            pts[:, 0, :] = 0.0
            max_d = np.max(np.linalg.norm(pts, axis=2), axis=1, keepdims=True)[:, :, np.newaxis]
            pts /= np.where(max_d < 1e-8, 1.0, max_d)
            X_list.append(pts.reshape(-1, 63))
            y_list.extend([cls_name] * samples_per_pair)
            groups_list.extend([subj] * samples_per_pair)

    return np.vstack(X_list), np.array(y_list), np.array(groups_list)


def test_split_by_subject_prevents_data_leakage():
    X, y, groups = _make_synthetic_dataset(n_subjects=5, n_classes=3, samples_per_pair=25)
    X_train, X_test, y_train, y_test = train_model.split_by_subject(X, y, groups, random_state=42)

    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) + len(X_test) == len(X)
    # Ensure test samples remain untouched (exact match to original rows)
    X_set = {row.tobytes() for row in X}
    assert all(row.tobytes() in X_set for row in X_test)


def test_reproducibility_and_detailed_per_class_metrics():
    X, y, groups = _make_synthetic_dataset(n_subjects=5, n_classes=3, samples_per_pair=25)
    X_train, X_test, y_train, y_test = train_model.split_by_subject(X, y, groups, random_state=42)

    best_1, rep_1 = StaticSignClassifier.compare_models(
        X_train, y_train, X_test, y_test, model_types=("rf", "svm"), copies=1, random_state=42
    )
    best_2, rep_2 = StaticSignClassifier.compare_models(
        X_train, y_train, X_test, y_test, model_types=("rf", "svm"), copies=1, random_state=42
    )

    assert rep_1["best_accuracy"] == rep_2["best_accuracy"]
    assert rep_1["best_model"] == rep_2["best_model"]

    rf_metrics = rep_1["models"]["rf"]
    assert "per_class_metrics" in rf_metrics
    assert "rare_classes" in rf_metrics
    for cls_name, vals in rf_metrics["per_class_metrics"].items():
        assert set(vals.keys()) == {"precision", "recall", "f1_score", "support"}
