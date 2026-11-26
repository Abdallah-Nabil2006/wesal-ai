import os
from types import SimpleNamespace
import numpy as np
import pytest

from src.models.static_classifier import StaticSignClassifier, augment_landmarks
from src.vision.hand_extractor import HandExtractor


def _make_normalized_hand(rng: np.random.Generator, offset: np.ndarray | None = None) -> np.ndarray:
    """توليد عينة يد مطبّعة بنفس معايير HandExtractor."""
    raw = rng.normal(loc=0.5, scale=0.15, size=(21, 3)).astype(np.float32)
    if offset is not None:
        raw += offset
    landmarks = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in raw]
    vec = HandExtractor.normalize_landmarks(landmarks)
    assert vec is not None
    return vec


def test_augment_landmarks_shapes_balance_and_determinism():
    rng = np.random.default_rng(123)
    X = np.vstack([_make_normalized_hand(rng) for _ in range(15)])
    y = np.array(["alef"] * 5 + ["baa"] * 5 + ["taa"] * 5)

    X_aug1, y_aug1 = augment_landmarks(X, y, copies=2, random_state=42)
    X_aug2, y_aug2 = augment_landmarks(X, y, copies=2, random_state=42)

    # الشكل وعدد النسخ
    assert X_aug1.shape == (45, 63)
    assert y_aug1.shape == (45,)

    # تطابق النتائج مع نفس الـ Seed
    np.testing.assert_allclose(X_aug1, X_aug2)
    assert np.array_equal(y_aug1, y_aug2)

    # الحفاظ على نسب الفئات
    unique, counts = np.unique(y_aug1, return_counts=True)
    assert dict(zip(unique, counts)) == {"alef": 15, "baa": 15, "taa": 15}


def test_augment_landmarks_matches_hand_extractor_normalization_and_no_nan():
    rng = np.random.default_rng(7)
    X = np.vstack([_make_normalized_hand(rng) for _ in range(10)])
    # إضافة عينة صفرية لاختبار الحماية من القسمة على صفر و NaN
    X[0] = 0.0
    y = np.array(["alef"] * 5 + ["baa"] * 5)

    X_aug, _ = augment_landmarks(X, y, copies=3, random_state=42)

    assert np.all(np.isfinite(X_aug)), "Found NaN or Inf in augmented landmarks!"

    pts = X_aug.reshape(-1, 21, 3)
    # المعصم (نقطة 0) يجب أن يظل عند الأصل [0, 0, 0]
    np.testing.assert_allclose(pts[:, 0, :], 0.0, atol=1e-6)

    # أقصى مسافة إقليدية 3D لكل عينة صالحة يجب أن تساوي 1.0 تماماً مثل HandExtractor
    non_zero_mask = np.max(np.abs(X_aug), axis=1) > 1e-6
    max_euclidean = np.max(np.linalg.norm(pts[non_zero_mask], axis=2), axis=1)
    np.testing.assert_allclose(max_euclidean, 1.0, atol=1e-5)


def test_augmentation_improves_generalization_on_rotated_test_set():
    """التحقق من أثر Augmentation على مجموعة اختبار منفصلة ذات إمالة وتفاوت مقياس."""
    rng = np.random.default_rng(99)

    # 3 أنماط يد أساسية (حروف متميزة)
    prototypes = [
        np.array([0.2, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.25, 0.05], dtype=np.float32),
        np.array([-0.2, -0.15, -0.05], dtype=np.float32),
    ]
    labels = ["alef", "baa", "taa"]

    X_train_list, y_train_list = [], []
    X_test_list, y_test_list = [], []

    for proto, label in zip(prototypes, labels):
        # بيانات التدريب بزوايا ثابتة تقريباً
        for _ in range(15):
            base = _make_normalized_hand(rng, offset=proto)
            X_train_list.append(base)
            y_train_list.append(label)

        # بيانات الاختبار المنفصلة بإمالة واقعية (±11 درجة)
        for _ in range(20):
            test_vec = _make_normalized_hand(rng, offset=proto)
            pts = test_vec.reshape(21, 3)
            theta = rng.uniform(np.deg2rad(8.0), np.deg2rad(12.0)) * rng.choice([-1.0, 1.0])
            c, s = np.cos(theta), np.sin(theta)
            rot_pts = pts.copy()
            rot_pts[:, 0] = pts[:, 0] * c - pts[:, 1] * s
            rot_pts[:, 1] = pts[:, 0] * s + pts[:, 1] * c
            rot_pts /= np.max(np.linalg.norm(rot_pts, axis=1))
            X_test_list.append(rot_pts.reshape(63))
            y_test_list.append(label)

    X_train = np.vstack(X_train_list)
    y_train = np.array(y_train_list)
    X_test = np.vstack(X_test_list)
    y_test = np.array(y_test_list)

    clf_no_aug = StaticSignClassifier(model_type="svm", random_state=42)
    clf_no_aug.train(X_train, y_train, copies=0)
    acc_before = clf_no_aug.evaluate(X_test, y_test)

    clf_with_aug = StaticSignClassifier(model_type="svm", random_state=42)
    clf_with_aug.train(X_train, y_train, copies=3)
    acc_after = clf_with_aug.evaluate(X_test, y_test)

    assert acc_after >= acc_before


@pytest.mark.parametrize("model_type", ["svm", "rf"])
def test_static_classifier_pipeline_and_prediction(model_type, tmp_path):
    rng = np.random.default_rng(42)
    X = np.vstack([_make_normalized_hand(rng) for _ in range(60)])
    y = np.array(["alef"] * 20 + ["baa"] * 20 + ["taa"] * 20)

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