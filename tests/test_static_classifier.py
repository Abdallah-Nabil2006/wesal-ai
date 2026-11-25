import os
import numpy as np
import pytest
from src.models.static_classifier import StaticSignClassifier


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