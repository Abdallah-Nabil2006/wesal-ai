"""
test_word_models.py
===================
اختبارات وحدة (Unit Tests) لمسارات موديلات الكلمات و benchmark الـ Step 4:

- هندسة خصائص Track A وتحويل شكل aeon.
- تقييم المسارات (نجاح / فشل) واختيار الفائز.
- تشغيل الـ benchmark كامل على بيانات صناعية + كتابة التقارير.

كل الاختبارات بتشتغل على بيانات صناعية صغيرة، فمش محتاجة
``data/words/processed`` (اللي مش محفوظ في الريبو).
"""

import json
import os
import sys

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from experiments.benchmark_words import (  # noqa: E402
    build_report,
    load_benchmark_split,
    main as benchmark_main,
    make_synthetic_dataset,
    render_markdown,
    run_benchmark,
    write_reports,
)
from src.models.words.base import (  # noqa: E402
    AeonCollectionTransformer,
    TrackResult,
    evaluate_model,
    select_winner,
    winner_reason,
)
from src.models.words.temporal_xgb import (  # noqa: E402
    build_track_a_models,
    TemporalWindowFeatures,
    expected_feature_count,
)
from src.vision.sequence_preprocessor import (  # noqa: E402
    EXPECTED_FEATURE_DIM,
    TARGET_SEQUENCE_LENGTH,
)


# =====================================
# Helpers / Fixtures
# =====================================

@pytest.fixture(scope="module")
def synthetic_split():
    """تقسيمة Subject-Disjoint صغيرة على بيانات صناعية."""
    split, data_source = load_benchmark_split(synthetic=True, test_size=0.25, random_state=42)
    assert data_source == "synthetic"
    return split


def _toy_split(n_train: int = 12, n_test: int = 6):
    """تقسيمة مصغّرة بحجم صغير جداً لاختبارات التقييم."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_train + n_test, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM)).astype(np.float32)
    y = np.array(["a", "b", "c"] * ((n_train + n_test) // 3) + ["a"] * ((n_train + n_test) % 3))
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


class _BrokenModel:
    """موديل بيفشل في التدريب عمداً، للتأكد إن الفشل بيتسجل مش بيتخفي."""

    def fit(self, X, y):  # noqa: ARG002
        raise RuntimeError("boom")

    def predict(self, X):  # noqa: ARG002
        return []


# =====================================
# Track A - Temporal Windows
# =====================================

def test_temporal_features_shape_and_values():
    X = np.random.default_rng(1).normal(size=(7, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM))
    features = TemporalWindowFeatures(n_windows=3).fit_transform(X)

    assert features.shape == (7, expected_feature_count(EXPECTED_FEATURE_DIM, 3))
    assert np.all(np.isfinite(features))


def test_temporal_features_rejects_non_3d_input():
    with pytest.raises(ValueError):
        TemporalWindowFeatures().fit_transform(np.zeros((5, 10)))


def test_aeon_collection_transformer_swaps_axes():
    X = np.zeros((4, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM))
    transformed = AeonCollectionTransformer().fit_transform(X)
    assert transformed.shape == (4, EXPECTED_FEATURE_DIM, TARGET_SEQUENCE_LENGTH)


# =====================================
# Evaluation + Winner
# =====================================

def test_evaluate_model_returns_metrics():
    X_train, y_train, X_test, y_test = _toy_split()
    model = Pipeline([
        ("features", TemporalWindowFeatures()),
        ("clf", RandomForestClassifier(n_estimators=10, random_state=42)),
    ])

    result = evaluate_model("Track A", "toy RF", model, X_train, y_train, X_test, y_test)

    assert result.status == "ok"
    assert result.error is None
    assert 0.0 <= result.accuracy <= 1.0
    assert 0.0 <= result.macro_f1 <= 1.0
    assert result.inference_ms_per_sample >= 0.0
    assert result.train_time_s >= 0.0
    assert result.predictions is not None
    assert len(result.predictions) == len(y_test)


def test_evaluate_model_captures_failure():
    X_train, y_train, X_test, y_test = _toy_split()

    result = evaluate_model("Track X", "broken", _BrokenModel(), X_train, y_train, X_test, y_test)

    assert result.status == "failed"
    assert "boom" in result.error
    assert result.accuracy is None and result.macro_f1 is None


def test_select_winner_uses_macro_f1_then_latency():
    results = [
        TrackResult("Track A", "a", accuracy=0.9, macro_f1=0.80, inference_ms_per_sample=1.0),
        TrackResult("Track B", "b", accuracy=0.8, macro_f1=0.85, inference_ms_per_sample=2.0),
        TrackResult("Track C", "c", accuracy=0.8, macro_f1=0.85, inference_ms_per_sample=0.5),
    ]
    winner = select_winner(results)
    assert winner is not None
    # نفس Macro F1 و نفس Accuracy -> أقل زمن استدلال
    assert winner.name == "c"


def test_winner_reason_explains_ties():
    # تعادل في Macro F1 -> المبرر بيذكر Accuracy
    accuracy_tie = [
        TrackResult("Track A", "a", accuracy=0.9, macro_f1=0.8, inference_ms_per_sample=5.0),
        TrackResult("Track B", "b", accuracy=0.8, macro_f1=0.8, inference_ms_per_sample=1.0),
    ]
    winner = select_winner(accuracy_tie)
    assert winner is not None and winner.name == "a"
    assert "Accuracy" in winner_reason(winner, accuracy_tie)

    # تعادل في الاتنين -> المبرر بيذكر زمن الاستدلال
    full_tie = [
        TrackResult("Track A", "a", accuracy=0.8, macro_f1=0.8, inference_ms_per_sample=5.0),
        TrackResult("Track B", "b", accuracy=0.8, macro_f1=0.8, inference_ms_per_sample=1.0),
    ]
    winner = select_winner(full_tie)
    assert winner is not None and winner.name == "b"
    assert "زمن استدلال" in winner_reason(winner, full_tie)


def test_select_winner_ignores_failed_and_handles_empty():
    failed_only = [TrackResult("Track A", "a", status="failed", error="boom")]
    assert select_winner(failed_only) is None

    mixed = [
        TrackResult("Track A", "a", status="failed", error="boom"),
        TrackResult("Track B", "b", accuracy=0.5, macro_f1=0.4, inference_ms_per_sample=1.0),
    ]
    winner = select_winner(mixed)
    assert winner is not None and winner.name == "b"
    # مسار واحد ناجح بس -> المبرر بيقول كده صريح
    assert "الوحيد" in winner_reason(winner, mixed)

    # لما يبقى فيه أكتر من مسار ناجح، المبرر بيذكر المقارنة بالمقياس الأساسي
    with_rival = mixed + [
        TrackResult("Track C", "c", accuracy=0.4, macro_f1=0.3, inference_ms_per_sample=1.0),
    ]
    assert "أعلى Macro F1" in winner_reason(winner, with_rival)


# =====================================
# Synthetic Data
# =====================================

def test_make_synthetic_dataset_shapes():
    X, y, subjects = make_synthetic_dataset(n_words=3, n_subjects=4, reps_per_subject=2, seed=0)

    assert X.shape == (3 * 4 * 2, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM)
    assert len(y) == len(subjects) == len(X)
    assert set(np.unique(y)) == {"word_1", "word_2", "word_3"}


def test_synthetic_split_is_subject_disjoint(synthetic_split):
    shared = set(synthetic_split.subjects_train) & set(synthetic_split.subjects_test)
    assert shared == set()
    assert len(synthetic_split.y_train) > 0 and len(synthetic_split.y_test) > 0


# =====================================
# Benchmark End-to-End
# =====================================

def test_run_benchmark_quick_covers_all_tracks(synthetic_split):
    results = run_benchmark(synthetic_split, random_state=42, quick=True, verbose=False)

    tracks = {result.track for result in results}
    assert tracks == {"Track A"}
    assert all(result.status == "ok" for result in results), [r.error for r in results]
    # Track A: XGBoost + RandomForest / Track B: MiniROCKET / Track C: k=1 في الوضع السريع
    assert len(results) == len(build_track_a_models(quick=True))


def test_reports_written_with_winner(synthetic_split, tmp_path):
    results = run_benchmark(synthetic_split, random_state=42, quick=True, verbose=False)
    config = {
        "processed_root": "data/words/processed",
        "data_source": "synthetic",
        "test_size": 0.25,
        "random_state": 42,
        "quick": True,
        "versions": {"python": "test"},
    }

    report = build_report(results, synthetic_split, config)
    json_path, markdown_path = write_reports(report, output_dir=tmp_path, timestamp="test_run")

    assert json_path.exists() and markdown_path.exists()

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["winner"] is not None
    assert saved["winner"]["name"] in {row["name"] for row in saved["results"]}
    assert saved["split"]["train_samples"] == len(synthetic_split.y_train)
    assert saved["selection_rule"]

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Words Benchmark" in markdown
    assert saved["winner"]["name"] in markdown


def test_report_marks_failed_tracks():
    split, _ = load_benchmark_split(synthetic=True, test_size=0.25, random_state=42)
    results = [
        TrackResult("Track A", "ok model", accuracy=0.5, macro_f1=0.45, inference_ms_per_sample=1.0),
        TrackResult("Track B", "broken model", status="failed", error="ValueError: bad"),
    ]

    report = build_report(results, split, {"data_source": "synthetic"})
    assert report["failures"] == [
        {"track": "Track B", "name": "broken model", "error": "ValueError: bad"}
    ]
    assert "مسارات فشلت" in render_markdown(report)


def test_cli_returns_error_code_without_data(tmp_path):
    code = benchmark_main([
        "--processed-root", str(tmp_path / "missing"),
        "--output-dir", str(tmp_path / "reports"),
        "--quick",
    ])
    assert code == 2


