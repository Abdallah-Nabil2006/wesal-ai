"""
src/models/words/temporal_xgb.py
================================
Track A - Temporal Windows: خصائص البداية/الوسط/النهاية + إحصائيات زمنية +
خصائص السرعة والإزاحة، ثم مقارنة ExtraTrees و RandomForest و XGBoost.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment]
    _XGB_AVAILABLE = False

RANDOM_STATE = 42


class TemporalWindowFeatures(BaseEstimator, TransformerMixin):
    """يحوّل (n, length, features) لمتجه خصائص ثابت الطول."""

    def __init__(self, n_windows: int = 3):
        self.n_windows = n_windows

    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        if X_arr.ndim != 3:
            raise ValueError(
                "Expected a 3D array (samples, length, features), "
                f"got {X_arr.ndim}D."
            )
        if self.n_windows < 1:
            raise ValueError(f"n_windows must be >= 1, got {self.n_windows!r}.")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 3:
            raise ValueError(
                "Expected a 3D array (samples, length, features), "
                f"got {X_arr.ndim}D."
            )
        if X_arr.shape[1] < self.n_windows:
            raise ValueError(
                f"Sequence length {X_arr.shape[1]} is shorter than n_windows "
                f"{self.n_windows}."
            )

        blocks: list[np.ndarray] = []

        # 1) نوافذ البداية / الوسط / النهاية
        for window in np.array_split(X_arr, self.n_windows, axis=1):
            blocks.append(window.mean(axis=1))
            blocks.append(window.std(axis=1))

        # 2) إحصائيات زمنية على التسلسل كله
        blocks.append(X_arr.mean(axis=1))
        blocks.append(X_arr.std(axis=1))
        blocks.append(X_arr.min(axis=1))
        blocks.append(X_arr.max(axis=1))

        # 3) السرعة: مقدار التغيّر بين الفريمات
        velocity = np.abs(np.diff(X_arr, axis=1))
        if velocity.shape[1] == 0:
            velocity = np.zeros_like(X_arr)
        blocks.append(velocity.mean(axis=1))
        blocks.append(velocity.std(axis=1))

        # 4) الإزاحة: من أول فريم لآخر فريم
        blocks.append(X_arr[:, -1, :] - X_arr[:, 0, :])

        return np.hstack(blocks).astype(np.float32)


def expected_feature_count(feature_dim: int, n_windows: int = 3) -> int:
    """عدد الخصائص الناتج، مفيد للاختبارات وللتوثيق."""
    return feature_dim * (2 * n_windows + 4 + 2 + 1)


def build_track_a_models(
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    quick: bool = False,
) -> list[tuple[str, str, object, dict]]:
    """يبني موديلات Track A: ExtraTrees و RandomForest (و XGBoost إذا كانت مثبتة)."""
    n_estimators_et = 100 if quick else 400
    n_estimators_rf = 50 if quick else 250
    n_estimators_xgb = 50 if quick else 300

    extra_trees = ExtraTreesClassifier(
        n_estimators=n_estimators_et,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=n_jobs,
    )

    random_forest = RandomForestClassifier(
        n_estimators=n_estimators_rf,
        max_depth=20,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=n_jobs,
    )

    models: list[tuple[str, str, object, dict]] = [
        (
            "Track A",
            "Temporal Windows + ExtraTrees",
            Pipeline([("features", TemporalWindowFeatures(n_windows=3)), ("clf", extra_trees)]),
            {"model": "ExtraTrees", "n_estimators": n_estimators_et,
             "class_weight": "balanced", "n_windows": 3},
        ),
        (
            "Track A",
            "Temporal Windows + RandomForest",
            Pipeline([("features", TemporalWindowFeatures(n_windows=3)), ("clf", random_forest)]),
            {"model": "RandomForest", "n_estimators": n_estimators_rf, "max_depth": 20,
             "class_weight": "balanced", "n_windows": 3},
        ),
    ]

    if _XGB_AVAILABLE:
        xgboost = XGBClassifier(
            n_estimators=n_estimators_xgb,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=random_state,
            n_jobs=n_jobs,
        )
        models.append(
            (
                "Track A",
                "Temporal Windows + XGBoost",
                Pipeline([("features", TemporalWindowFeatures(n_windows=3)), ("clf", xgboost)]),
                {"model": "XGBoost", "n_estimators": n_estimators_xgb, "max_depth": 6,
                 "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8,
                 "n_windows": 3},
            )
        )

    return models
