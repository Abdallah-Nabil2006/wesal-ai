"""
src/models/words
================
مسارات موديلات الكلمات (Words) لمشروع Wesal AI - Step 4.

- ``base``: تقييم المسارات واختيار الفائز.
- ``temporal_xgb``: Track A - Temporal Windows + ExtraTrees / RandomForest / XGBoost.
- ``minirocket``: Track B - MiniROCKET + RidgeClassifierCV (يتطلب aeon).
- ``dtw_knn``: Track C - DTW + k-NN (يتطلب aeon).
"""

from src.models.words.base import (
    PRIMARY_METRIC,
    AeonCollectionTransformer,
    TrackResult,
    evaluate_model,
    select_winner,
    winner_reason,
)
from src.models.words.temporal_xgb import build_track_a_models

try:
    from src.models.words.minirocket import build_track_b_models
except ImportError:
    def build_track_b_models(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("مكتبة aeon غير مثبتة (مطلوبة لـ Track B).")

try:
    from src.models.words.dtw_knn import build_track_c_models
except ImportError:
    def build_track_c_models(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("مكتبة aeon غير مثبتة (مطلوبة لـ Track C).")

__all__ = [
    "PRIMARY_METRIC",
    "AeonCollectionTransformer",
    "TrackResult",
    "evaluate_model",
    "select_winner",
    "winner_reason",
    "build_track_a_models",
    "build_track_b_models",
    "build_track_c_models",
]
