"""
src/models/words
================
موديلات الكلمات (Words) لمشروع Wesal AI.
"""

from src.models.words.base import (
    PRIMARY_METRIC,
    AeonCollectionTransformer,
    TrackResult,
    evaluate_model,
    select_winner,
    winner_reason,
)
from src.models.words.temporal_xgb import (
    RANDOM_STATE,
    TemporalWindowFeatures,
    build_track_a_models,
    expected_feature_count,
)

__all__ = [
    "PRIMARY_METRIC",
    "RANDOM_STATE",
    "AeonCollectionTransformer",
    "TemporalWindowFeatures",
    "TrackResult",
    "build_track_a_models",
    "evaluate_model",
    "expected_feature_count",
    "select_winner",
    "winner_reason",
]
