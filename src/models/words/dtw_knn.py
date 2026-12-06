"""
src/models/words/dtw_knn.py
==========================
Track C - DTW + k-NN: مقارنة k = 1, 3, 5 باستخدام Dynamic Time Warping مع
نافذة Sakoe-Chiba.

DTW بيقارن تسلسلين مع السماح بإزاحة زمنية بسيطة (اليد مش بتتحرك بنفس السرعة
عند كل شخص)، ونافذة Sakoe-Chiba بتحدد أقصى إزاحة مسموحة عشان التكلفة تفضل
معقولة والمقارنة تفضل ذات معنى.
"""

from __future__ import annotations

from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from sklearn.pipeline import Pipeline

from src.models.words.base import AeonCollectionTransformer

#: نسبة نافذة Sakoe-Chiba من طول التسلسل (0.2 = 20% من الفريمات).
SAKOE_CHIBA_WINDOW = 0.2

#: قيم k المطلوب مقارنتها في الـ Issue.
K_VALUES = (1, 3, 5)


def build_track_c_models(
    k_values: tuple[int, ...] = K_VALUES,
    window: float = SAKOE_CHIBA_WINDOW,
    n_jobs: int = -1,
    quick: bool = False,
) -> list[tuple[str, str, object, dict]]:
    """
    يبني موديلات Track C: k-NN بـ DTW لكل قيمة k.

    ``quick=True`` بيجرّب ``k=1`` بس، عشان الاختبارات والتشغيل السريع مايستنوش
    حساب مسافات DTW لكل قيم k.
    """
    if not 0.0 < window <= 1.0:
        raise ValueError(f"window must be in (0, 1], got {window!r}.")

    values = (k_values[0],) if quick else tuple(k_values)

    models: list[tuple[str, str, object, dict]] = []
    for k in values:
        if k < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {k!r}.")

        classifier = KNeighborsTimeSeriesClassifier(
            n_neighbors=k,
            distance="dtw",
            distance_params={"window": window},
            weights="uniform",
            n_jobs=n_jobs,
        )

        models.append(
            (
                "Track C",
                f"DTW k-NN (k={k})",
                Pipeline([("aeon_format", AeonCollectionTransformer()), ("knn", classifier)]),
                {"classifier": "KNeighborsTimeSeriesClassifier", "distance": "dtw",
                 "sakoe_chiba_window": window, "n_neighbors": k, "weights": "uniform"},
            )
        )

    return models
