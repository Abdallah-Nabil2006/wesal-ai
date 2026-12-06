"""
src/models/words/minirocket.py
=============================
Track B - MiniROCKET: تحويل تسلسلي من aeon ثم ``RidgeClassifierCV``.

MiniROCKET بيولّد آلاف النواة (kernels) العشوائية الثابتة ويحوّل كل تسلسل
لمتجه خصائص كبير، وبعدها RidgeClassifierCV بيعمل تصنيف خطي سريع فوق المتجه ده.
المسار ده مش محتاج ضبط هايبربارامترز كتير، وده اللي بيخليه مرشح قوي للمقارنة.
"""

from __future__ import annotations

import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import Pipeline

from src.models.words.base import AeonCollectionTransformer

#: بذرة ثابتة لضمان تكرار نفس النواة العشوائية.
RANDOM_STATE = 42

#: نفس شبكة alpha اللي بيستخدمها aeon في MiniRocketClassifier افتراضياً.
RIDGE_ALPHAS = np.logspace(-3, 3, 10)


def build_track_b_models(
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    quick: bool = False,
) -> list[tuple[str, str, object, dict]]:
    """
    يبني موديل Track B: ``AeonCollectionTransformer → MiniRocket → RidgeClassifierCV``.

    ``quick=True`` بيقلّل عدد النواة (للتجارب السريعة والاختبارات) بدل الانتظار
    الكامل؛ الافتراضي 10,000 نواة زي إعداد aeon القياسي.
    """
    n_kernels = 200 if quick else 10000

    model = Pipeline(
        [
            ("aeon_format", AeonCollectionTransformer()),
            ("minirocket", MiniRocket(n_kernels=n_kernels, random_state=random_state, n_jobs=n_jobs)),
            ("ridge", RidgeClassifierCV(alphas=RIDGE_ALPHAS)),
        ]
    )

    return [
        (
            "Track B",
            "MiniROCKET + RidgeClassifierCV",
            model,
            {"transform": "MiniRocket", "n_kernels": n_kernels,
             "classifier": "RidgeClassifierCV", "alphas": "logspace(-3, 3, 10)"},
        )
    ]
