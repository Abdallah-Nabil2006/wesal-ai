"""
src/models/words/base.py
========================
الواجهة المشتركة لتقييم مسارات موديلات الكلمات في مشروع Wesal AI - Step 4.

كل مسار (Track A / B / C) بيرجّع موديل متوافق مع scikit-learn (fit / predict)،
والملف ده مسؤول عن الحاجات المشتركة بين المسارات:

- تحويل التسميات النصية لأرقام قبل التدريب (XGBoost بيحتاج تسميات رقمية).
- قياس Accuracy و Macro F1-score على مجموعة الاختبار.
- قياس زمن الاستدلال لكل عينة على عينات الاختبار **بس**، من غير خلط زمن التدريب.
- تحويل فشل أي مسار لنتيجة ``failed`` واضحة بدل ما يوقّع الـ benchmark كله.
- اختيار الموديل الفائز بقاعدة معلنة وقابلة للتكرار.

المدخلات في كل المسارات بشكل ``(n_samples, sequence_length, feature_dim)``،
وده نفس الشكل اللي بيرجّعه ``src.data.word_dataset.load_word_dataset``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder


# =====================================
# Configuration
# =====================================

#: المقياس الأساسي لاختيار الفائز: أعلى Macro F1 على Test.
PRIMARY_METRIC = "macro_f1"

#: عند التعادل في المقياس الأساسي: أعلى Accuracy، وبعدها أقل زمن استدلال.
TIE_BREAKERS = ("accuracy", "inference_ms_per_sample")


# =====================================
# 1. Data Structures
# =====================================

@dataclass
class TrackResult:
    """
    نتيجة مسار واحد (موديل واحد) داخل الـ benchmark.

    ``status`` بتكون ``ok`` لو المسار اشتغل، أو ``failed`` لو حصل خطأ أثناء
    التدريب أو التوقع - وفي الحالة دي بنحتفظ بنص الخطأ في ``error`` بدل ما
    نخفيه أو نحوّل النتيجة لأرقام وهمية.
    """

    track: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    accuracy: float | None = None
    macro_f1: float | None = None
    inference_ms_per_sample: float | None = None
    train_time_s: float | None = None
    error: str | None = None
    #: تنبؤات الموديل على Test (مش بتتحفظ في التقارير، للفحص بس).
    predictions: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """نسخة قابلة للتحويل لـ JSON (من غير مصفوفة التنبؤات)."""
        return {
            "track": self.track,
            "name": self.name,
            "params": dict(self.params),
            "status": self.status,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "inference_ms_per_sample": self.inference_ms_per_sample,
            "train_time_s": self.train_time_s,
            "error": self.error,
        }


# =====================================
# 2. Shared Transformers
# =====================================

class AeonCollectionTransformer(BaseEstimator, TransformerMixin):
    """
    يحوّل المدخلات من شكلنا ``(n_samples, length, features)`` لشكل aeon
    ``(n_samples, channels, length)``.

    aeon بيتعامل مع السلسلة كـ ``channels`` (الميزات) × ``timepoints`` (الفريمات)،
    فعكس المحورين ضروري قبل MiniROCKET أو DTW.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 3:
            raise ValueError(
                "Expected a 3D array (samples, length, features), "
                f"got {X_arr.ndim}D."
            )
        return np.transpose(X_arr, (0, 2, 1))


# =====================================
# 3. Evaluation
# =====================================

def evaluate_model(
    track: str,
    name: str,
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: dict[str, Any] | None = None,
    warm_up: bool = True,
) -> TrackResult:
    """
    يدرّب موديل ويقيس Accuracy و Macro F1 وزمن الاستدلال لكل عينة.

    - التسميات بتتحوّل لأرقام بـ ``LabelEncoder`` وبعدها بترجع لنص عشان
      المقاييس تتحسب على التسميات الأصلية (XGBoost بيرفض التسميات النصية).
    - زمن الاستدلال بيتقاس على عينات الاختبار بس، بعد تدريب منفصل، فمفيش
      زمن تدريب داخل الرقم.
    - ``warm_up=True`` بيعمل توقع واحد على عينة واحدة قبل القياس عشان تكلفة
      أول نداء (JIT / تحميل مكتبات) متتحسبش كأنها زمن الموديل.
    - أي استثناء بيترجع كـ ``TrackResult(status="failed")`` ومش بيوقف باقي المسارات.
    """
    params = dict(params or {})
    result = TrackResult(track=track, name=name, params=params)

    try:
        encoder = LabelEncoder()
        y_train_enc = encoder.fit_transform(np.asarray(y_train))

        t0 = time.perf_counter()
        model.fit(X_train, y_train_enc)
        result.train_time_s = round(time.perf_counter() - t0, 6)

        if warm_up and len(X_test) > 0:
            model.predict(X_test[:1])

        t1 = time.perf_counter()
        predictions_enc = model.predict(X_test)
        elapsed = time.perf_counter() - t1
        result.inference_ms_per_sample = round(elapsed / max(len(X_test), 1) * 1000.0, 6)

        predictions = encoder.inverse_transform(np.asarray(predictions_enc))
        result.predictions = predictions
        result.accuracy = float(accuracy_score(y_test, predictions))
        result.macro_f1 = float(f1_score(y_test, predictions, average="macro", zero_division=0))
    except Exception as err:  # noqa: BLE001 - فشل مسار واحد مايوقفش الـ benchmark
        result.status = "failed"
        result.error = f"{type(err).__name__}: {err}"

    return result


# =====================================
# 4. Winner Selection
# =====================================

def _sort_key(result: TrackResult) -> tuple[float, float, float]:
    """مفتاح الترتيب: Macro F1 تنازلي، ثم Accuracy تنازلي، ثم زمن الاستدلال تصاعدي."""
    return (
        -(result.macro_f1 if result.macro_f1 is not None else float("-inf")),
        -(result.accuracy if result.accuracy is not None else float("-inf")),
        result.inference_ms_per_sample
        if result.inference_ms_per_sample is not None
        else float("inf"),
    )


def select_winner(results: Sequence[TrackResult]) -> TrackResult | None:
    """
    يختار موديل واحد فائز من نتائج المسارات الناجحة بس.

    القاعدة المعلنة: أعلى Macro F1 على Test، وعند التعادل أعلى Accuracy،
    وبعدها أقل زمن استدلال لكل عينة. المسارات اللي حالتها ``failed`` مستبعدة
    تماماً (مش بنعامله كأن نتيجته صفر).
    """
    successful = [r for r in results if r.status == "ok" and r.macro_f1 is not None]
    if not successful:
        return None
    return sorted(successful, key=_sort_key)[0]


def winner_reason(winner: TrackResult, results: Iterable[TrackResult]) -> str:
    """جملة تشرح على أي أساس الفائز كسب (للتقرير)، بما فيها حالة التعادل."""
    others = [r for r in results if r is not winner and r.status == "ok" and r.macro_f1 is not None]
    if not others:
        return "المسار الوحيد اللي اشتغل بنجاح، فاتختار تلقائياً."

    runner_up = sorted(others, key=_sort_key)[0]

    if runner_up.macro_f1 < winner.macro_f1:
        return (
            f"أعلى Macro F1 على Test ({winner.macro_f1:.4f}) مقابل أقرب منافس "
            f"{runner_up.name} ({runner_up.macro_f1:.4f})."
        )

    if runner_up.accuracy < winner.accuracy:
        return (
            f"تعادل في Macro F1 ({winner.macro_f1:.4f}) مع {runner_up.name}، "
            f"وفاز بأعلى Accuracy ({winner.accuracy:.4f} مقابل {runner_up.accuracy:.4f})."
        )

    return (
        f"تعادل في Macro F1 ({winner.macro_f1:.4f}) و Accuracy ({winner.accuracy:.4f}) "
        f"مع {runner_up.name}، وفاز بأقل زمن استدلال "
        f"({winner.inference_ms_per_sample:.4f} مقابل {runner_up.inference_ms_per_sample:.4f} ms/sample)."
    )
