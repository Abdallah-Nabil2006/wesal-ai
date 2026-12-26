from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import WORD_SEQ_LEN
from src.models.words.temporal_xgb import RANDOM_STATE, TemporalWindowFeatures

# المسارات المتاحة للمقارنة عبر experiments/eval_realtime_stream.py
WORD_VARIANTS = ("extratrees", "calibrated", "soft_voting")


def augment_word_sequence(
    sequence: np.ndarray,
    *,
    target_length: int = WORD_SEQ_LEN,
    max_trim: int = 2,
    jitter_std: float = 0.01,
    warp_strength: float = 0.12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """نسخة تدريب صناعية من مقطع كلمة واحد: قص، تمدد زمني خفيف، وضوضاء.

    المدخل والمخرج بنفس الشكل ``(target_length, features)``، والناتج دايمًا
    أرقام منتهية (من غير NaN أو Inf).
    """
    rng = np.random.default_rng() if rng is None else rng
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 4:
        raise ValueError(
            "augment_word_sequence expects a (frames, features) array with >= 4 frames"
        )

    # 1) قص 0..max_trim إطار من الطرفين (بداية ونهاية الحركة)
    trim = int(rng.integers(0, max_trim + 1))
    if len(arr) - 2 * trim < 4:
        trim = 0
    if trim:
        arr = arr[trim:-trim]

    # 2) تمدد زمني خفيف: نزحزح مواضع العينات شوية وبعدين نعيد التوزيع
    frames = len(arr)
    positions = np.linspace(0.0, frames - 1.0, target_length)
    factor = 1.0 + float(rng.uniform(-warp_strength, warp_strength))
    positions = np.clip(positions * factor, 0.0, frames - 1.0)
    source = np.arange(frames, dtype=np.float32)
    warped = np.stack(
        [np.interp(positions, source, arr[:, i]) for i in range(arr.shape[1])], axis=1
    )

    # 3) ضوضاء جاوس خفيفة، وإحداثيات الرسغ تفضل جوه الإطار
    warped = warped + rng.normal(0.0, jitter_std, size=warped.shape)
    warped[:, -2:] = np.clip(warped[:, -2:], 0.0, 1.0)
    return np.nan_to_num(warped, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def augment_word_dataset(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 1,
    random_state: int | None = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """يرجّع المقاطع الأصلية ومعاها ``copies`` نسخة صناعية لكل مقطع."""
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y)
    if copies <= 0 or X_arr.size == 0:
        return X_arr, y_arr

    rng = np.random.default_rng(random_state)
    augmented = [augment_word_sequence(seq, rng=rng) for _ in range(copies) for seq in X_arr]
    y_aug = np.tile(y_arr, copies)
    return np.concatenate([X_arr, np.stack(augmented, axis=0)]), np.concatenate([y_arr, y_aug])


def _build_estimator(
    variant: str,
    n_estimators: int,
    class_weight: str | dict | None,
    random_state: int,
    n_jobs: int,
):
    """يبني المصنّف حسب المسار المطلوب فوق ExtraTrees."""
    forest = ExtraTreesClassifier(
        n_estimators=n_estimators,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if variant == "extratrees":
        return forest
    if variant == "calibrated":
        # احتمالات معايرة أفضل لنفس الغابة
        return CalibratedClassifierCV(forest, cv=3, method="sigmoid")
    if variant == "soft_voting":
        # تصويت ناعم: الغابة + انحدار لوجستي مطبّع
        return VotingClassifier(
            [
                ("extratrees", forest),
                (
                    "logreg",
                    make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=1000, class_weight=class_weight),
                    ),
                ),
            ],
            voting="soft",
        )
    raise ValueError(f"Unknown word model variant: {variant!r}. Choose one of {WORD_VARIANTS}.")


class WordSignClassifier:
    """Word-level dynamic sign classifier using TemporalWindowFeatures + ExtraTrees."""

    def __init__(
        self,
        n_windows: int = 3,
        n_estimators: int = 400,
        class_weight: str | dict | None = "balanced",
        random_state: int = RANDOM_STATE,
        n_jobs: int = -1,
        variant: str = "extratrees",
    ):
        self.n_windows = n_windows
        self.n_estimators = n_estimators
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.variant = variant

        self.model = Pipeline([
            ("features", TemporalWindowFeatures(n_windows=self.n_windows)),
            (
                "clf",
                _build_estimator(
                    variant=variant,
                    n_estimators=self.n_estimators,
                    class_weight=self.class_weight,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                ),
            ),
        ])

    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_

    @staticmethod
    def _ensure_3d(X: np.ndarray) -> tuple[np.ndarray, bool]:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 2:
            return X_arr[None, :, :], True
        if X_arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D sequence array, got {X_arr.ndim}D.")
        return X_arr, False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WordSignClassifier":
        X_arr, _ = self._ensure_3d(X)
        self.model.fit(X_arr, y)
        return self

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "WordSignClassifier":
        return self.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr, _ = self._ensure_3d(X)
        return self.model.predict(X_arr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr, _ = self._ensure_3d(X)
        return self.model.predict_proba(X_arr)

    def predict_with_confidence(
        self, X: np.ndarray
    ) -> tuple[str, float] | list[tuple[str, float]]:
        X_arr, is_single = self._ensure_3d(X)
        probs = self.model.predict_proba(X_arr)
        best_indices = np.argmax(probs, axis=1)
        results = [
            (str(self.classes_[int(idx)]), float(probs[row_i, int(idx)]))
            for row_i, idx in enumerate(best_indices)
        ]
        return results[0] if is_single else results

    def evaluate_detailed(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        preds = self.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        report_str = classification_report(y_test, preds, zero_division=0)
        report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)

        print(f"\n--- Word Model Evaluation ({self.variant.upper()}) ---")
        print(f"Accuracy : {acc * 100:.2f}%")
        print(f"Macro F1 : {macro_f1:.4f}")
        print(report_str)

        per_class = {}
        for cls_label in self.classes_:
            cls_str = str(cls_label)
            m = report_dict.get(cls_str, {})
            per_class[cls_str] = {
                "precision": round(float(m.get("precision", 0.0)), 4),
                "recall": round(float(m.get("recall", 0.0)), 4),
                "f1_score": round(float(m.get("f1-score", 0.0)), 4),
                "support": int(m.get("support", 0)),
            }

        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class_metrics": per_class,
        }

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "n_windows": self.n_windows,
            "n_estimators": self.n_estimators,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "variant": self.variant,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, filepath: str | Path) -> "WordSignClassifier":
        loaded = joblib.load(filepath)
        if isinstance(loaded, cls):
            return loaded
        if isinstance(loaded, dict) and "model" in loaded:
            wrapper = cls(
                n_windows=loaded.get("n_windows", 3),
                n_estimators=loaded.get("n_estimators", 400),
                class_weight=loaded.get("class_weight", "balanced"),
                random_state=loaded.get("random_state", RANDOM_STATE),
                n_jobs=loaded.get("n_jobs", -1),
                variant=loaded.get("variant", "extratrees"),
            )
            wrapper.model = loaded["model"]
            return wrapper
        wrapper = cls()
        wrapper.model = loaded
        return wrapper
