from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.models.words.temporal_xgb import RANDOM_STATE, TemporalWindowFeatures


class WordSignClassifier:
    """Word-level dynamic sign classifier using TemporalWindowFeatures + ExtraTrees."""

    def __init__(
        self,
        n_windows: int = 3,
        n_estimators: int = 400,
        class_weight: str | dict | None = "balanced",
        random_state: int = RANDOM_STATE,
        n_jobs: int = -1,
    ):
        self.n_windows = n_windows
        self.n_estimators = n_estimators
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

        clf = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model = Pipeline([
            ("features", TemporalWindowFeatures(n_windows=self.n_windows)),
            ("clf", clf),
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

        print("\n--- Word Model Evaluation (EXTRATREES) ---")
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
            )
            wrapper.model = loaded["model"]
            return wrapper
        wrapper = cls()
        wrapper.model = loaded
        return wrapper
