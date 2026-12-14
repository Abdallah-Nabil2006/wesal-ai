from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.models.words.temporal_xgb import RANDOM_STATE, TemporalWindowFeatures

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment]
    _XGB_AVAILABLE = False


class WordSignClassifier:
    """Word-level dynamic sign classifier using temporal window features."""

    def __init__(
        self,
        model_type: str = "extratrees",
        n_windows: int = 3,
        random_state: int = RANDOM_STATE,
        n_jobs: int = -1,
    ):
        self.model_type = model_type.lower()
        self.n_windows = n_windows
        self.random_state = random_state
        self.n_jobs = n_jobs

        if self.model_type in ("extratrees", "et"):
            clf = ExtraTreesClassifier(
                n_estimators=400,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        elif self.model_type in ("randomforest", "rf"):
            clf = RandomForestClassifier(
                n_estimators=250,
                max_depth=20,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        elif self.model_type == "xgb":
            if not _XGB_AVAILABLE:
                raise ImportError("xgboost is not installed.")
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        else:
            raise ValueError(
                "Unsupported model_type. Choose 'extratrees', 'rf', or 'xgb'."
            )

        self.model = Pipeline([
            ("features", TemporalWindowFeatures(n_windows=self.n_windows)),
            ("clf", clf),
        ])

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "WordSignClassifier":
        self.model.fit(X_train, y_train)
        return self

    def evaluate_detailed(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        preds = self.model.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        report_str = classification_report(y_test, preds, zero_division=0)
        report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)

        print(f"\n--- Word Model Evaluation ({self.model_type.upper()}) ---")
        print(f"Accuracy : {acc * 100:.2f}%")
        print(f"Macro F1 : {macro_f1:.4f}")
        print(report_str)

        per_class = {}
        for cls_label in self.model.classes_:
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

    @staticmethod
    def compare_models(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_types: tuple[str, ...] = ("extratrees", "rf", "xgb"),
        n_windows: int = 3,
        random_state: int = RANDOM_STATE,
    ) -> tuple["WordSignClassifier", dict]:
        best_model: WordSignClassifier | None = None
        best_score = (-1.0, -1.0)
        best_name = ""
        comparison: dict[str, dict] = {}

        for m_type in model_types:
            if m_type.lower() == "xgb" and not _XGB_AVAILABLE:
                print("[INFO] Skipping XGBoost (not installed in current environment).")
                continue

            clf = WordSignClassifier(
                model_type=m_type,
                n_windows=n_windows,
                random_state=random_state,
            )
            clf.train(X_train, y_train)
            summary = clf.evaluate_detailed(X_test, y_test)
            comparison[m_type] = summary

            score = (summary["macro_f1"], summary["accuracy"])
            if score > best_score:
                best_score = score
                best_model = clf
                best_name = m_type

        if best_model is None:
            raise RuntimeError("No word model was trained successfully.")

        return best_model, {
            "best_model": best_name.upper(),
            "best_macro_f1": round(best_score[0], 4),
            "best_accuracy": round(best_score[1], 4),
            "models": comparison,
        }

    def predict_with_confidence(self, sequence: np.ndarray) -> tuple[str, float]:
        seq_arr = np.asarray(sequence, dtype=np.float32)
        if seq_arr.ndim == 2:
            seq_arr = seq_arr[None, :, :]
        probs = self.model.predict_proba(seq_arr)[0]
        best_idx = int(np.argmax(probs))
        return str(self.model.classes_[best_idx]), float(probs[best_idx])

    def save(self, filepath: str) -> None:
        joblib.dump(self.model, filepath)

    @staticmethod
    def load(filepath: str):
        return joblib.load(filepath)
