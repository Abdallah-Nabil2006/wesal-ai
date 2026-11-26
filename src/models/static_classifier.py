import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _normalize_hand_landmarks(pts: np.ndarray) -> np.ndarray:
    """
    تطبيع 21 نقطة 3D بنفس معادلة HandExtractor:
    توسيط الكف حول الرسغ (النقطة 0) والقسمة على أكبر مسافة إقليدية 3D مع منع NaN/Inf.
    """
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    wrist = pts[:, 0:1, :]
    centered = pts - wrist
    dists = np.linalg.norm(centered, axis=2)
    max_dists = np.max(dists, axis=1, keepdims=True)[:, :, np.newaxis]
    max_dists = np.where(max_dists < 1e-8, 1.0, max_dists)
    normalized = centered / max_dists
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)


def augment_landmarks(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    توليد نسخ متنوعة هندسياً (دوران 3D، تغيير نسب الكف، وتشويش مفاصل)
    مع إعادة التطبيع الهندسي الآمن لمنع NaN أو تشويه الإشارة.
    """
    if copies <= 0 or len(X) == 0:
        return X.copy(), y.copy()

    rng = np.random.default_rng(random_state)
    X_base = _normalize_hand_landmarks(X.reshape(-1, 21, 3)).reshape(-1, 63)
    X_aug, y_aug = [X_base], [y]

    for _ in range(copies):
        pts = X_base.reshape(-1, 21, 3).copy()
        n = len(pts)

        # 1. دوران 3D آمن حول X و Y و Z (راديان)
        ax = rng.uniform(-0.18, 0.18, size=(n, 1))
        ay = rng.uniform(-0.22, 0.22, size=(n, 1))
        az = rng.uniform(-0.22, 0.22, size=(n, 1))

        # دوران Z
        x1 = pts[:, :, 0] * np.cos(az) - pts[:, :, 1] * np.sin(az)
        y1 = pts[:, :, 0] * np.sin(az) + pts[:, :, 1] * np.cos(az)
        pts[:, :, 0], pts[:, :, 1] = x1, y1

        # دوران Y
        x2 = pts[:, :, 0] * np.cos(ay) + pts[:, :, 2] * np.sin(ay)
        z2 = -pts[:, :, 0] * np.sin(ay) + pts[:, :, 2] * np.cos(ay)
        pts[:, :, 0], pts[:, :, 2] = x2, z2

        # دوران X
        y3 = pts[:, :, 1] * np.cos(ax) - pts[:, :, 2] * np.sin(ax)
        z3 = pts[:, :, 1] * np.sin(ax) + pts[:, :, 2] * np.cos(ax)
        pts[:, :, 1], pts[:, :, 2] = y3, z3

        # 2. تغيير نسب الكف والصوابع ضمن حدود واقعية (Scaling)
        scale_xy = rng.uniform(0.92, 1.08, size=(n, 1, 2))
        pts[:, :, :2] *= scale_xy

        # 3. تشويش دقيق للمفاصل + إزاحة عمق Z
        pts[:, :, :2] += rng.normal(0, 0.010, size=(n, 21, 2))
        pts[:, :, 2] += rng.normal(0, 0.015, size=(n, 21))

        # 4. إعادة التطبيع الهندسي (توسيط الرسغ + القسمة على أكبر مسافة إقليدية)
        pts = _normalize_hand_landmarks(pts)

        X_aug.append(pts.reshape(-1, 63))
        y_aug.append(y)

    return np.vstack(X_aug), np.concatenate(y_aug)


class StaticSignClassifier:
    def __init__(self, model_type: str = "svm", random_state: int = 42):
        self.model_type = model_type.lower()
        self.random_state = random_state

        if self.model_type == "svm":
            base_svc = SVC(
                kernel="rbf",
                C=1.5,
                gamma="scale",
                class_weight="balanced",
                cache_size=1000,
                random_state=self.random_state,
            )
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", CalibratedClassifierCV(base_svc, cv=2)),
            ])
        elif self.model_type == "rf":
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", RandomForestClassifier(
                    n_estimators=200,
                    max_depth=16,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=-1,
                )),
            ])
        else:
            raise ValueError("Unsupported model_type. Choose 'svm' or 'rf'.")

    def train(self, X_train: np.ndarray, y_train: np.ndarray, copies: int = 1):
        X_train_aug, y_train_aug = augment_landmarks(
            X_train, y_train, copies=copies, random_state=self.random_state
        )
        if self.model_type == "svm" and len(X_train_aug) > 25000:
            X_train_aug, _, y_train_aug, _ = train_test_split(
                X_train_aug,
                y_train_aug,
                train_size=25000,
                random_state=self.random_state,
                stratify=y_train_aug,
            )
        self.model.fit(X_train_aug, y_train_aug)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> float:
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        self.last_report = classification_report(y_test, preds, zero_division=0)
        self.last_report_dict = classification_report(
            y_test, preds, output_dict=True, zero_division=0
        )
        print(f"\n--- تقرير أداء الموديل ({self.model_type.upper()}) ---")
        print(f"الدقة (Accuracy): {acc * 100:.2f}%")
        print(self.last_report)
        return acc

    def evaluate_detailed(
        self, X_test: np.ndarray, y_test: np.ndarray, rare_threshold: int = 50
    ) -> dict:
        """حساب الدقة وتقارير Precision / Recall / F1 لكل حرف ورصد الفئات النادرة."""
        acc = float(self.evaluate(X_test, y_test))
        report_dict = getattr(self, "last_report_dict", {})

        per_class = {}
        rare_classes = []
        for cls_label in self.model.classes_:
            cls_str = str(cls_label)
            metrics = report_dict.get(cls_str, {})
            support = int(metrics.get("support", 0))
            per_class[cls_str] = {
                "precision": round(float(metrics.get("precision", 0.0)), 4),
                "recall": round(float(metrics.get("recall", 0.0)), 4),
                "f1_score": round(float(metrics.get("f1-score", 0.0)), 4),
                "support": support,
            }
            if support < rare_threshold:
                rare_classes.append(cls_str)

        if rare_classes:
            print(
                f"[WARNING] ({self.model_type.upper()}) فئات نادرة (<{rare_threshold} عينة): {rare_classes}"
            )

        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(float(report_dict.get("macro avg", {}).get("f1-score", 0.0)), 4),
            "weighted_f1": round(float(report_dict.get("weighted avg", {}).get("f1-score", 0.0)), 4),
            "rare_classes": rare_classes,
            "per_class_metrics": per_class,
        }

    @staticmethod
    def compare_models(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_types: tuple[str, ...] = ("rf", "svm"),
        copies: int = 1,
        random_state: int = 42,
    ) -> tuple["StaticSignClassifier", dict]:
        """تدريب ومقارنة الموديلات على نفس تقسيمة البيانات الخالية من التسريب."""
        best_model = None
        best_acc = -1.0
        best_name = ""
        comparison = {}

        for m_type in model_types:
            clf = StaticSignClassifier(model_type=m_type, random_state=random_state)
            clf.train(X_train, y_train, copies=copies)
            eval_summary = clf.evaluate_detailed(X_test, y_test)
            comparison[m_type] = eval_summary
            if eval_summary["accuracy"] > best_acc:
                best_acc = eval_summary["accuracy"]
                best_model = clf
                best_name = m_type

        return best_model, {
            "best_model": best_name.upper(),
            "best_accuracy": round(best_acc, 4),
            "models": comparison,
        }

    def predict_with_confidence(self, features: np.ndarray) -> tuple[str, float]:
        probs = self.model.predict_proba([features])[0]
        best_idx = int(np.argmax(probs))
        return str(self.model.classes_[best_idx]), float(probs[best_idx])

    def save(self, filepath: str):
        joblib.dump(self.model, filepath)

    @staticmethod
    def load(filepath: str):
        return joblib.load(filepath)