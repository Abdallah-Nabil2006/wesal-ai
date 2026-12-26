from itertools import combinations

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment]
    _XGB_AVAILABLE = False

MIN_AUG_SCALE_EPS = 1e-6

# ---------------------------------------------------------------------------
# ثوابت هندسة الخصائص (63 خام + 15 زاوية مفاصل + 15 مسافة = 93 ميزة)
# ---------------------------------------------------------------------------
JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),          # الإبهام
    (0, 5, 6), (5, 6, 7), (6, 7, 8),          # السبابة
    (0, 9, 10), (9, 10, 11), (10, 11, 12),    # الوسطى
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # البنصر
    (0, 17, 18), (17, 18, 19), (18, 19, 20),  # الخنصر
]

FINGERTIPS = [4, 8, 12, 16, 20]
TIP_PAIRS = list(combinations(FINGERTIPS, 2))  # 10 أزواج

# 93 ميزة هي الافتراضي المتوافق مع letters_model.pkl المحفوظ،
# و102 لو اتضافت اتجاهات الكف التسعة
BASE_FEATURE_DIM = 93
PALM_ORIENTATION_FEATURES = 9


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """تطبيع كل صف لمتجه وحدة (بدون قسمة على صفر)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    return vectors / norms


def _palm_orientation_features(pts: np.ndarray) -> np.ndarray:
    """9 ميزات لاتجاه الكف: على طول الأصابع، عرض الكف، وعمودي الكف."""
    u_long = _unit_rows(pts[:, 9, :] - pts[:, 0, :])   # الرسغ -> مفصل الوسطى
    u_lat = _unit_rows(pts[:, 5, :] - pts[:, 17, :])  # السبابة -> الخنصر
    u_palm = _unit_rows(np.cross(u_long, u_lat))
    return np.hstack([u_long, u_lat, u_palm])


class HandFeatureEngineer(BaseEstimator, TransformerMixin):
    """يحوّل 63 إحداثي مطبّع إلى 93 ميزة (خام + 15 زاوية مفاصل + 15 مسافة).

    مع ``include_palm_orientation=True`` بيضيف 9 ميزات لاتجاه الكف فتبقى 102.
    """

    # قيمة افتراضية على الكلاس عشان الموديلات المحفوظة قبل إضافة المعامل
    # تفضل تشتغل زي ما هي
    include_palm_orientation = False

    def __init__(self, include_palm_orientation: bool = False):
        self.include_palm_orientation = include_palm_orientation

    def fit(self, X, y=None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        pts = X_arr.reshape(-1, 21, 3)

        # 1) 15 زاوية مفاصل (Cosine Similarity في المدى [-1, 1])
        angles = []
        for a, b, c in JOINT_TRIPLETS:
            v1 = pts[:, a, :] - pts[:, b, :]
            v2 = pts[:, c, :] - pts[:, b, :]
            denom = (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)) + 1e-8
            cos_val = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
            angles.append(cos_val[:, None])

        # 2) 10 مسافات بين أطراف الأصابع
        tip_dists = [
            np.linalg.norm(pts[:, i, :] - pts[:, j, :], axis=1, keepdims=True)
            for i, j in TIP_PAIRS
        ]

        # 3) 5 مسافات من أطراف الأصابع إلى الرسغ (النقطة 0)
        wrist_dists = [
            np.linalg.norm(pts[:, tip, :] - pts[:, 0, :], axis=1, keepdims=True)
            for tip in FINGERTIPS
        ]

        features = [X_arr, *angles, *tip_dists, *wrist_dists]
        if getattr(self, "include_palm_orientation", False):
            features.append(_palm_orientation_features(pts))
        return np.hstack(features).astype(np.float32)


class _EncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    """غلاف متوافق مع Scikit-learn لـ XGBClassifier يتعامل مع التصنيفات النصية داخلياً."""

    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        tree_method: str = "hist",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.tree_method = tree_method
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        if not _XGB_AVAILABLE:
            raise ImportError("مكتبة xgboost غير مثبتة. ثبّتها عبر: pip install xgboost")

        self._encoder = LabelEncoder()
        y_enc = self._encoder.fit_transform(y)
        self.classes_ = self._encoder.classes_

        self._estimator = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            tree_method=self.tree_method,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self._estimator.fit(X, y_enc)
        return self

    def predict(self, X):
        preds_enc = self._estimator.predict(X)
        return self._encoder.inverse_transform(np.asarray(preds_enc, dtype=int))

    def predict_proba(self, X):
        return self._estimator.predict_proba(X)


def augment_landmarks(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    توليد نسخ متنوعة هندسياً ضمن حدود آمنة (دوران 3D، تغيير مقياس، وضوضاء خفيفة)
    مع إعادة تطبيع كل نسخة إلى 63 عنصر بنفس معادلة HandExtractor ومنع أي قيم NaN.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y)

    if copies <= 0 or X_arr.size == 0:
        return X_arr, y_arr

    rng = np.random.default_rng(random_state)
    X_aug, y_aug = [X_arr], [y_arr]

    for _ in range(copies):
        pts = X_arr.reshape(-1, 21, 3).copy()
        n = len(pts)

        # 1. دوران 3D آمن حول الرسغ ضمن حدود واقعية (حوالي ±12° إلى ±15°)
        ax = rng.uniform(-0.18, 0.18, size=(n, 1))
        ay = rng.uniform(-0.22, 0.22, size=(n, 1))
        az = rng.uniform(-0.26, 0.26, size=(n, 1))

        # دوران حول Z
        x1 = pts[:, :, 0] * np.cos(az) - pts[:, :, 1] * np.sin(az)
        y1 = pts[:, :, 0] * np.sin(az) + pts[:, :, 1] * np.cos(az)
        pts[:, :, 0], pts[:, :, 1] = x1, y1

        # دوران حول Y
        x2 = pts[:, :, 0] * np.cos(ay) + pts[:, :, 2] * np.sin(ay)
        z2 = -pts[:, :, 0] * np.sin(ay) + pts[:, :, 2] * np.cos(ay)
        pts[:, :, 0], pts[:, :, 2] = x2, z2

        # دوران حول X
        y3 = pts[:, :, 1] * np.cos(ax) - pts[:, :, 2] * np.sin(ax)
        z3 = pts[:, :, 1] * np.sin(ax) + pts[:, :, 2] * np.cos(ax)
        pts[:, :, 1], pts[:, :, 2] = y3, z3

        # 2. تغيير مقياس الكف ضمن حدود آمنة (Scaling)
        scale_xy = rng.uniform(0.92, 1.08, size=(n, 1, 2))
        pts[:, :, :2] *= scale_xy

        # 3. ضوضاء مفاصل خفيفة (Noise) مع إبقاء الرسغ ثابتاً
        noise_xy = rng.normal(0.0, 0.010, size=(n, 21, 2))
        noise_z = rng.normal(0.0, 0.015, size=(n, 21))
        noise_xy[:, 0, :] = 0.0
        noise_z[:, 0] = 0.0
        pts[:, :, :2] += noise_xy
        pts[:, :, 2] += noise_z

        # 4. إعادة التطبيع بنفس طريقة HandExtractor تماماً
        centered = pts - pts[:, 0:1, :]
        distances = np.linalg.norm(centered, axis=2)
        scales = np.max(distances, axis=1, keepdims=True)

        invalid_mask = (~np.isfinite(scales[:, 0])) | (scales[:, 0] < MIN_AUG_SCALE_EPS)
        safe_scales = np.where(invalid_mask[:, None], 1.0, scales)[:, :, None]

        normalized = (centered / safe_scales).astype(np.float32)
        flat = normalized.reshape(n, 63)

        bad_rows = invalid_mask | (~np.all(np.isfinite(flat), axis=1))
        if np.any(bad_rows):
            flat[bad_rows] = X_arr[bad_rows]

        X_aug.append(flat)
        y_aug.append(y_arr)

    return np.vstack(X_aug), np.concatenate(y_aug)


class StaticSignClassifier:
    def __init__(
        self,
        model_type: str = "svm",
        random_state: int = 42,
        include_palm_orientation: bool = False,
    ):
        self.model_type = model_type.lower()
        self.random_state = random_state
        self.include_palm_orientation = include_palm_orientation
        engineer = HandFeatureEngineer(
            include_palm_orientation=include_palm_orientation
        )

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
                ("fe", engineer),
                ("scaler", StandardScaler()),
                ("classifier", CalibratedClassifierCV(base_svc, cv=2)),
            ])
        elif self.model_type == "rf":
            self.model = Pipeline([
                ("fe", engineer),
                ("scaler", StandardScaler()),
                ("classifier", RandomForestClassifier(
                    n_estimators=250,
                    max_depth=20,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=-1,
                )),
            ])
        elif self.model_type == "xgb":
            if not _XGB_AVAILABLE:
                raise ImportError("مكتبة xgboost غير مثبتة. ثبّتها عبر: pip install xgboost")
            self.model = Pipeline([
                ("fe", engineer),
                ("classifier", _EncodedXGBClassifier(
                    n_estimators=250,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    random_state=self.random_state,
                    n_jobs=-1,
                )),
            ])
        else:
            raise ValueError("Unsupported model_type. Choose 'rf', 'xgb', or 'svm'.")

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
        model_types: tuple[str, ...] = ("rf", "xgb"),
        copies: int = 1,
        random_state: int = 42,
        include_palm_orientation: bool = False,
    ) -> tuple["StaticSignClassifier", dict]:
        """تدريب ومقارنة الموديلات على نفس تقسيمة البيانات الخالية من التسريب."""
        best_model = None
        best_acc = -1.0
        best_name = ""
        comparison = {}

        for m_type in model_types:
            if m_type.lower() == "xgb" and not _XGB_AVAILABLE:
                print("[Warning] تم تخطي XGBoost لأن مكتبة xgboost غير مثبتة.")
                continue

            clf = StaticSignClassifier(
                model_type=m_type,
                random_state=random_state,
                include_palm_orientation=include_palm_orientation,
            )
            clf.train(X_train, y_train, copies=copies)
            eval_summary = clf.evaluate_detailed(X_test, y_test)
            comparison[m_type] = eval_summary
            if eval_summary["accuracy"] > best_acc:
                best_acc = eval_summary["accuracy"]
                best_model = clf
                best_name = m_type

        if best_model is None:
            raise RuntimeError("لم يتم تدريب أي موديل بنجاح. تأكد من تمرير model_types صالحة.")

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
