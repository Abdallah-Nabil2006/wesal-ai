import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.vision.hand_extractor import (
    EXPECTED_FEATURE_DIM,
    MIN_SCALE_EPS,
    NUM_HAND_LANDMARKS,
)

# حدود الـ Augmentation الهندسي الواقعية للغة الإشارة المصرية (ESL)
MAX_ROT_X_RAD = np.deg2rad(8.0)    # إمالة أمامية/خلفية خفيفة (±8 درجات)
MAX_ROT_Y_RAD = np.deg2rad(10.0)   # التفاف جانبي خفيف (±10 درجات)
MAX_ROT_Z_RAD = np.deg2rad(12.0)   # دوران في مستوى الكاميرا (±12 درجة)
SCALE_RANGE = (0.92, 1.08)         # تفاوت حجم اليد / المسافة من الكاميرا (±8%)
NOISE_STD_XY = 0.006               # اهتزاز طبيعي لنقاط MediaPipe في (x, y)
NOISE_STD_Z = 0.010                # اهتزاز عمق Z (أقل دقة بطبيعته في MediaPipe)


def _renormalize_like_extractor(pts: np.ndarray, fallback_pts: np.ndarray) -> np.ndarray:
    """
    إعادة تطبيع مصفوفة نقاط اليد (N, 21, 3) بنفس معادلة HandExtractor.normalize_landmarks:
    1. توسيط النقاط حول الرسغ (Landmark 0 -> [0, 0, 0]).
    2. القسمة على أكبر مسافة إقليدية 3D من الرسغ مع تجنب القسمة على صفر أو NaN.
    """
    centered = pts - pts[:, 0:1, :]
    distances = np.linalg.norm(centered, axis=2)  # (N, 21)
    scales = np.max(distances, axis=1, keepdims=True)  # (N, 1)

    valid = np.isfinite(scales[:, 0]) & (scales[:, 0] >= MIN_SCALE_EPS)
    safe_scales = np.where(valid[:, None], scales, 1.0)

    normalized = centered / safe_scales[:, :, None]
    normalized[:, 0, :] = 0.0  # ضمان تثبيت الرسغ عند نقطة الأصل بدقة

    # حماية أي عينة غير صالحة أو تحتوي NaN بالرجوع للنسخة الأصلية
    row_finite = valid & np.all(np.isfinite(normalized), axis=(1, 2))
    if not np.all(row_finite):
        normalized[~row_finite] = fallback_pts[~row_finite]

    return normalized.astype(np.float32, copy=False)


def augment_landmarks(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    توليد نسخ متنوعة هندسياً (دوران 3D محدود، تحجيم، وتشويش مفاصل دقيق)
    مع إعادة التطبيع بنفس منطق HandExtractor لتعزيز تعميم الموديل دون تغيير هوية الحرف.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y)

    if X_arr.ndim != 2 or X_arr.shape[1] != EXPECTED_FEATURE_DIM:
        raise ValueError(
            f"Expected X with shape (N, {EXPECTED_FEATURE_DIM}), got {X_arr.shape}."
        )
    if len(X_arr) != len(y_arr):
        raise ValueError("X and y must have the same number of samples.")
    if copies <= 0 or len(X_arr) == 0:
        return X_arr, y_arr

    rng = np.random.default_rng(random_state)
    base_pts = X_arr.reshape(-1, NUM_HAND_LANDMARKS, 3)
    X_aug = [X_arr]
    y_aug = [y_arr]

    n = len(base_pts)

    for _ in range(copies):
        pts = base_pts.copy()

        # تثبيت المعصم كمركز للدوران والتحجيم
        wrist = pts[:, 0:1, :].copy()
        rel = pts - wrist

        # 1. دوران ثلاثي الأبعاد ضمن حدود واقعية تحافظ على اتجاه الإشارة
        ax = rng.uniform(-MAX_ROT_X_RAD, MAX_ROT_X_RAD, size=(n, 1))
        ay = rng.uniform(-MAX_ROT_Y_RAD, MAX_ROT_Y_RAD, size=(n, 1))
        az = rng.uniform(-MAX_ROT_Z_RAD, MAX_ROT_Z_RAD, size=(n, 1))

        # دوران حول Z
        cos_z, sin_z = np.cos(az), np.sin(az)
        x1 = rel[:, :, 0] * cos_z - rel[:, :, 1] * sin_z
        y1 = rel[:, :, 0] * sin_z + rel[:, :, 1] * cos_z
        rel[:, :, 0], rel[:, :, 1] = x1, y1

        # دوران حول Y
        cos_y, sin_y = np.cos(ay), np.sin(ay)
        x2 = rel[:, :, 0] * cos_y + rel[:, :, 2] * sin_y
        z2 = -rel[:, :, 0] * sin_y + rel[:, :, 2] * cos_y
        rel[:, :, 0], rel[:, :, 2] = x2, z2

        # دوران حول X
        cos_x, sin_x = np.cos(ax), np.sin(ax)
        y3 = rel[:, :, 1] * cos_x - rel[:, :, 2] * sin_x
        z3 = rel[:, :, 1] * sin_x + rel[:, :, 2] * cos_x
        rel[:, :, 1], rel[:, :, 2] = y3, z3

        # 2. تحجيم طفيف لنسب الكف (Scaling)
        scale_xy = rng.uniform(SCALE_RANGE[0], SCALE_RANGE[1], size=(n, 1, 2))
        rel[:, :, :2] *= scale_xy

        # 3. ضوضاء غاوسية دقيقة تحاكي اهتزاز التتبع دون تشويه وضعية الأصابع
        rel[:, :, :2] += rng.normal(0.0, NOISE_STD_XY, size=(n, NUM_HAND_LANDMARKS, 2))
        rel[:, :, 2] += rng.normal(0.0, NOISE_STD_Z, size=(n, NUM_HAND_LANDMARKS))

        # إعادة تطبيع كل نسخة إلى 63 عنصر بنفس معادلة HandExtractor
        normalized_pts = _renormalize_like_extractor(rel, base_pts)
        X_aug.append(normalized_pts.reshape(n, EXPECTED_FEATURE_DIM))
        y_aug.append(y_arr)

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
            X_train,
            y_train,
            copies=copies,
            random_state=self.random_state,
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
        self.last_report = classification_report(y_test, preds)
        print(f"\n--- تقرير أداء الموديل ({self.model_type.upper()}) ---")
        print(f"الدقة (Accuracy): {acc * 100:.2f}%")
        print(self.last_report)
        return acc

    def predict_with_confidence(self, features: np.ndarray) -> tuple[str, float]:
        probs = self.model.predict_proba([features])[0]
        best_idx = int(np.argmax(probs))
        return str(self.model.classes_[best_idx]), float(probs[best_idx])

    def save(self, filepath: str):
        joblib.dump(self.model, filepath)

    @staticmethod
    def load(filepath: str):
        return joblib.load(filepath)