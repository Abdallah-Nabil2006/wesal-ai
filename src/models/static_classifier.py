import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MIN_AUG_SCALE_EPS = 1e-6


def augment_landmarks(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
    random_state: int = 42,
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
        X_train_aug, y_train_aug = augment_landmarks(X_train, y_train, copies=copies)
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