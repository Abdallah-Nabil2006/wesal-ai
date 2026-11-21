import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def augment_landmarks(X: np.ndarray, y: np.ndarray, copies: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    توليد نسخ متنوعة هندسياً (دوران 3D، تغيير نسب الكف، وتشويش مفاصل)
    لضمان تعميم الموديل على أي مكان وإضاءة وزاوية كاميرا.
    """
    rng = np.random.default_rng(42)
    X_aug, y_aug = [X], [y]

    for _ in range(copies):
        pts = X.reshape(-1, 21, 3).copy()
        n = len(pts)

        # 1. دوران 3D خفيف حول X (إمالة) و Y (التفاف جانبي) و Z (دوران مستوي)
        ax = rng.uniform(-0.20, 0.20, size=(n, 1))  # ~ ±11 درجة
        ay = rng.uniform(-0.26, 0.26, size=(n, 1))  # ~ ±15 درجة
        az = rng.uniform(-0.26, 0.26, size=(n, 1))  # ~ ±15 درجة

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

        # 2. تغيير نسب الكف والصوابع (Scaling)
        scale_xy = rng.uniform(0.92, 1.08, size=(n, 1, 2))
        pts[:, :, :2] *= scale_xy

        # 3. تشويش دقيق للمفاصل + إزاحة عمق Z
        pts[:, :, :2] += rng.normal(0, 0.012, size=(n, 21, 2))
        pts[:, :, 2] += rng.normal(0, 0.020, size=(n, 21))

        # إعادة التطبيع بعد التعديل عشان يفضل المدى متطابق مع وقت التشغيل
        max_vals = np.max(np.abs(pts), axis=(1, 2), keepdims=True)
        max_vals[max_vals == 0] = 1.0
        pts /= max_vals

        X_aug.append(pts.reshape(-1, 63))
        y_aug.append(y)

    return np.vstack(X_aug), np.concatenate(y_aug)


class StaticSignClassifier:
    def __init__(self, model_type: str = "svm"):
        self.model_type = model_type.lower()
        if self.model_type == "svm":
            self.model = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=1.5, gamma="scale", probability=True, class_weight="balanced", random_state=42),
            )
        elif self.model_type == "rf":
            self.model = RandomForestClassifier(
                n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
            )
        else:
            raise ValueError("Unsupported model_type. Choose 'svm' or 'rf'.")

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        X_train_aug, y_train_aug = augment_landmarks(X_train, y_train, copies=5)
        self.model.fit(X_train_aug, y_train_aug)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> float:
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"\n--- تقرير أداء الموديل ({self.model_type.upper()}) ---")
        print(f"الدقة (Accuracy): {acc * 100:.2f}%")
        print(classification_report(y_test, preds))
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