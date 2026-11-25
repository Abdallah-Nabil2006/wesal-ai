import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def augment_landmarks(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate geometrically augmented hand landmarks.

    Each sample contains 21 landmarks with 3 coordinates (63 features).
    The wrist is re-centered at the origin and each sample is normalized.
    """

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[1] != 63:
        raise ValueError("X must have shape (n_samples, 63).")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values.")

    if copies < 0:
        raise ValueError("copies must be non-negative.")

    if copies == 0:
        return X, y

    rng = np.random.default_rng(42)

    X_aug = [X.copy()]
    y_aug = [y.copy()]

    for _ in range(copies):
        pts = X.reshape(-1, 21, 3).copy()
        n = len(pts)

        # 1. Small 3D rotations
        ax = rng.uniform(-0.20, 0.20, size=(n, 1))
        ay = rng.uniform(-0.26, 0.26, size=(n, 1))
        az = rng.uniform(-0.26, 0.26, size=(n, 1))

        # Rotation around Z
        x1 = pts[:, :, 0] * np.cos(az) - pts[:, :, 1] * np.sin(az)
        y1 = pts[:, :, 0] * np.sin(az) + pts[:, :, 1] * np.cos(az)
        pts[:, :, 0], pts[:, :, 1] = x1, y1

        # Rotation around Y
        x2 = pts[:, :, 0] * np.cos(ay) + pts[:, :, 2] * np.sin(ay)
        z2 = -pts[:, :, 0] * np.sin(ay) + pts[:, :, 2] * np.cos(ay)
        pts[:, :, 0], pts[:, :, 2] = x2, z2

        # Rotation around X
        y3 = pts[:, :, 1] * np.cos(ax) - pts[:, :, 2] * np.sin(ax)
        z3 = pts[:, :, 1] * np.sin(ax) + pts[:, :, 2] * np.cos(ax)
        pts[:, :, 1], pts[:, :, 2] = y3, z3

        # 2. Small XY scaling
        scale_xy = rng.uniform(0.92, 1.08, size=(n, 1, 2))
        pts[:, :, :2] *= scale_xy

        # 3. Small landmark noise
        pts[:, :, :2] += rng.normal(0, 0.012, size=(n, 21, 2))
        pts[:, :, 2] += rng.normal(0, 0.020, size=(n, 21))

        # 4. Re-center around the wrist
        pts -= pts[:, 0:1, :]

        # 5. Normalize each sample
        max_vals = np.max(
            np.abs(pts),
            axis=(1, 2),
            keepdims=True,
        )

        max_vals = np.where(max_vals > 0, max_vals, 1.0)
        pts /= max_vals

        augmented = pts.reshape(-1, 63)

        if not np.all(np.isfinite(augmented)):
            raise ValueError(
                "Augmentation produced NaN or infinite values."
            )

        X_aug.append(augmented)
        y_aug.append(y.copy())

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
            raise ValueError(
                "Unsupported model_type. Choose 'svm' or 'rf'."
            )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        copies: int = 1,
    ):

        X_train_aug, y_train_aug = augment_landmarks(
            X_train,
            y_train,
            copies=copies,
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

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> float:

        preds = self.model.predict(X_test)

        acc = accuracy_score(y_test, preds)

        self.last_report = classification_report(
            y_test,
            preds,
        )

        print(
            f"\n--- تقرير أداء الموديل ({self.model_type.upper()}) ---"
        )

        print(f"الدقة (Accuracy): {acc * 100:.2f}%")
        print(self.last_report)

        return acc

    def predict_with_confidence(
        self,
        features: np.ndarray,
    ) -> tuple[str, float]:

        probs = self.model.predict_proba([features])[0]

        best_idx = int(np.argmax(probs))

        return (
            str(self.model.classes_[best_idx]),
            float(probs[best_idx]),
        )

    def save(self, filepath: str):
        joblib.dump(self.model, filepath)

    @staticmethod
    def load(filepath: str):
        return joblib.load(filepath)
