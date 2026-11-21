import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


class StaticSignClassifier:
    def __init__(self, model_type: str = "svm"):
        self.model_type = model_type.lower()
        if self.model_type == "svm":
            self.model = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=42),
            )
        elif self.model_type == "rf":
            self.model = RandomForestClassifier(
                n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1
            )
        else:
            raise ValueError("Unsupported model_type. Choose 'svm' or 'rf'.")

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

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