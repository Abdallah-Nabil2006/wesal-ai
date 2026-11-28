"""
experiments/benchmark_models.py
===============================
اختبار تأثير 9 ميزات جديدة لاتجاه الكف (Palm Orientation) ومقارنة:
1. Random Forest (102 features)
2. XGBoost (102 features)
3. Soft Voting: XGBoost + Random Forest (102 features)
"""

import importlib.util
from itertools import combinations
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.models.static_classifier import augment_landmarks


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_model", ROOT_DIR / "2_train_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# هندسة الخصائص: 63 خام + 15 زاوية + 15 مسافة + 9 اتجاه الكف = 102 ميزة
# ---------------------------------------------------------------------------
JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         # الإبهام
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         # السبابة
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   # الوسطى
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # البنصر
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # الخنصر
]

FINGERTIPS = [4, 8, 12, 16, 20]
TIP_PAIRS = list(combinations(FINGERTIPS, 2))  # 10 أزواج


class HandFeatureEngineer(BaseEstimator, TransformerMixin):
    """يحول 63 إحداثي إلى 102 ميزة شاملة الزوايا والمسافات واتجاه الكف 3D."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        pts = X_arr.reshape(-1, 21, 3)

        # 1) 15 زاوية مفاصل
        angles = []
        for a, b, c in JOINT_TRIPLETS:
            v1 = pts[:, a, :] - pts[:, b, :]
            v2 = pts[:, c, :] - pts[:, b, :]
            denom = (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)) + 1e-8
            cos_val = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
            angles.append(cos_val[:, None])

        # 2) 10 مسافات بين أطراف الصوابع
        tip_dists = [
            np.linalg.norm(pts[:, i, :] - pts[:, j, :], axis=1, keepdims=True)
            for i, j in TIP_PAIRS
        ]

        # 3) 5 مسافات من أطراف الصوابع إلى الرسغ
        wrist_dists = [
            np.linalg.norm(pts[:, tip, :] - pts[:, 0, :], axis=1, keepdims=True)
            for tip in FINGERTIPS
        ]

        # 4) 9 ميزات لاتجاه الكف (3 متجهات وحدة 3D):
        # أ- متجه محور اليد الطولي (من الرسغ 0 إلى قاعدة الوسطى 9)
        v_long = pts[:, 9, :] - pts[:, 0, :]
        u_long = v_long / (np.linalg.norm(v_long, axis=1, keepdims=True) + 1e-8)

        # ب- متجه عرض الكف (من قاعدة الخنصر 17 إلى قاعدة السبابة 5)
        v_lat = pts[:, 5, :] - pts[:, 17, :]
        u_lat = v_lat / (np.linalg.norm(v_lat, axis=1, keepdims=True) + 1e-8)

        # ج- المتجه العمودي على الكف (Palm Normal = Cross Product)
        v_palm = np.cross(pts[:, 5, :] - pts[:, 0, :], pts[:, 17, :] - pts[:, 0, :])
        u_palm = v_palm / (np.linalg.norm(v_palm, axis=1, keepdims=True) + 1e-8)

        return np.hstack([
            X_arr,
            *angles,
            *tip_dists,
            *wrist_dists,
            u_long,   # 3 features
            u_lat,    # 3 features
            u_palm,   # 3 features
        ]).astype(np.float32)


def evaluate_pipeline(name, model, X_train, y_train, X_test, y_test):
    t0 = time.perf_counter()

    le = LabelEncoder()
    y_tr_enc = le.fit_transform(y_train)
    model.fit(X_train, y_tr_enc)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds_enc = model.predict(X_test)
    infer_ms = ((time.perf_counter() - t1) / len(X_test)) * 1000.0
    preds = le.inverse_transform(preds_enc)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)

    print(
        f"{name:<32} | Acc: {acc * 100:6.2f}% | Macro F1: {macro_f1 * 100:6.2f}% "
        f"| Train: {train_time:5.1f}s | Infer: {infer_ms:.3f} ms/sample"
    )
    return acc, macro_f1, preds


def print_top_confusions(y_true, y_pred, top_k: int = 12):
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pairs = []
    for i, true_lbl in enumerate(labels):
        for j, pred_lbl in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), true_lbl, pred_lbl))
    pairs.sort(reverse=True)

    print(f"\n--- أكثر {top_k} أزواج حروف متلخبطة في الفائز ---")
    for count, true_lbl, pred_lbl in pairs[:top_k]:
        print(f"  {true_lbl:<8} -> {pred_lbl:<8} : {count} خطأ")


def main():
    train_mod = _load_train_module()
    X, y, groups = train_mod.load_dataset(validate=False)
    X_train, X_test, y_train, y_test = train_mod.split_by_subject(X, y, groups, random_state=42)

    print(f"\n[Benchmark 102-FE] Augmenting train set ({len(X_train)} rows)...")
    X_train_aug, y_train_aug = augment_landmarks(X_train, y_train, copies=1, random_state=42)

    fe = HandFeatureEngineer()

    rf_clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    xgb_clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    voting_clf = VotingClassifier(
        estimators=[
            ("xgb", XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )),
            ("rf", RandomForestClassifier(
                n_estimators=250,
                max_depth=20,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ],
        voting="soft",
        weights=[2, 1],
    )

    models = [
        ("1. Random Forest (FE 102)", Pipeline([("fe", fe), ("clf", rf_clf)])),
        ("2. XGBoost (FE 102)", Pipeline([("fe", fe), ("clf", xgb_clf)])),
        ("3. Soft Voting XGB+RF (FE 102)", Pipeline([("fe", fe), ("clf", voting_clf)])),
    ]

    print("\n" + "=" * 98)
    best_acc = -1.0
    best_name = ""
    best_preds = None

    for name, pipe in models:
        acc, _, preds = evaluate_pipeline(name, pipe, X_train_aug, y_train_aug, X_test, y_test)
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_preds = preds

    print("=" * 98)
    print(f"[WINNER] {best_name} | Accuracy: {best_acc * 100:.2f}%")
    if best_preds is not None:
        print_top_confusions(y_test, best_preds, top_k=12)


if __name__ == "__main__":
    main()