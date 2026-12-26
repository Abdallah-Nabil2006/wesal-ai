from collections import defaultdict
from datetime import datetime
import argparse
import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.data.validator import DatasetValidator
from src.models.static_classifier import StaticSignClassifier

DATA_DIR = Path("data/letters")
MODEL_PATH = Path("saved_models/letters_model.pkl")
SUMMARY_PATH = Path("saved_models/letters_model_summary.json")

EXPECTED_FEATURES = 63
EDGE_TRIM = 3          # Drop first/last N transition frames per file
MAX_PER_SUBJECT = 250  # Cap samples per person per letter
MIN_PER_LETTER = 300   # Minimum warning threshold per letter


def get_subject_id(filepath: Path) -> str:
    """Normalize filenames like 'abdallah1.csv' or 'abdoellaithy 1.csv' -> subject name."""
    stem = filepath.stem.lower().strip()
    return re.sub(r"[\s_\-]*\d+$", "", stem).strip() or stem


def normalize_landmarks_l2(X: np.ndarray) -> np.ndarray:
    """Re-normalize 63-value rows exactly like ``HandExtractor.normalize_landmarks``.

    Center every hand on the wrist, then divide by the largest distance from it.
    """
    arr = np.asarray(X, dtype=np.float32).reshape(-1, 21, 3).copy()
    arr -= arr[:, 0:1, :]
    scales = np.max(np.linalg.norm(arr, axis=2), axis=1, keepdims=True)
    scales = np.where(np.isfinite(scales) & (scales > 1e-6), scales, 1.0)
    return (arr / scales[:, :, None]).reshape(-1, 63).astype(np.float32)


def saved_model_info(model_path: Path | str, comparison: dict) -> tuple[str, float]:
    """Read the saved file back so the summary names the model that is really in it."""
    pipeline = joblib.load(model_path)
    classifier = getattr(pipeline, "named_steps", {}).get("classifier", pipeline)
    names = {"RandomForestClassifier": "RF", "_EncodedXGBClassifier": "XGB"}
    name = names.get(type(classifier).__name__, type(classifier).__name__.upper())
    accuracy = comparison.get(name.lower(), {}).get("accuracy")
    return name, accuracy


def clean_dataframe(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Validate 63 features, trim edge frames, and drop NaN/zero/unnormalized rows."""
    if df.empty or df.shape[1] != EXPECTED_FEATURES:
        return np.empty((0, EXPECTED_FEATURES), dtype=np.float32), len(df)

    raw_len = len(df)
    data = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    if len(data) >= 30:
        data = data[EDGE_TRIM:-EDGE_TRIM]

    valid_mask = (
        np.all(np.isfinite(data), axis=1)
        & ~np.all(np.isclose(data, 0.0, atol=1e-6), axis=1)
        & (np.max(np.abs(data), axis=1) <= 1.05)
    )
    cleaned = data[valid_mask]
    return cleaned, raw_len - len(cleaned)


def load_dataset(
    data_dir: Path | str = DATA_DIR,
    validate: bool = True,
    l2_normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data_dir = Path(data_dir)
    if validate:
        validator = DatasetValidator()
        report = validator.validate_directory(str(data_dir))
        print(report.format_report())
        if not report.passed:
            raise ValueError("فشل فحص جودة البيانات! يرجى مراجعة الأخطاء أعلاه قبل التدريب.")

    if not data_dir.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    grouped = defaultdict(lambda: defaultdict(list))
    total_rejected = 0

    for letter_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for csv_path in sorted(letter_dir.glob("*.csv")):
            df = pd.read_csv(csv_path)
            cleaned, rejected = clean_dataframe(df)
            total_rejected += rejected
            if len(cleaned) > 0:
                grouped[letter_dir.name][get_subject_id(csv_path)].append(cleaned)

    X_list, y_list, groups_list = [], [], []
    print(f"\n{'Letter':<10} {'Subjects':>8} {'Samples':>9} {'Status':>8}")
    print("-" * 40)

    for letter, subjects in sorted(grouped.items()):
        letter_total = 0
        for subject, arrays in sorted(subjects.items()):
            merged = np.vstack(arrays)
            if len(merged) > MAX_PER_SUBJECT:
                idx = np.linspace(0, len(merged) - 1, MAX_PER_SUBJECT, dtype=int)
                merged = merged[idx]
            if l2_normalize:
                merged = normalize_landmarks_l2(merged)

            X_list.append(merged)
            y_list.extend([letter] * len(merged))
            groups_list.extend([subject] * len(merged))
            letter_total += len(merged)

        status = "OK" if letter_total >= MIN_PER_LETTER else "LOW"
        print(f"{letter:<10} {len(subjects):>8} {letter_total:>9} {status:>8}")

    if not X_list:
        raise ValueError(f"No valid CSV data found in {data_dir}")

    print(f"\n[INFO] Total rejected rows (edges/corrupted/unnormalized): {total_rejected}")
    return np.vstack(X_list), np.array(y_list), np.array(groups_list)


def split_by_subject(X: np.ndarray, y: np.ndarray, groups: np.ndarray, random_state: int = 42):
    """Split train/test with zero subject overlap (prevents data leakage)."""
    unique_subjects = sorted(set(groups))
    if len(unique_subjects) < 2:
        print("[WARNING] Fewer than 2 subjects found; falling back to stratified random split.")
        return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)

    n_splits = min(5, len(unique_subjects))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    best_split = max(
        sgkf.split(X, y, groups),
        key=lambda idx: (len(set(y[idx[1]])), -abs(len(idx[1]) / len(y) - 0.2)),
    )
    train_idx, test_idx = best_split

    train_subj = [str(s) for s in sorted(set(groups[train_idx]))]
    test_subj = [str(s) for s in sorted(set(groups[test_idx]))]
    assert set(train_subj).isdisjoint(set(test_subj)), "Data leakage detected!"

    print(f"[SPLIT] Train subjects ({len(train_idx)} rows): {train_subj}")
    print(f"[SPLIT] Test  subjects ({len(test_idx)} rows): {test_subj}\n")
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def run_training_pipeline(
    data_dir: Path | str = DATA_DIR,
    model_path: Path | str = MODEL_PATH,
    summary_path: Path | str = SUMMARY_PATH,
    model_types: tuple[str, ...] = ("rf", "xgb"),
    random_state: int = 42,
    aug_copies: int = 1,
    validate: bool = True,
    l2_normalize: bool = False,
    include_palm_orientation: bool = False,
) -> dict:
    """Run leak-free training, per-class evaluation, and save reproducible summary."""
    X, y, groups = load_dataset(
        data_dir=data_dir, validate=validate, l2_normalize=l2_normalize
    )
    unique_classes = sorted(set(y))
    if len(unique_classes) < 2:
        raise ValueError("Need at least 2 letters to train.")

    X_train, X_test, y_train, y_test = split_by_subject(X, y, groups, random_state=random_state)

    best_model, comparison_report = StaticSignClassifier.compare_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        model_types=model_types,
        copies=aug_copies,
        random_state=random_state,
        include_palm_orientation=include_palm_orientation,
    )

    model_path = Path(model_path)
    summary_path = Path(summary_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_model.save(str(model_path))

    # الملخص يوصف الملف المحفوظ فعلاً، مش الفائز قبل الحفظ بس
    saved_model, saved_accuracy = saved_model_info(model_path, comparison_report["models"])
    best_key = saved_model.lower()
    if saved_accuracy is None:
        saved_accuracy = comparison_report["best_accuracy"]
    feature_count = 93 + (9 if include_palm_orientation else 0)
    feature_note = "63 raw + 15 joint angles + 15 distances"
    if include_palm_orientation:
        feature_note += " + 9 palm orientation"

    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "reproducibility": {
            "random_state": random_state,
            "aug_copies": aug_copies,
            "edge_trim": EDGE_TRIM,
            "max_per_subject": MAX_PER_SUBJECT,
            "min_per_letter": MIN_PER_LETTER,
            "feature_engineering": f"{feature_count} ({feature_note})",
            "model_types": list(model_types),
            "l2_normalize": l2_normalize,
            "include_palm_orientation": include_palm_orientation,
        },
        "dataset_split": {
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "num_classes": len(unique_classes),
            "classes": [str(c) for c in unique_classes],
        },
        "best_model": saved_model,
        "best_accuracy": saved_accuracy,
        "comparison_accuracy": comparison_report["models"],
        "per_class_metrics": comparison_report["models"].get(
            best_key, comparison_report["models"][comparison_report["best_model"].lower()]
        )["per_class_metrics"],
        "model_file": str(model_path),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(
        f"[SAVED] Best model ({saved_model}) | "
        f"Accuracy: {saved_accuracy * 100:.2f}% -> {model_path}"
    )
    print(f"[SAVED] Training summary -> {summary_path}")
    return summary_data


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="تدريب نموذج الحروف (RF / XGBoost).")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--summary-path", default=str(SUMMARY_PATH))
    parser.add_argument("--models", default="rf,xgb", help="rf,xgb أو rf فقط")
    parser.add_argument("--aug-copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--l2-normalize",
        action="store_true",
        help="إعادة تطبيع عينات الحروف بنفس قاعدة HandExtractor",
    )
    parser.add_argument(
        "--palm-orientation",
        action="store_true",
        help="إضافة 9 ميزات لاتجاه الكف (102 ميزة بدل 93)",
    )
    parser.add_argument("--skip-validation", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args(sys.argv[1:])
    run_training_pipeline(
        data_dir=args.data_dir,
        model_path=args.model_path,
        summary_path=args.summary_path,
        model_types=tuple(m.strip() for m in args.models.split(",") if m.strip()),
        random_state=args.seed,
        aug_copies=args.aug_copies,
        validate=not args.skip_validation,
        l2_normalize=args.l2_normalize,
        include_palm_orientation=args.palm_orientation,
    )
