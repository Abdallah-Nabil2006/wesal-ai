from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from src.data.word_dataset import load_subject_disjoint_dataset
from src.models.word_classifier import WordSignClassifier, augment_word_dataset
from src.models.words.temporal_xgb import RANDOM_STATE, expected_feature_count
from src.vision.sequence_preprocessor import (
    DEFAULT_PROCESSED_ROOT,
    EXPECTED_FEATURE_DIM,
    TARGET_SEQUENCE_LENGTH,
)

MODEL_PATH = Path("saved_models/words_model.pkl")
SUMMARY_PATH = Path("saved_models/words_model_summary.json")

# أسماء المسارات زي ما بتظهر في ملخص التدريب
_VARIANT_LABELS = {
    "extratrees": "ExtraTrees",
    "calibrated": "CalibratedExtraTrees",
    "soft_voting": "SoftVoting",
}


def run_word_training_pipeline(
    processed_dir: Path | str = DEFAULT_PROCESSED_ROOT,
    model_path: Path | str = MODEL_PATH,
    summary_path: Path | str = SUMMARY_PATH,
    n_windows: int = 3,
    n_estimators: int = 400,
    class_weight: str = "balanced",
    random_state: int = RANDOM_STATE,
    augment_copies: int = 0,
    variant: str = "extratrees",
) -> dict:
    """Train and evaluate the winning word model on subject-disjoint splits."""
    split = load_subject_disjoint_dataset(
        processed_root=processed_dir,
        random_state=random_state,
    )

    train_subj = sorted({str(s) for s in split.subjects_train})
    test_subj = sorted({str(s) for s in split.subjects_test})
    print(f"[SPLIT] Train subjects ({len(split.X_train)} clips): {train_subj}")
    print(f"[SPLIT] Test  subjects ({len(split.X_test)} clips): {test_subj}")

    X_train, y_train = split.X_train, split.y_train
    if augment_copies > 0:
        # نسخ صناعية على التدريب فقط — الاختبار يفضل زي ما هو
        X_train, y_train = augment_word_dataset(
            X_train, y_train, copies=augment_copies, random_state=random_state
        )
        print(f"[AUGMENT] {len(split.X_train)} -> {len(X_train)} training clips")

    classifier = WordSignClassifier(
        n_windows=n_windows,
        n_estimators=n_estimators,
        class_weight=class_weight,
        random_state=random_state,
        variant=variant,
    )
    classifier.fit(X_train, y_train)
    eval_metrics = classifier.evaluate_detailed(split.X_test, split.y_test)

    model_path = Path(model_path)
    summary_path = Path(summary_path)
    classifier.save(model_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    classes = sorted({str(c) for c in split.y_train} | {str(c) for c in split.y_test})

    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "reproducibility": {
            "random_state": random_state,
            "sequence_length": TARGET_SEQUENCE_LENGTH,
            "raw_feature_dim": EXPECTED_FEATURE_DIM,
            "n_windows": n_windows,
            "engineered_features": expected_feature_count(EXPECTED_FEATURE_DIM, n_windows),
            "model": _VARIANT_LABELS.get(variant, variant.upper()),
            "n_estimators": n_estimators,
            "class_weight": class_weight,
            "augment_copies": augment_copies,
        },
        "dataset_split": {
            "total_samples": int(len(split.X_train) + len(split.X_test)),
            "train_samples": int(len(split.X_train)),
            "test_samples": int(len(split.X_test)),
            "train_subjects": train_subj,
            "test_subjects": test_subj,
            "num_classes": len(classes),
            "classes": classes,
        },
        "model": variant.upper(),
        "macro_f1": eval_metrics["macro_f1"],
        "accuracy": eval_metrics["accuracy"],
        "weighted_f1": eval_metrics["weighted_f1"],
        "per_class_metrics": eval_metrics["per_class_metrics"],
        "model_file": model_path.as_posix(),
    }

    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary_data, fh, ensure_ascii=False, indent=2)

    print(
        f"[SAVED] Word model ({variant.upper()}) | "
        f"Macro F1: {eval_metrics['macro_f1']:.4f} | "
        f"Accuracy: {eval_metrics['accuracy'] * 100:.2f}% -> {model_path.as_posix()}"
    )
    print(f"[SAVED] Training summary -> {summary_path.as_posix()}")
    return summary_data


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="تدريب نموذج الكلمات (ExtraTrees).")
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--summary-path", default=str(SUMMARY_PATH))
    parser.add_argument("--n-windows", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--augment",
        type=int,
        default=0,
        metavar="COPIES",
        help="عدد النسخ الصناعية لكل مقطع تدريب (0 = بدون)",
    )
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--calibrate",
        action="store_true",
        help="CalibratedClassifierCV فوق ExtraTrees",
    )
    variant.add_argument(
        "--soft-voting",
        action="store_true",
        help="تصويت ناعم: ExtraTrees + LogisticRegression مطبّعة",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args(sys.argv[1:])
    chosen = "extratrees"
    if args.calibrate:
        chosen = "calibrated"
    elif args.soft_voting:
        chosen = "soft_voting"
    run_word_training_pipeline(
        processed_dir=args.processed_dir,
        model_path=args.model_path,
        summary_path=args.summary_path,
        n_windows=args.n_windows,
        n_estimators=args.n_estimators,
        random_state=args.seed,
        augment_copies=args.augment,
        variant=chosen,
    )
