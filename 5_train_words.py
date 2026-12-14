from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from src.data.word_dataset import load_subject_disjoint_dataset
from src.models.word_classifier import WordSignClassifier
from src.models.words.temporal_xgb import RANDOM_STATE, expected_feature_count
from src.vision.sequence_preprocessor import (
    DEFAULT_PROCESSED_ROOT,
    EXPECTED_FEATURE_DIM,
    TARGET_SEQUENCE_LENGTH,
)

MODEL_PATH = Path("saved_models/words_model.pkl")
SUMMARY_PATH = Path("saved_models/words_model_summary.json")


def run_word_training_pipeline(
    processed_dir: Path | str = DEFAULT_PROCESSED_ROOT,
    model_path: Path | str = MODEL_PATH,
    summary_path: Path | str = SUMMARY_PATH,
    n_windows: int = 3,
    n_estimators: int = 400,
    class_weight: str = "balanced",
    random_state: int = RANDOM_STATE,
) -> dict:
    """Train and evaluate the winning ExtraTrees word model on subject-disjoint splits."""
    split = load_subject_disjoint_dataset(
        processed_root=processed_dir,
        random_state=random_state,
    )

    train_subj = sorted({str(s) for s in split.subjects_train})
    test_subj = sorted({str(s) for s in split.subjects_test})
    print(f"[SPLIT] Train subjects ({len(split.X_train)} clips): {train_subj}")
    print(f"[SPLIT] Test  subjects ({len(split.X_test)} clips): {test_subj}")

    classifier = WordSignClassifier(
        n_windows=n_windows,
        n_estimators=n_estimators,
        class_weight=class_weight,
        random_state=random_state,
    )
    classifier.fit(split.X_train, split.y_train)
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
            "model": "ExtraTrees",
            "n_estimators": n_estimators,
            "class_weight": class_weight,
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
        "model": "EXTRATREES",
        "macro_f1": eval_metrics["macro_f1"],
        "accuracy": eval_metrics["accuracy"],
        "weighted_f1": eval_metrics["weighted_f1"],
        "per_class_metrics": eval_metrics["per_class_metrics"],
        "model_file": model_path.as_posix(),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(
        f"[SAVED] Word model (EXTRATREES) | "
        f"Macro F1: {eval_metrics['macro_f1']:.4f} | "
        f"Accuracy: {eval_metrics['accuracy'] * 100:.2f}% -> {model_path.as_posix()}"
    )
    print(f"[SAVED] Training summary -> {summary_path.as_posix()}")
    return summary_data


if __name__ == "__main__":
    run_word_training_pipeline()
