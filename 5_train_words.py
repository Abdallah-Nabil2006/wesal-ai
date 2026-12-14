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
    model_types: tuple[str, ...] = ("extratrees", "rf", "xgb"),
    n_windows: int = 3,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Train and evaluate word models on subject-disjoint splits and save the winner."""
    split = load_subject_disjoint_dataset(
        processed_root=processed_dir,
        random_state=random_state,
    )

    train_subj = sorted({str(s) for s in split.subjects_train})
    test_subj = sorted({str(s) for s in split.subjects_test})
    print(f"[SPLIT] Train subjects ({len(split.X_train)} clips): {train_subj}")
    print(f"[SPLIT] Test  subjects ({len(split.X_test)} clips): {test_subj}")

    best_model, comparison_report = WordSignClassifier.compare_models(
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
        y_test=split.y_test,
        model_types=model_types,
        n_windows=n_windows,
        random_state=random_state,
    )

    model_path = Path(model_path)
    summary_path = Path(summary_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_model.save(str(model_path))

    best_key = comparison_report["best_model"].lower()
    classes = sorted({str(c) for c in split.y_train} | {str(c) for c in split.y_test})

    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "reproducibility": {
            "random_state": random_state,
            "sequence_length": TARGET_SEQUENCE_LENGTH,
            "raw_feature_dim": EXPECTED_FEATURE_DIM,
            "n_windows": n_windows,
            "engineered_features": expected_feature_count(EXPECTED_FEATURE_DIM, n_windows),
            "model_types": list(model_types),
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
        "best_model": comparison_report["best_model"],
        "best_macro_f1": comparison_report["best_macro_f1"],
        "best_accuracy": comparison_report["best_accuracy"],
        "comparison": comparison_report["models"],
        "per_class_metrics": comparison_report["models"][best_key]["per_class_metrics"],
        "model_file": str(model_path),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(
        f"[SAVED] Best word model ({comparison_report['best_model']}) | "
        f"Macro F1: {comparison_report['best_macro_f1']:.4f} | "
        f"Accuracy: {comparison_report['best_accuracy'] * 100:.2f}% -> {model_path}"
    )
    print(f"[SAVED] Training summary -> {summary_path}")
    return summary_data


if __name__ == "__main__":
    run_word_training_pipeline()
