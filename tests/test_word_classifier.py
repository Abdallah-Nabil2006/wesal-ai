from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
import pytest

from src.models.word_classifier import WordSignClassifier


def _make_synthetic_word_dataset(n_subjects: int = 3, reps_per_word: int = 4):
    rng = np.random.default_rng(42)
    words = ["salam", "pain", "thank_you"]
    X_list, y_list, subj_list = [], [], []

    for s_idx in range(n_subjects):
        subj = f"subj_{s_idx}"
        for w_idx, word in enumerate(words):
            for _ in range(reps_per_word):
                seq = rng.normal(loc=w_idx * 0.5, scale=0.05, size=(30, 65)).astype(np.float32)
                X_list.append(seq)
                y_list.append(word)
                subj_list.append(subj)

    return np.array(X_list), np.array(y_list), np.array(subj_list)


def test_word_classifier_train_predict_and_save_load(tmp_path: Path):
    X, y, _ = _make_synthetic_word_dataset()
    clf = WordSignClassifier(model_type="extratrees", random_state=42, n_jobs=1)
    clf.train(X, y)

    label, conf = clf.predict_with_confidence(X[0])
    assert label in {"salam", "pain", "thank_you"}
    assert 0.0 <= conf <= 1.0

    model_file = tmp_path / "words_model.pkl"
    clf.save(str(model_file))
    loaded = WordSignClassifier.load(str(model_file))
    preds = loaded.predict(X[:3])
    assert len(preds) == 3


def test_word_classifier_invalid_model_type():
    with pytest.raises(ValueError, match="Unsupported model_type"):
        WordSignClassifier(model_type="unknown_model")


def test_train_words_pipeline_end_to_end(tmp_path: Path):
    X, y, subjects = _make_synthetic_word_dataset(n_subjects=3, reps_per_word=4)
    processed_dir = tmp_path / "processed"

    counters: dict[tuple[str, str], int] = {}
    for seq, word, subj in zip(X, y, subjects):
        key = (str(word), str(subj))
        counters[key] = counters.get(key, 0) + 1
        word_dir = processed_dir / str(word)
        word_dir.mkdir(parents=True, exist_ok=True)
        np.save(word_dir / f"{subj}_{counters[key]:02d}.npy", seq)

    spec = importlib.util.spec_from_file_location("train_words", Path("5_train_words.py"))
    assert spec and spec.loader
    train_words = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_words)

    model_out = tmp_path / "saved_models" / "words_model.pkl"
    summary_out = tmp_path / "saved_models" / "words_model_summary.json"

    summary = train_words.run_word_training_pipeline(
        processed_dir=processed_dir,
        model_path=model_out,
        summary_path=summary_out,
        model_types=("extratrees", "rf"),
        random_state=42,
    )

    assert model_out.exists()
    assert summary_out.exists()
    assert summary["best_model"] in {"EXTRATREES", "RF"}
    assert set(summary["dataset_split"]["train_subjects"]).isdisjoint(
        set(summary["dataset_split"]["test_subjects"])
    )
