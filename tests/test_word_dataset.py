"""
test_word_dataset.py
====================
اختبارات وحدة (Unit Tests) لمحمّل بيانات الكلمات والتقسيمة Subject-Disjoint
في مشروع Wesal AI (Step 3).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.word_dataset import (
    RANDOM_STATE,
    discover_processed_files,
    load_subject_disjoint_dataset,
    load_word_dataset,
    subject_disjoint_split,
    subject_from_stem,
)
from src.vision.sequence_preprocessor import (
    EXPECTED_FEATURE_DIM,
    TARGET_SEQUENCE_LENGTH,
)


# =====================================
# Helpers
# =====================================

def _make_sequence(seed: int = 0, fill_value: float | None = None) -> np.ndarray:
    """عينة معالجة صالحة بشكل (30, 65)."""
    if fill_value is not None:
        return np.full(
            (TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM),
            fill_value,
            dtype=np.float32,
        )
    return (
        np.random.default_rng(seed)
        .random((TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM))
        .astype(np.float32)
    )


def _write_sample(
    root,
    word: str,
    subject: str,
    rep: str = "01",
    fill_value: float | None = None,
) -> None:
    folder = root / word
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{subject}_{rep}.npy", _make_sequence(fill_value=fill_value))


def _build_dataset(
    tmp_path,
    words=("salam", "shukran"),
    subjects=("ahmed", "mona", "sara"),
    reps=("01", "02"),
):
    root = tmp_path / "processed"
    for word in words:
        for subject in subjects:
            for rep in reps:
                _write_sample(root, word, subject, rep)
    return root


# =====================================
# 1. Subject Extraction & Discovery
# =====================================

def test_subject_from_stem():
    assert subject_from_stem("abdallah_01") == "abdallah"
    assert subject_from_stem("mohamed_ali_03") == "mohamed_ali"
    assert subject_from_stem("solo") == "solo"


def test_subject_from_invalid_stem():
    with pytest.raises(ValueError):
        subject_from_stem("")
    with pytest.raises(ValueError):
        subject_from_stem("   ")


def test_discover_processed_files_is_sorted(tmp_path):
    root = _build_dataset(tmp_path, words=("shukran", "salam"), subjects=("sara", "ahmed"), reps=("01",))

    entries = discover_processed_files(root)

    assert [word for _, word, _ in entries] == ["salam", "salam", "shukran", "shukran"]
    assert [subject for _, _, subject in entries] == ["ahmed", "sara", "ahmed", "sara"]


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_processed_files(tmp_path / "does_not_exist")


def test_empty_directory_raises(tmp_path):
    root = tmp_path / "processed"
    (root / "salam").mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        discover_processed_files(root)


# =====================================
# 2. Loading
# =====================================

def test_load_word_dataset_shapes_and_order(tmp_path):
    root = _build_dataset(tmp_path)

    X, y, subjects = load_word_dataset(root)

    assert X.shape == (12, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM)
    assert X.dtype == np.float32
    assert len(X) == len(y) == len(subjects) == 12
    assert set(y) == {"salam", "shukran"}
    assert set(subjects) == {"ahmed", "mona", "sara"}


def test_loading_keeps_label_tied_to_sample(tmp_path):
    root = tmp_path / "processed"
    expected = {}
    fill = 0.1
    for word in ("salam", "shukran"):
        for subject in ("ahmed", "mona"):
            _write_sample(root, word, subject, fill_value=fill)
            expected[(word, subject)] = fill
            fill = round(fill + 0.1, 2)

    X, y, subjects = load_word_dataset(root)

    for index in range(len(X)):
        value = float(X[index, 0, 0])
        assert expected[(str(y[index]), str(subjects[index]))] == pytest.approx(value)


def test_invalid_shape_raises(tmp_path):
    root = tmp_path / "processed"
    (root / "salam").mkdir(parents=True)
    np.save(root / "salam" / "ahmed_01.npy", np.zeros((10, EXPECTED_FEATURE_DIM)))

    with pytest.raises(ValueError, match="Unexpected shape"):
        load_word_dataset(root)


def test_nan_values_raise(tmp_path):
    root = tmp_path / "processed"
    (root / "salam").mkdir(parents=True)
    sequence = _make_sequence(seed=1)
    sequence[0, 0] = np.nan
    np.save(root / "salam" / "ahmed_01.npy", sequence)

    with pytest.raises(ValueError, match="NaN/Inf"):
        load_word_dataset(root)


def test_non_numeric_data_raises(tmp_path):
    root = tmp_path / "processed"
    (root / "salam").mkdir(parents=True)
    np.save(
        root / "salam" / "ahmed_01.npy",
        np.full((TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM), "x"),
    )

    with pytest.raises(ValueError, match="Non-numeric"):
        load_word_dataset(root)


# =====================================
# 3. Subject-Disjoint Split
# =====================================

def _synthetic_arrays(n_subjects: int = 6, reps: int = 4):
    """X تحمل رقم العينة في أول قيمة، لفحص بقاء التسمية مرتبطة بعينتها."""
    n_samples = n_subjects * reps
    X = np.zeros((n_samples, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM), dtype=np.float32)
    X[:, 0, 0] = np.arange(n_samples)
    y = np.array([f"word{i % 3}" for i in range(n_samples)])
    subjects = np.array([f"subject{i // reps}" for i in range(n_samples)])
    return X, y, subjects


def test_split_is_reproducible():
    X, y, subjects = _synthetic_arrays()

    first = subject_disjoint_split(X, y, subjects)
    second = subject_disjoint_split(X, y, subjects)

    assert np.array_equal(first.X_train, second.X_train)
    assert np.array_equal(first.X_test, second.X_test)
    assert np.array_equal(first.y_train, second.y_train)
    assert np.array_equal(first.y_test, second.y_test)
    assert np.array_equal(first.subjects_train, second.subjects_train)
    assert np.array_equal(first.subjects_test, second.subjects_test)


def test_split_has_no_shared_subject():
    X, y, subjects = _synthetic_arrays()

    split = subject_disjoint_split(X, y, subjects)

    train_subjects = set(split.subjects_train)
    test_subjects = set(split.subjects_test)

    assert train_subjects.isdisjoint(test_subjects)
    assert train_subjects | test_subjects == set(subjects)
    assert len(split.X_train) > 0
    assert len(split.X_test) > 0


def test_split_keeps_labels_tied_to_samples():
    X, y, subjects = _synthetic_arrays()

    split = subject_disjoint_split(X, y, subjects)

    for X_part, y_part, subjects_part in (
        (split.X_train, split.y_train, split.subjects_train),
        (split.X_test, split.y_test, split.subjects_test),
    ):
        sample_ids = X_part[:, 0, 0].astype(int)
        assert np.array_equal(y_part, np.array([f"word{i % 3}" for i in sample_ids]))
        assert np.array_equal(subjects_part, np.array([f"subject{i // 4}" for i in sample_ids]))


def test_split_respects_test_size():
    X, y, subjects = _synthetic_arrays(n_subjects=10)

    split = subject_disjoint_split(X, y, subjects, test_size=0.3)

    assert len(set(split.subjects_test)) == 3
    assert len(set(split.subjects_train)) == 7


def test_split_needs_two_subjects():
    X, y, subjects = _synthetic_arrays(n_subjects=1)

    with pytest.raises(ValueError, match="at least 2 subjects"):
        subject_disjoint_split(X, y, subjects)


def test_split_rejects_mismatched_lengths():
    X, y, subjects = _synthetic_arrays()

    with pytest.raises(ValueError, match="same number of samples"):
        subject_disjoint_split(X, y[:-1], subjects)


def test_split_rejects_invalid_test_size():
    X, y, subjects = _synthetic_arrays()

    with pytest.raises(ValueError, match="test_size"):
        subject_disjoint_split(X, y, subjects, test_size=1.5)


def test_split_summary():
    X, y, subjects = _synthetic_arrays()

    stats = subject_disjoint_split(X, y, subjects).summary()

    assert stats["train_samples"] + stats["test_samples"] == len(y)
    assert stats["train_subjects"] + stats["test_subjects"] == 6
    assert stats["classes"] == 3


# =====================================
# 4. End-to-End
# =====================================

def test_load_subject_disjoint_dataset(tmp_path):
    root = _build_dataset(tmp_path, words=("salam", "shukran"), subjects=("ahmed", "mona", "sara", "omar"), reps=("01", "02"))

    split = load_subject_disjoint_dataset(root)

    assert split.X_train.shape[1:] == (TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM)
    assert split.X_test.shape[1:] == (TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM)
    assert set(split.subjects_train).isdisjoint(set(split.subjects_test))
    assert set(split.subjects_train) | set(split.subjects_test) == {"ahmed", "mona", "sara", "omar"}
    assert len(split.y_train) == len(split.subjects_train)
    assert len(split.y_test) == len(split.subjects_test)


def test_manifest_and_sidecar_files_are_ignored(tmp_path):
    root = _build_dataset(tmp_path, words=("salam",), subjects=("ahmed", "mona"), reps=("01",))

    for file_path in sorted(root.glob("salam/*.npy")):
        file_path.with_suffix(".json").write_text(
            '{"word": "salam", "subject": "x"}', encoding="utf-8"
        )
    (root / "manifest.json").write_text("[]", encoding="utf-8")

    X, y, subjects = load_word_dataset(root)

    assert X.shape[0] == 2
    assert set(subjects) == {"ahmed", "mona"}


def test_hidden_directories_are_not_treated_as_words(tmp_path):
    root = _build_dataset(tmp_path, words=("salam",), subjects=("ahmed", "mona"), reps=("01",))
    _write_sample(root, ".ipynb_checkpoints", "ahmed")

    X, y, subjects = load_word_dataset(root)

    assert set(y) == {"salam"}
    assert len(X) == len(y) == len(subjects) == 2


def test_split_accepts_numpy_float_test_size():
    X = np.zeros((10, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM), dtype=np.float32)
    y = np.array(["a", "b"] * 5)
    subjects = np.repeat(["s1", "s2", "s3", "s4", "s5"], 2)

    split = subject_disjoint_split(X, y, subjects, test_size=np.float32(0.2))

    assert set(split.subjects_train).isdisjoint(set(split.subjects_test))


def test_split_rejects_bool_test_size():
    X = np.zeros((4, TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM), dtype=np.float32)
    y = np.array(["a", "b", "a", "b"])
    subjects = np.array(["s1", "s1", "s2", "s2"])

    with pytest.raises(ValueError):
        subject_disjoint_split(X, y, subjects, test_size=True)
