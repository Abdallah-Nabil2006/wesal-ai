"""
src/data/word_dataset.py
========================
محمّل بيانات الكلمات (Words Dataset Loader) لمشروع Wesal AI — Step 3.

يقرأ نواتج المعالجة التي ينتجها ``src.vision.sequence_preprocessor`` من المسار:

    data/words/processed/<word>/<subject>_<rep>.npy

ويُرجع ``(X, y, subjects)`` بترتيب متطابق بين الثلاثة، ثم يوفّر تقسيمة
Subject-Disjoint (على مستوى الأشخاص) بحيث لا يظهر أي شخص في Train و Test معاً،
لمنع تسريب البيانات (Data Leakage) قبل تدريب موديلات Step 4.
"""

from __future__ import annotations

from dataclasses import dataclass
import numbers
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    WORD_FEATURE_DIM,
    WORD_SEQ_LEN,
    WORDS_PROCESSED_DIR,
)

DEFAULT_PROCESSED_ROOT = WORDS_PROCESSED_DIR
EXPECTED_FEATURE_DIM = WORD_FEATURE_DIM
TARGET_SEQUENCE_LENGTH = WORD_SEQ_LEN


# =====================================
# Configuration
# =====================================

#: بذرة ثابتة وموثّقة: نفس البذرة + نفس البيانات = نفس التقسيمة في كل تشغيل.
RANDOM_STATE = 42

#: نسبة الأشخاص (subjects) المحجوزة لمجموعة الاختبار.
TEST_SIZE = 0.2


# =====================================
# 1. Data Structures
# =====================================

@dataclass(frozen=True)
class WordDatasetSplit:
    """
    تقسيمة Subject-Disjoint جاهزة للتدريب والتقييم.

    كل مصفوفة تحتفظ بترتيب عيناتها الأصلي، فالتسمية ``y[i]`` تخص العينة
    ``X[i]`` والشخص ``subjects[i]``.
    """

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    subjects_train: np.ndarray
    subjects_test: np.ndarray

    def summary(self) -> dict:
        """ملخص عددي سريع للتقسيمة (للطباعة والاختبارات)."""
        return {
            "train_samples": int(len(self.y_train)),
            "test_samples": int(len(self.y_test)),
            "train_subjects": int(np.unique(self.subjects_train).size),
            "test_subjects": int(np.unique(self.subjects_test).size),
            "classes": int(np.unique(np.concatenate([self.y_train, self.y_test])).size),
        }


# =====================================
# 2. Helpers
# =====================================

def subject_from_stem(stem: str) -> str:
    """
    يستخرج معرّف الشخص من اسم الملف: ``abdallah_01`` -> ``abdallah``.

    يتوافق مع اصطلاح ``preprocess_dataset`` في Step 2 الذي يسمّي الملفات
    ``<subject>_<rep>.npy``.
    """
    if not isinstance(stem, str) or not stem.strip():
        raise ValueError("File stem must be a non-empty string.")

    parts = stem.rsplit("_", 1)
    subject = parts[0] if len(parts) == 2 else stem

    if not subject.strip():
        raise ValueError(f"Could not extract a subject id from file stem: {stem!r}")

    return subject


def discover_processed_files(
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
) -> list[tuple[Path, str, str]]:
    """
    يجمع ملفات ``.npy`` المعالجة ويرجع ``[(path, word, subject)]``.

    الترتيب ثابت (أبجدي حسب الكلمة ثم اسم الملف) لضمان تكرار نفس النتائج.
    """
    root = Path(processed_root)

    if not root.exists():
        raise FileNotFoundError(
            f"Processed dataset directory not found: {root}. "
            "Run the Step 2 preprocessing first."
        )

    if not root.is_dir():
        raise ValueError(f"Processed dataset path is not a directory: {root}")

    entries: list[tuple[Path, str, str]] = []

    # نتجاهل المجلدات المخفية (مثل .ipynb_checkpoints / .git) حتى لا تُعتبر كلمة.
    word_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )

    for word_dir in word_dirs:
        for file_path in sorted(word_dir.glob("*.npy")):
            entries.append((file_path, word_dir.name, subject_from_stem(file_path.stem)))

    if not entries:
        raise FileNotFoundError(
            f"No processed .npy files found under {root}. "
            "Run the Step 2 preprocessing first."
        )

    return entries


def _validate_sequence(
    sequence: np.ndarray,
    file_path: Path,
    feature_dim: int,
    sequence_length: int,
) -> None:
    """يتأكد أن العينة الواحدة صالحة: الشكل، النوع، والقيم."""
    if not isinstance(sequence, np.ndarray):
        raise ValueError(
            f"Expected a NumPy array in {file_path}, got {type(sequence).__name__}."
        )

    if sequence.ndim != 2:
        raise ValueError(f"Expected a 2D sequence in {file_path}, got {sequence.ndim}D.")

    expected_shape = (sequence_length, feature_dim)
    if sequence.shape != expected_shape:
        raise ValueError(
            f"Unexpected shape {sequence.shape} in {file_path}; expected {expected_shape}."
        )

    if not np.issubdtype(sequence.dtype, np.number):
        raise ValueError(f"Non-numeric data in {file_path} (dtype={sequence.dtype}).")

    if not np.all(np.isfinite(sequence)):
        raise ValueError(f"Invalid values (NaN/Inf) in {file_path}.")


def _validate_alignment(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """يتأكد أن ``X`` و ``y`` و ``subjects`` متطابقة الطول والترتيب."""
    X = np.asarray(X)
    y = np.asarray(y)
    subjects = np.asarray(subjects)

    if X.ndim != 3:
        raise ValueError(f"X must be a 3D array (samples, length, features), got {X.ndim}D.")

    if y.ndim != 1:
        raise ValueError(f"y must be a 1D array of labels, got {y.ndim}D.")

    if subjects.ndim != 1:
        raise ValueError(f"subjects must be a 1D array, got {subjects.ndim}D.")

    if not (len(X) == len(y) == len(subjects)):
        raise ValueError(
            "X, y and subjects must have the same number of samples "
            f"(got {len(X)}, {len(y)}, {len(subjects)})."
        )

    if len(X) == 0:
        raise ValueError("Dataset is empty; nothing to load or split.")

    return X, y, subjects


# =====================================
# 3. Load Processed Dataset
# =====================================

def load_word_dataset(
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    feature_dim: int = EXPECTED_FEATURE_DIM,
    sequence_length: int = TARGET_SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    يحمّل كل عينات الكلمات المعالجة ويرجع ``(X, y, subjects)``.

    - ``X``: مصفوفة بشكل ``(n_samples, sequence_length, feature_dim)`` ونوع ``float32``.
    - ``y``: تسميات الكلمات (اسم مجلد الكلمة).
    - ``subjects``: معرّفات الأشخاص (من اسم الملف).

    ترتيب الصفوف واحد في الثلاثة، وهو ترتيب ثابت (أبجدي).
    """
    entries = discover_processed_files(processed_root)

    sequences: list[np.ndarray] = []
    labels: list[str] = []
    subjects: list[str] = []

    for file_path, word, subject in entries:
        try:
            sequence = np.load(file_path, allow_pickle=False)
        except (OSError, ValueError) as err:
            raise ValueError(f"Could not read processed file {file_path}: {err}") from err

        _validate_sequence(sequence, file_path, feature_dim, sequence_length)

        sequences.append(sequence.astype(np.float32, copy=False))
        labels.append(word)
        subjects.append(subject)

    X = np.stack(sequences, axis=0)
    y = np.asarray(labels)
    subject_ids = np.asarray(subjects)

    return X, y, subject_ids


# =====================================
# 4. Subject-Disjoint Split
# =====================================

def subject_disjoint_split(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> WordDatasetSplit:
    """
    يقسم البيانات على مستوى الأشخاص (Subject-Disjoint Split).

    لا يظهر أي ``subject`` في Train و Test معاً، فلا يمكن للموديل أن يحفظ
    عينات شخص رآه في التدريب ثم يُقيَّم عليها. التقسيمة متكررة تماماً مع نفس
    ``random_state`` ونفس ترتيب العينات.
    """
    X, y, subjects = _validate_alignment(X, y, subjects)

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, numbers.Real)
        or not 0 < test_size < 1
    ):
        raise ValueError(f"test_size must be a float in (0, 1), got {test_size!r}.")

    unique_subjects = np.unique(subjects)
    if unique_subjects.size < 2:
        raise ValueError(
            "Subject-disjoint split needs at least 2 subjects, "
            f"got {unique_subjects.size}. Add more speakers before splitting."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_index, test_index = next(splitter.split(X, y, groups=subjects))

    shared = set(np.unique(subjects[train_index])) & set(np.unique(subjects[test_index]))
    if shared:
        # حماية إضافية: لو حدث تداخل لأي سبب، نفشل بدل تسريب صامت.
        raise ValueError(
            "Subject leakage detected between train and test: "
            f"{sorted(shared)}"
        )

    return WordDatasetSplit(
        X_train=X[train_index],
        X_test=X[test_index],
        y_train=y[train_index],
        y_test=y[test_index],
        subjects_train=subjects[train_index],
        subjects_test=subjects[test_index],
    )


def load_subject_disjoint_dataset(
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> WordDatasetSplit:
    """يحمّل البيانات ثم يرجع التقسيمة Subject-Disjoint في خطوة واحدة (جاهزة لـ Step 4)."""
    X, y, subjects = load_word_dataset(processed_root=processed_root)
    return subject_disjoint_split(
        X,
        y,
        subjects,
        test_size=test_size,
        random_state=random_state,
    )


if __name__ == "__main__":
    split = load_subject_disjoint_dataset()
    stats = split.summary()
    print(
        "Subject-Disjoint split -> "
        f"train: {stats['train_samples']} samples / {stats['train_subjects']} subjects, "
        f"test: {stats['test_samples']} samples / {stats['test_subjects']} subjects, "
        f"classes: {stats['classes']}"
    )
