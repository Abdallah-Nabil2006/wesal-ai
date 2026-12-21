from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.config import (
    WORD_FEATURE_DIM,
    WORD_SEQ_LEN,
    WORDS_PROCESSED_DIR,
    WORDS_RAW_DIR,
)


# =====================================
# Configuration
# =====================================

TARGET_SEQUENCE_LENGTH = WORD_SEQ_LEN
MIN_SEQUENCE_LENGTH = 10
EXPECTED_FEATURE_DIM = WORD_FEATURE_DIM
MOTION_THRESHOLD = 0.004  # متوافق مع ارتعاش MediaPipe الطبيعي لكاميرا الويب

DEFAULT_RAW_ROOT = WORDS_RAW_DIR
DEFAULT_PROCESSED_ROOT = WORDS_PROCESSED_DIR


# =====================================
# 1. Validate Sequence
# =====================================

def validate_sequence(
    sequence: np.ndarray,
    expected_feature_dim: int = EXPECTED_FEATURE_DIM,
    min_sequence_length: int = MIN_SEQUENCE_LENGTH,
) -> bool:
    if not isinstance(sequence, np.ndarray):
        raise ValueError("Sequence must be a NumPy array.")

    if sequence.ndim != 2:
        raise ValueError(f"Sequence must be a 2D array, got {sequence.ndim}D.")

    if sequence.shape[0] < min_sequence_length:
        raise ValueError(
            f"Sequence is too short ({sequence.shape[0]} < {min_sequence_length})."
        )

    if sequence.shape[1] != expected_feature_dim:
        raise ValueError(
            f"Unexpected feature dimension ({sequence.shape[1]} != {expected_feature_dim})."
        )

    if not np.issubdtype(sequence.dtype, np.number):
        raise ValueError("Sequence must contain numeric values.")

    if not np.all(np.isfinite(sequence)):
        raise ValueError("Sequence contains NaN or Inf.")

    return True


# =====================================
# 2. Calculate Frame Motion
# =====================================

def calculate_frame_motion(sequence: np.ndarray) -> np.ndarray:
    validate_sequence(sequence, min_sequence_length=2)

    differences = np.diff(sequence.astype(np.float64), axis=0)
    motion = np.mean(np.abs(differences), axis=1)
    return motion


# =====================================
# 3. Trim Silence
# =====================================

def trim_silence(
    sequence: np.ndarray,
    motion_threshold: float = MOTION_THRESHOLD,
    min_sequence_length: int = MIN_SEQUENCE_LENGTH,
) -> np.ndarray:
    validate_sequence(sequence, min_sequence_length=min_sequence_length)

    if motion_threshold < 0:
        raise ValueError("Motion threshold cannot be negative.")

    motion = calculate_frame_motion(sequence)
    moving_indices = np.flatnonzero(motion > motion_threshold)

    if len(moving_indices) == 0:
        raise ValueError("No movement detected above motion threshold.")

    start_frame = int(moving_indices[0])
    end_frame = min(len(sequence), int(moving_indices[-1]) + 2)

    trimmed_sequence = sequence[start_frame:end_frame]

    if len(trimmed_sequence) < min_sequence_length:
        raise ValueError(
            f"Sequence is too short after trimming ({len(trimmed_sequence)} < {min_sequence_length})."
        )

    return trimmed_sequence.copy()


# =====================================
# 4. Temporal Resampling
# =====================================

def resample_sequence(
    sequence: np.ndarray,
    target_length: int = TARGET_SEQUENCE_LENGTH,
) -> np.ndarray:
    validate_sequence(sequence, min_sequence_length=2)

    if not isinstance(target_length, int) or target_length < 2:
        raise ValueError("Target length must be an integer >= 2.")

    original_length, feature_dim = sequence.shape

    old_positions = np.linspace(0.0, 1.0, original_length)
    new_positions = np.linspace(0.0, 1.0, target_length)

    result = np.empty((target_length, feature_dim), dtype=np.float32)

    for feature_index in range(feature_dim):
        result[:, feature_index] = np.interp(
            new_positions,
            old_positions,
            sequence[:, feature_index],
        )

    return result


# =====================================
# 5. Process Sequence (In-Memory / Real-Time Ready)
# =====================================

def process_sequence(
    sequence: np.ndarray,
    target_length: int = TARGET_SEQUENCE_LENGTH,
    motion_threshold: float = MOTION_THRESHOLD,
    min_sequence_length: int = MIN_SEQUENCE_LENGTH,
) -> np.ndarray:
    validate_sequence(sequence, min_sequence_length=min_sequence_length)

    trimmed_sequence = trim_silence(
        sequence,
        motion_threshold=motion_threshold,
        min_sequence_length=min_sequence_length,
    )

    processed_sequence = resample_sequence(
        trimmed_sequence,
        target_length=target_length,
    )

    expected_shape = (target_length, EXPECTED_FEATURE_DIM)
    if processed_sequence.shape != expected_shape:
        raise ValueError(f"Unexpected processed shape: {processed_sequence.shape}.")

    if not np.all(np.isfinite(processed_sequence)):
        raise ValueError("Invalid processed values (NaN/Inf).")

    return processed_sequence


# =====================================
# 6. Load, Save & Single-File Pipeline
# =====================================

def load_raw_sequence(file_path: str | Path) -> np.ndarray:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Raw sequence file not found: {file_path}")

    sequence = np.load(file_path, allow_pickle=False)
    validate_sequence(sequence)
    return sequence


def save_processed_sequence(
    sequence: np.ndarray,
    output_path: str | Path,
    metadata: dict | None = None,
) -> Path:
    validate_sequence(
        sequence,
        expected_feature_dim=EXPECTED_FEATURE_DIM,
        min_sequence_length=TARGET_SEQUENCE_LENGTH,
    )

    if sequence.shape[0] != TARGET_SEQUENCE_LENGTH:
        raise ValueError(f"Expected length {TARGET_SEQUENCE_LENGTH}, got {sequence.shape[0]}.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, sequence.astype(np.float32, copy=False))

    if metadata is not None:
        if not isinstance(metadata, dict) or not metadata.get("word") or not metadata.get("subject"):
            raise ValueError("Metadata must be a dict containing 'word' and 'subject'.")
        meta_path = output_path.with_suffix(".json")
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return output_path


def preprocess_file(
    input_path: str | Path,
    output_path: str | Path,
    metadata: dict | None = None,
    motion_threshold: float = MOTION_THRESHOLD,
) -> Path:
    raw_sequence = load_raw_sequence(input_path)
    processed_sequence = process_sequence(
        raw_sequence,
        motion_threshold=motion_threshold,
    )
    return save_processed_sequence(processed_sequence, output_path, metadata)


# =====================================
# 7. Batch Dataset Preprocessing
# =====================================

def preprocess_dataset(
    raw_root: str | Path = DEFAULT_RAW_ROOT,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    motion_threshold: float = MOTION_THRESHOLD,
) -> list[dict]:
    """
    تعالج كل ملفات .npy تحت data/words/raw/<word>/<subject>_<rep>.npy
    وتحفظ الناتج في data/words/processed/<word>/<subject>_<rep>.npy
    مع ملف manifest.json يجمع كل العينات الصالحة لمرحلة استخراج الخصائص (Step 3).
    """
    raw_root = Path(raw_root)
    processed_root = Path(processed_root)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    manifest: list[dict] = []

    for word_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        word = word_dir.name
        for raw_file in sorted(word_dir.glob("*.npy")):
            stem_parts = raw_file.stem.rsplit("_", 1)
            subject = stem_parts[0] if len(stem_parts) == 2 else raw_file.stem
            rep = stem_parts[1] if len(stem_parts) == 2 else "01"
            
            out_file = processed_root / word / raw_file.name
            meta = {
                "word": word,
                "subject": subject,
                "rep": rep,
                "source_file": str(raw_file.as_posix()),
                "processed_file": str(out_file.as_posix()),
                "shape": [TARGET_SEQUENCE_LENGTH, EXPECTED_FEATURE_DIM],
            }

            try:
                preprocess_file(
                    input_path=raw_file,
                    output_path=out_file,
                    metadata=meta,
                    motion_threshold=motion_threshold,
                )
                manifest.append(meta)
                print(f"[OK] {word}/{raw_file.name} -> (30, 65)")
            except ValueError as err:
                print(f"[SKIP] {word}/{raw_file.name}: {err}")

    processed_root.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone. Processed {len(manifest)} valid sequences -> {manifest_path}")
    return manifest


if __name__ == "__main__":
    preprocess_dataset()
