from pathlib import Path
import json

import numpy as np


# =====================================
# Configuration
# =====================================

TARGET_SEQUENCE_LENGTH = 30
MIN_SEQUENCE_LENGTH = 10
EXPECTED_FEATURE_DIM = 65
MOTION_THRESHOLD = 1e-4


# =====================================
# 1. Validate Sequence
# =====================================

def validate_sequence(
    sequence,
    expected_feature_dim=EXPECTED_FEATURE_DIM,
    min_sequence_length=MIN_SEQUENCE_LENGTH,
):

    if not isinstance(sequence, np.ndarray):
        raise ValueError("Sequence must be a NumPy array.")

    if sequence.ndim != 2:
        raise ValueError("Sequence must be a 2D array.")

    if sequence.shape[0] < min_sequence_length:
        raise ValueError("Sequence is too short.")

    if sequence.shape[1] != expected_feature_dim:
        raise ValueError("Unexpected feature dimension.")

    if not np.issubdtype(sequence.dtype, np.number):
        raise ValueError("Sequence must contain numeric values.")

    if not np.all(np.isfinite(sequence)):
        raise ValueError("Sequence contains NaN or Inf.")

    return True


# =====================================
# 2. Calculate Frame Motion
# =====================================

def calculate_frame_motion(sequence):

    if not isinstance(sequence, np.ndarray):
        raise ValueError("Sequence must be a NumPy array.")

    if sequence.ndim != 2:
        raise ValueError("Sequence must be a 2D array.")

    if not np.issubdtype(sequence.dtype, np.number):
        raise ValueError("Sequence must contain numeric values.")

    if not np.all(np.isfinite(sequence)):
        raise ValueError("Sequence contains invalid values.")

    if len(sequence) < 2:
        raise ValueError("At least two frames are required.")

    differences = np.diff(
        sequence.astype(np.float64),
        axis=0
    )

    motion = np.mean(
        np.abs(differences),
        axis=1
    )

    return motion


# =====================================
# 3. Trim Silence
# =====================================

def trim_silence(
    sequence,
    motion_threshold=MOTION_THRESHOLD,
    min_sequence_length=MIN_SEQUENCE_LENGTH,
):

    validate_sequence(sequence)

    if motion_threshold < 0:
        raise ValueError("Motion threshold cannot be negative.")

    motion = calculate_frame_motion(sequence)

    moving_indices = np.flatnonzero(
        motion > motion_threshold
    )

    if len(moving_indices) == 0:
        raise ValueError("No movement detected.")

    start_frame = int(moving_indices[0])

    end_frame = int(moving_indices[-1]) + 2

    trimmed_sequence = sequence[
        start_frame:end_frame
    ]

    if len(trimmed_sequence) < min_sequence_length:
        raise ValueError("Sequence is too short after trimming.")

    return trimmed_sequence.copy()


# =====================================
# 4. Temporal Resampling
# =====================================

def resample_sequence(
    sequence,
    target_length=TARGET_SEQUENCE_LENGTH,
):

    validate_sequence(
        sequence,
        min_sequence_length=2
    )

    if not isinstance(target_length, int) or target_length < 2:
        raise ValueError("Target length must be an integer >= 2.")

    original_length, feature_dim = sequence.shape

    old_positions = np.linspace(
        0,
        1,
        original_length
    )

    new_positions = np.linspace(
        0,
        1,
        target_length
    )

    result = np.empty(
        (target_length, feature_dim),
        dtype=np.float32
    )

    for feature_index in range(feature_dim):

        result[:, feature_index] = np.interp(
            new_positions,
            old_positions,
            sequence[:, feature_index]
        )

    return result


# =====================================
# 5. Process Sequence
# =====================================

def process_sequence(sequence):

    validate_sequence(sequence)

    trimmed_sequence = trim_silence(sequence)

    processed_sequence = resample_sequence(
        trimmed_sequence,
        TARGET_SEQUENCE_LENGTH
    )

    expected_shape = (
        TARGET_SEQUENCE_LENGTH,
        EXPECTED_FEATURE_DIM
    )

    if processed_sequence.shape != expected_shape:
        raise ValueError("Unexpected processed shape.")

    if not np.all(np.isfinite(processed_sequence)):
        raise ValueError("Invalid processed values.")

    return processed_sequence


# =====================================
# 6. Save Processed Sequence
# =====================================

def save_processed_sequence(
    sequence,
    output_path,
    metadata
):

    if not isinstance(sequence, np.ndarray):
        raise ValueError("Sequence must be a NumPy array.")

    expected_shape = (
        TARGET_SEQUENCE_LENGTH,
        EXPECTED_FEATURE_DIM
    )

    if sequence.shape != expected_shape:
        raise ValueError("Expected shape (30, 65).")

    if not np.all(np.isfinite(sequence)):
        raise ValueError("Sequence contains invalid values.")

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary.")

    if not metadata.get("word") or not metadata.get("person"):
        raise ValueError("Word and person are required.")

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_path,
        sequence=sequence.astype(np.float32),
        metadata=json.dumps(
            metadata,
            ensure_ascii=False
        )
    )

    return output_path


# =====================================
# 7. Load Raw Sequence
# =====================================

def load_raw_sequence(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    sequence = np.load(
        file_path,
        allow_pickle=False
    )

    validate_sequence(sequence)

    return sequence


# =====================================
# 8. Preprocess File
# =====================================

def preprocess_file(
    input_path,
    output_path,
    metadata
):

    raw_sequence = load_raw_sequence(input_path)

    processed_sequence = process_sequence(raw_sequence)

    return save_processed_sequence(
        processed_sequence,
        output_path,
        metadata
    )
