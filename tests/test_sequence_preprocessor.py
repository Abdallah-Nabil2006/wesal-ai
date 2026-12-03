import numpy as np
import pytest

from src.vision.sequence_preprocessor import (
    validate_sequence,
    calculate_frame_motion,
    trim_silence,
    resample_sequence,
    process_sequence,
    save_processed_sequence,
    EXPECTED_FEATURE_DIM,
    TARGET_SEQUENCE_LENGTH,
)


def create_sample_sequence():

    sequence = np.zeros(
        (50, EXPECTED_FEATURE_DIM),
        dtype=np.float32
    )

    sequence[10:40, :] = np.random.default_rng(42).uniform(
        0.1,
        1.0,
        size=(30, EXPECTED_FEATURE_DIM)
    )

    return sequence


def test_validate_sequence():

    sequence = create_sample_sequence()

    assert validate_sequence(sequence) is True


def test_reject_wrong_dimensions():

    sequence = np.zeros((50, 60))

    with pytest.raises(ValueError):
        validate_sequence(sequence)


def test_reject_nan_values():

    sequence = create_sample_sequence()

    sequence[0, 0] = np.nan

    with pytest.raises(ValueError):
        validate_sequence(sequence)


def test_reject_short_sequence():

    sequence = np.zeros(
        (5, EXPECTED_FEATURE_DIM)
    )

    with pytest.raises(ValueError):
        validate_sequence(sequence)


def test_calculate_frame_motion():

    sequence = create_sample_sequence()

    motion = calculate_frame_motion(sequence)

    assert motion.shape == (49,)

    assert np.all(np.isfinite(motion))


def test_trim_silence():

    sequence = create_sample_sequence()

    result = trim_silence(sequence)

    assert result.shape[0] >= 10

    assert result.shape[1] == EXPECTED_FEATURE_DIM


def test_reject_sequence_without_motion():

    sequence = np.zeros(
        (50, EXPECTED_FEATURE_DIM),
        dtype=np.float32
    )

    with pytest.raises(ValueError):
        trim_silence(sequence)


def test_resample_sequence():

    sequence = np.random.default_rng(42).random(
        (40, EXPECTED_FEATURE_DIM)
    ).astype(np.float32)

    result = resample_sequence(sequence)

    assert result.shape == (30, EXPECTED_FEATURE_DIM)


def test_process_sequence():

    sequence = create_sample_sequence()

    result = process_sequence(sequence)

    assert result.shape == (
        TARGET_SEQUENCE_LENGTH,
        EXPECTED_FEATURE_DIM
    )

    assert np.all(np.isfinite(result))


def test_save_processed_sequence(tmp_path):

    sequence = np.random.default_rng(42).random(
        (30, EXPECTED_FEATURE_DIM)
    ).astype(np.float32)

    metadata = {
        "word": "salam",
        "person": "person_01"
    }

    output_path = tmp_path / "test_sample.npz"

    result = save_processed_sequence(
        sequence,
        output_path,
        metadata
    )

    assert result.exists()

    with np.load(result, allow_pickle=False) as data:

        assert data["sequence"].shape == (30, 65)

        assert np.all(np.isfinite(data["sequence"]))


def test_reject_inf_values():

    sequence = create_sample_sequence()

    sequence[0, 0] = np.inf

    with pytest.raises(ValueError):
        validate_sequence(sequence)
