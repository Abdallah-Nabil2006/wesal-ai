import numpy as np
import pytest
from unittest.mock import MagicMock

from src.vision.sequence_extractor import SequenceExtractor


@pytest.fixture
def extractor():
    instance = SequenceExtractor()
    yield instance
    instance.close()


def create_hand_landmarks(value):
    """Create 21 mock landmarks with predictable coordinates."""
    landmarks = MagicMock()

    landmarks.landmark = [
        MagicMock(x=value, y=value + 0.1, z=value + 0.2)
        for _ in range(21)
    ]

    # Make the wrist the origin after normalization.
    landmarks.landmark[0].x = 0.0
    landmarks.landmark[0].y = 0.0
    landmarks.landmark[0].z = 0.0

    # Set a non-zero palm scale.
    landmarks.landmark[9].x = 1.0
    landmarks.landmark[9].y = 0.0
    landmarks.landmark[9].z = 0.0

    return landmarks


def create_handedness(label):
    handedness = MagicMock()
    handedness.classification = [MagicMock(label=label)]
    return handedness


def create_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_no_hands(extractor):
    extractor.hands.process = MagicMock(
        return_value=MagicMock(
            multi_hand_landmarks=None,
            multi_handedness=None,
        )
    )

    features = extractor.extract(create_frame())

    assert features.shape == (126,)
    assert features.dtype == np.float32
    assert np.all(features == 0)


def test_left_hand_only(extractor):
    left_hand = create_hand_landmarks(0.2)

    extractor.hands.process = MagicMock(
        return_value=MagicMock(
            multi_hand_landmarks=[left_hand],
            multi_handedness=[create_handedness("Left")],
        )
    )

    features = extractor.extract(create_frame())

    assert features.shape == (126,)
    assert np.any(features[:63] != 0)
    assert np.all(features[63:] == 0)


def test_right_hand_only(extractor):
    right_hand = create_hand_landmarks(0.3)

    extractor.hands.process = MagicMock(
        return_value=MagicMock(
            multi_hand_landmarks=[right_hand],
            multi_handedness=[create_handedness("Right")],
        )
    )

    features = extractor.extract(create_frame())

    assert np.all(features[:63] == 0)
    assert np.any(features[63:] != 0)


def test_both_hands(extractor):
    left_hand = create_hand_landmarks(0.2)
    right_hand = create_hand_landmarks(0.3)

    # MediaPipe returns the right hand first.
    extractor.hands.process = MagicMock(
        return_value=MagicMock(
            multi_hand_landmarks=[right_hand, left_hand],
            multi_handedness=[
                create_handedness("Right"),
                create_handedness("Left"),
            ],
        )
    )

    features = extractor.extract(create_frame())

    assert np.any(features[:63] != 0)
    assert np.any(features[63:] != 0)

    # The left hand must always occupy the first 63 values.
    expected_left = np.array(
        [[lm.x, lm.y, lm.z] for lm in left_hand.landmark],
        dtype=np.float32,
    )
    expected_left -= expected_left[0]
    expected_left /= np.linalg.norm(expected_left[9])

    np.testing.assert_allclose(
        features[:63],
        expected_left.flatten(),
    )


def test_output_contains_only_finite_values(extractor):
    left_hand = create_hand_landmarks(0.2)

    extractor.hands.process = MagicMock(
        return_value=MagicMock(
            multi_hand_landmarks=[left_hand],
            multi_handedness=[create_handedness("Left")],
        )
    )

    features = extractor.extract(create_frame())

    assert np.isfinite(features).all()
def test_invalid_input_type(extractor):
    with pytest.raises(TypeError):
        extractor.extract("invalid frame")


def test_invalid_frame_shape(extractor):
    invalid_frame = np.zeros((480, 640), dtype=np.uint8)

    with pytest.raises(ValueError):
        extractor.extract(invalid_frame)


def test_zero_palm_size(extractor):
    hand = create_hand_landmarks(0.2)

    # Make all landmarks identical to the wrist.
    for landmark in hand.landmark:
        landmark.x = 0.0
        landmark.y = 0.0
        landmark.z = 0.0

    extractor.hands.process = MagicMock(
        return_value=MagicMock(
            multi_hand_landmarks=[hand],
            multi_handedness=[create_handedness("Left")],
        )
    )

    features = extractor.extract(create_frame())

    assert np.all(features == 0)
    assert np.isfinite(features).all()

