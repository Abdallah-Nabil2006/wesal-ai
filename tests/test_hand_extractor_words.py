import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.vision.hand_extractor import (
    EXPECTED_FEATURE_DIM,
    NUM_HAND_LANDMARKS,
    WORD_FEATURE_DIM,
    HandExtractor,
)

collect_mod = importlib.import_module("4_collect_words")


def _make_fake_landmarks(wrist_x: float = 0.42, wrist_y: float = 0.68):
    landmarks = []
    for i in range(NUM_HAND_LANDMARKS):
        landmarks.append(
            SimpleNamespace(
                x=wrist_x + i * 0.01,
                y=wrist_y + i * 0.005,
                z=i * 0.002,
            )
        )
    return landmarks


def test_extract_word_frame_shape_dtype_and_wrist_coords(monkeypatch):
    extractor = HandExtractor.__new__(HandExtractor)
    extractor.static_mode = False
    extractor.align_rotation = False
    extractor.use_legacy = True
    extractor._closed = False
    extractor._last_timestamp_ms = -1

    fake_lms = _make_fake_landmarks(wrist_x=0.35, wrist_y=0.72)
    monkeypatch.setattr(extractor, "_detect_raw_landmarks", lambda frame: fake_lms)

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    word_vec = extractor.extract_word_frame(dummy_frame)
    expected_shape_vec = HandExtractor.normalize_landmarks(fake_lms, align_rotation=False)

    assert word_vec is not None
    assert word_vec.dtype == np.float32
    assert word_vec.shape == (65,)
    assert WORD_FEATURE_DIM == 65
    assert EXPECTED_FEATURE_DIM == 63

    np.testing.assert_allclose(word_vec[:63], expected_shape_vec)
    assert np.isclose(word_vec[63], 0.35)
    assert np.isclose(word_vec[64], 0.72)
    assert 0.0 <= word_vec[63] <= 1.0
    assert 0.0 <= word_vec[64] <= 1.0


def test_extract_word_frame_clamps_wrist_and_handles_missing_hand(monkeypatch):
    extractor = HandExtractor.__new__(HandExtractor)
    extractor.static_mode = False
    extractor.align_rotation = False
    extractor.use_legacy = True
    extractor._closed = False
    extractor._last_timestamp_ms = -1

    monkeypatch.setattr(extractor, "_detect_raw_landmarks", lambda frame: None)
    assert extractor.extract_word_frame(np.zeros((100, 100, 3), dtype=np.uint8)) is None

    out_of_bounds_lms = _make_fake_landmarks(wrist_x=-0.15, wrist_y=1.25)
    monkeypatch.setattr(extractor, "_detect_raw_landmarks", lambda frame: out_of_bounds_lms)
    vec = extractor.extract_word_frame(np.zeros((100, 100, 3), dtype=np.uint8))
    assert vec is not None
    assert vec.shape == (65,)
    assert vec[63] == 0.0
    assert vec[64] == 1.0


def test_collector_validates_official_words_and_saves_t_by_65(tmp_path: Path):
    assert len(collect_mod.OFFICIAL_WORDS) == 11
    assert collect_mod.parse_official_words("salam, thank_you") == ["salam", "thank_you"]

    with pytest.raises(ValueError):
        collect_mod.parse_official_words("not_in_list")

    short_frames = [np.zeros((65,), dtype=np.float32) for _ in range(9)]
    assert collect_mod.validate_word_sequence(short_frames) is None

    nan_frames = [np.zeros((65,), dtype=np.float32) for _ in range(12)]
    nan_frames[4][64] = np.nan
    assert collect_mod.validate_word_sequence(nan_frames) is None

    valid_frames = [
        np.full((65,), fill_value=float(i) * 0.01, dtype=np.float32) for i in range(12)
    ]
    seq = collect_mod.validate_word_sequence(valid_frames)
    assert seq is not None and seq.shape == (12, 65)

    out_path = collect_mod.save_word_repetition(
        sequence=seq,
        output_root=tmp_path,
        word="salam",
        subject_id="mohamed",
        rep_index=1,
    )
    assert out_path == tmp_path / "salam" / "mohamed_01.npy"
    loaded = np.load(out_path)
    assert loaded.shape == (12, 65)
    assert loaded.dtype == np.float32


def test_collector_controls_autostop_and_delete_redo(tmp_path: Path, monkeypatch):
    timestamps = iter([float(i) * 0.4 for i in range(500)])
    monkeypatch.setattr(collect_mod.time, "monotonic", lambda: next(timestamps))

    keys: list[int] = []
    keys.extend([ord(" ")] + [255] * 9)
    keys.append(ord("d"))
    for _ in range(8):
        keys.extend([ord(" ")] + [255] * 9)
    keys_iter = iter(keys)

    class _FakeExtractor:
        def __init__(self, **kwargs):
            self.step = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def extract_word_frame(self, frame):
            self.step += 1
            return np.full((65,), fill_value=float(self.step), dtype=np.float32)

    class _FakeCapture:
        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(collect_mod, "HandExtractor", _FakeExtractor)
    monkeypatch.setattr(collect_mod.cv2, "VideoCapture", lambda idx: _FakeCapture())
    monkeypatch.setattr(collect_mod.cv2, "flip", lambda frame, code: frame)
    monkeypatch.setattr(collect_mod.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(collect_mod.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(collect_mod.cv2, "waitKey", lambda delay: next(keys_iter, ord("q")))

    saved = collect_mod.collect_words(
        words=["salam"],
        subject_id="mohamed",
        reps_per_word=8,
        output_root=tmp_path,
    )

    assert len(saved) == 8
    for idx, p in enumerate(saved, start=1):
        assert p == tmp_path / "salam" / f"mohamed_{idx:02d}.npy"
        arr = np.load(p)
        assert arr.shape == (10, 65)
        assert arr.dtype == np.float32