from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.config import WORD_FEATURE_DIM, WORD_SEQ_LEN, WORD_TO_ARABIC
from src.engine import WesalEngine, WordWindowTracker, _build_word_frame_features
from src.models.word_classifier import WordSignClassifier
from src.ui import arabic_text, opencv_app
from src.ui.opencv_renderer import STAGE_START, WINDOW_NAME


class WordModel:
    classes_ = ("salam", "thank_you", "good_morning")

    def __init__(self, probabilities=(0.8, 0.15, 0.05)):
        self.probabilities = probabilities
        self.batches = []

    def predict_proba(self, batch):
        self.batches.append(batch)
        return [self.probabilities]


def vector(value):
    return np.full(WORD_FEATURE_DIM, value, dtype=np.float32)


def sign(tracker, model, fps, start=0.0):
    # Same motion per second at each frame rate, followed by a pause.
    motion_frames = int(fps * 0.6)
    for index in range(motion_frames):
        result = tracker.push_and_maybe_predict(vector(start + 0.18 * index / fps), model)
        assert not result[-1]

    end = vector(start + 0.18 * (motion_frames - 1) / fps)
    for index in range(1, fps + 1):
        result = tracker.push_and_maybe_predict(end, model)
        if model.batches:
            return index, result
    pytest.fail("No inference after sign and pause")


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_word_timing_at_different_fps(fps):
    tracker = WordWindowTracker()
    tracker.set_fps(fps)
    model = WordModel()

    for _ in range(int(0.4 * fps) - 1):
        tracker.push_and_maybe_predict(vector(0), model)
    assert tracker.status_note.startswith("BUFFERING")
    tracker.push_and_maybe_predict(vector(0), model)
    assert tracker.status_note == "LOW MOTION"
    tracker.reset()

    assert tracker.window_frames == fps * 3
    paused_frames, result = sign(tracker, model, fps)
    assert paused_frames == fps // 3
    assert result[-1]
    assert model.batches[0].shape == (1, WORD_SEQ_LEN, WORD_FEATURE_DIM)

    # At 15 FPS, half a second rounds up to the next captured frame.
    cooldown_frames = (fps + 1) // 2
    for _ in range(cooldown_frames):
        tracker.push_and_maybe_predict(vector(0), model)
        assert tracker.status_note == "COOLDOWN"
    tracker.push_and_maybe_predict(vector(0), model)
    assert tracker.status_note.startswith("BUFFERING")


@pytest.mark.parametrize("fps", [15, 60])
def test_long_hand_gap_drops_old_window(fps):
    tracker = WordWindowTracker()
    tracker.set_fps(fps)
    model = WordModel()
    tracker.push_and_maybe_predict(vector(-1), model)
    for _ in range(int(fps * 0.4)):
        tracker.push_and_maybe_predict(None, model)
    assert len(tracker._buffer) == 1
    tracker.push_and_maybe_predict(None, model)
    assert not tracker._buffer

    _, result = sign(tracker, model, fps, start=0.5)
    assert result[1] == WORD_TO_ARABIC["salam"]
    assert model.batches[0].min() >= 0.5


@pytest.mark.parametrize(
    "probabilities,margin,accepted",
    [((0.47, 0.43, 0.10), 0.12, False),
     ((0.47, 0.43, 0.10), 0.03, True),
     ((0.50, 0.38, 0.12), 0.12, True)],
)
def test_top_two_margin(probabilities, margin, accepted):
    tracker = WordWindowTracker(confidence_margin=margin)
    _, result = sign(tracker, WordModel(probabilities), 30)
    assert result[-1] is accepted
    assert result[0] == ("salam" if accepted else "")


def test_word_feature_lengths_are_strict():
    assert _build_word_frame_features(np.zeros(WORD_FEATURE_DIM + 1)) is None
    assert _build_word_frame_features(np.zeros(WORD_FEATURE_DIM - 1)) is None
    assert _build_word_frame_features(vector(0)).shape == (WORD_FEATURE_DIM,)


def test_saved_word_pipeline_loads_with_one_worker(tmp_path):
    path = tmp_path / "words.pkl"
    WordSignClassifier(n_estimators=1, n_jobs=2).save(path)
    engine = WesalEngine(words_model_path=path, clf=None, extractor=None, tts=None, stt=None)
    assert isinstance(engine.words_estimator, WordSignClassifier)
    assert engine.words_estimator.model.named_steps["clf"].n_jobs == 1
    assert WordSignClassifier.load(path).model.named_steps["clf"].n_jobs == 2


@pytest.mark.parametrize("mode", ["letters", "words"])
def test_inactive_frames_do_not_run_inference_or_mutate_text(mode):
    extractor, letters_model, words_model, tracker = Mock(), Mock(), Mock(), Mock()
    engine = WesalEngine(
        extractor=extractor, clf=letters_model, words_estimator=words_model,
        word_tracker=tracker, stt=None, tts=None,
    )
    engine.state.set_mode(mode)
    for _ in range(12):
        snap = engine.process_frame(None, active=False)
        assert snap.mode == mode
        assert snap.arabic_text == snap.prediction == ""
    assert engine.state.get_sign_text() == engine.dedup.get_text() == ""
    assert not (extractor.mock_calls or letters_model.mock_calls or words_model.mock_calls)
    assert not tracker.mock_calls


def test_backspace_allows_next_completed_word_to_be_spoken():
    extractor = SimpleNamespace(extract_normalized=lambda _: None)
    tts = Mock(auto_speak=True, is_speaking=lambda: False)
    engine = WesalEngine(extractor=extractor, clf=None, words_estimator=None, tts=tts, stt=None)
    engine.dedup.text = "أ ب "
    engine.process_frame(None)
    assert engine.handle_action("backspace") == "أ ب"
    assert engine.handle_action("backspace") == "أ "
    assert engine._spoken_word_count == 1

    engine.dedup.text = "أ ج "
    assert engine.process_frame(None).spoken_unit == "ج"
    tts.speak_latest.assert_called_with("ج")


@pytest.mark.parametrize(
    "camera_index,mirror,flipped", [(0, None, True), (1, None, False), (0, False, False), (1, True, True)],
)
def test_window_close_at_start_releases_camera(monkeypatch, camera_index, mirror, flipped):
    ui = opencv_app
    extractor = Mock()
    raw_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    mirrored_frame = np.ones_like(raw_frame)
    camera = Mock(**{
        "get.return_value": 60.0,
        "isOpened.return_value": True,
        "read.return_value": (True, raw_frame),
    })
    flip = Mock(return_value=mirrored_frame)
    visible = Mock(return_value=0)
    compose = Mock(return_value=raw_frame)
    destroy = Mock()
    for name, stub in dict(VideoCapture=lambda _: camera, imshow=Mock(), waitKey=lambda _: ord(" "),
                           getWindowProperty=visible, destroyAllWindows=destroy, flip=flip).items():
        monkeypatch.setattr(ui.cv2, name, stub)
    monkeypatch.setattr(ui, "_create_app_window", Mock())
    monkeypatch.setattr(ui, "_compose_display", compose)

    ui.run_realtime(
        words_model_path="", camera_index=camera_index, mirror=mirror,
        check_readiness_fn=lambda **_: SimpleNamespace(model_ready=True, hand_landmarker_ready=True),
        print_readiness_fn=Mock(), classifier_cls=Mock(), extractor_cls=lambda **_: extractor,
        tts_cls=lambda **_: None, stt_cls=lambda **_: None,
    )

    assert flip.called is flipped
    assert compose.call_args.args[0] is (mirrored_frame if flipped else raw_frame)
    assert compose.call_args.kwargs["stage"] == STAGE_START
    camera.get.assert_called_once_with(ui.cv2.CAP_PROP_FPS)
    camera.read.assert_called_once()
    visible.assert_called_once_with(WINDOW_NAME, ui.cv2.WND_PROP_VISIBLE)
    extractor.extract_normalized.assert_not_called()
    camera.release.assert_called_once()
    destroy.assert_called_once()


def test_arabic_rendering_has_fallback_without_optional_packages(monkeypatch):
    monkeypatch.setattr(arabic_text, "_ARABIC_RENDERING_AVAILABLE", False)
    monkeypatch.setattr(arabic_text, "Image", None)
    text = "مرحبا يا صديقي"
    frame = np.zeros((100, 300, 3), dtype=np.uint8)
    assert arabic_text._draw_arabic_paragraph(frame, text, 0, 0, 300, 100) is False
    assert arabic_text._wrap_arabic_lines(text, 300, 30, 3) == (text,)
    assert not frame.any()
