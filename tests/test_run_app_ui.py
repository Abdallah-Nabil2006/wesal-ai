import importlib

import numpy as np
import pytest


@pytest.mark.parametrize("width,height", [(320, 240), (640, 480), (1280, 720)])
def test_realtime_overlay_fits_common_resolutions_and_uses_ascii(
    width, height, monkeypatch
):
    app_mod = importlib.import_module("3_run_app")
    rendered_text = []

    def capture_text(frame, text, *args, **kwargs):
        rendered_text.append(text)
        return frame

    monkeypatch.setattr(app_mod.cv2, "putText", capture_text)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    sequence = " ".join(["alef", "baa", "taa"] * 20)

    app_mod._draw_realtime_overlay(
        frame,
        hand_status="HAND DETECTED",
        prediction="alef",
        confidence=0.87,
        text_sequence=sequence,
        arabic_text="أ ب ت",
        tts_active=True,
        stt_active=False,
        has_stt_text=False,
        stt_has_error=False,
    )

    assert rendered_text
    assert all(text.isascii() for text in rendered_text)
    assert any("CONFIDENCE: 87%" in text for text in rendered_text)
    assert any("Q: QUIT" in text for text in rendered_text)
    assert not any("FULLSCREEN" in text for text in rendered_text)
    assert np.any(frame)


def test_realtime_overlay_distinguishes_uncertain_and_no_hand_states(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    rendered_text = []
    monkeypatch.setattr(
        app_mod.cv2,
        "putText",
        lambda frame, text, *args, **kwargs: rendered_text.append(text) or frame,
    )

    for status, prediction, confidence in (
        ("UNCERTAIN", "baa", 0.42),
        ("NO HAND", "", 0.0),
    ):
        app_mod._draw_realtime_overlay(
            np.zeros((480, 640, 3), dtype=np.uint8),
            hand_status=status,
            prediction=prediction,
            confidence=confidence,
            text_sequence="",
            arabic_text="",
            tts_active=False,
            stt_active=False,
            has_stt_text=False,
            stt_has_error=False,
        )

    assert "UNCERTAIN" in rendered_text
    assert "NO HAND" in rendered_text


def test_app_window_is_resizable_and_keeps_aspect_ratio(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    calls = []
    monkeypatch.setattr(
        app_mod.cv2, "namedWindow", lambda name, flags: calls.append((name, flags))
    )
    monkeypatch.setattr(
        app_mod.cv2,
        "resizeWindow",
        lambda name, width, height: calls.append((name, width, height)),
    )

    app_mod._create_app_window()

    assert calls == [
        (
            app_mod.WINDOW_NAME,
            app_mod.cv2.WINDOW_NORMAL,
        ),
        (app_mod.WINDOW_NAME, *app_mod._default_window_size()),
    ]


def test_letterbox_preserves_camera_aspect_ratio(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(
        app_mod.cv2,
        "getWindowImageRect",
        lambda name: (0, 0, 1920, 1080),
    )

    result = app_mod._letterbox_for_window(frame)

    assert result.shape == (1080, 1920, 3)
    assert np.all(result[:, :240] == 0)
    assert np.all(result[:, 1680:] == 0)
    assert np.all(result[:, 240:1680] == 255)


def test_realtime_overlay_empty_arabic_text_does_not_show_fallback(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    rendered_text = []
    monkeypatch.setattr(
        app_mod.cv2,
        "putText",
        lambda frame, text, *args, **kwargs: rendered_text.append(text) or frame,
    )

    app_mod._draw_realtime_overlay(
        np.zeros((480, 640, 3), dtype=np.uint8),
        hand_status="HAND DETECTED",
        prediction="alef",
        confidence=0.9,
        text_sequence="alef",
        arabic_text="",
        tts_active=True,
        stt_active=False,
        has_stt_text=False,
        stt_has_error=False,
    )

    assert "TEXT: --" in rendered_text
    assert not any(text.startswith("TEXT (FALLBACK):") for text in rendered_text)


def test_mode_switch_and_words_window_prediction():
    app_mod = importlib.import_module("3_run_app")
    state = app_mod.AppState()
    assert state.get_mode() == "letters"

    state.set_mode("words")
    assert state.get_mode() == "words"

    class _DummyWordModel:
        classes_ = np.array(["salam", "fever"])

        def predict_proba(self, batch):
            assert batch.shape == (1, app_mod.WORD_SEQ_LEN, app_mod.WORD_FEATURE_DIM)
            return np.array([[0.92, 0.08]], dtype=np.float32)

    tracker = app_mod.WordWindowTracker(
        seq_len=app_mod.WORD_SEQ_LEN,
        feature_dim=app_mod.WORD_FEATURE_DIM,
        stride=1,
        motion_threshold=0.0,
    )
    triggered_any = False
    for idx in range(app_mod.WORD_SEQ_LEN + 1):
        feat = np.full(app_mod.WORD_FEATURE_DIM, idx * 0.05, dtype=np.float32)
        label, arabic_word, conf, triggered = tracker.push_and_maybe_predict(
            feat, _DummyWordModel()
        )
        if triggered:
            triggered_any = True
            assert label == "salam"
            assert arabic_word == "سلام"
            assert conf > 0.9


def test_missing_words_model_is_handled_gracefully(tmp_path):
    app_mod = importlib.import_module("3_run_app")
    missing_path = str(tmp_path / "does_not_exist.pkl")
    assert app_mod._load_words_artifact(missing_path) is None