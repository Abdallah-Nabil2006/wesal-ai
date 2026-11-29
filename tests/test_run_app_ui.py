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
        (app_mod.WINDOW_NAME, 960, 720),
    ]


def test_letterbox_preserves_camera_aspect_ratio(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    # نستخدم قيمة غير الصفر (255) عشان نتأكد إن الأشرطة السوداء في مكانها الصح فعلاً
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(
        app_mod.cv2,
        "getWindowImageRect",
        lambda name: (0, 0, 1920, 1080),
    )

    result = app_mod._letterbox_for_window(frame)

    assert result.shape == (1080, 1920, 3)
    # 4:3 داخل 16:9 => أشرطة سوداء يمين وشمال بعرض 240 بيكسل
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
        hand_status="NO HAND",
        prediction="",
        confidence=0.0,
        text_sequence="",
        arabic_text="",
        tts_active=False,
        stt_active=False,
        has_stt_text=False,
        stt_has_error=False,
    )

    assert "TEXT: --" in rendered_text
    assert not any("FALLBACK" in text for text in rendered_text)


def test_realtime_overlay_uses_fallback_when_arabic_rendering_unavailable(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    rendered_text = []
    monkeypatch.setattr(app_mod, "_ARABIC_RENDERING_AVAILABLE", False)
    monkeypatch.setattr(
        app_mod.cv2,
        "putText",
        lambda frame, text, *args, **kwargs: rendered_text.append(text) or frame,
    )

    app_mod._draw_realtime_overlay(
        np.zeros((480, 640, 3), dtype=np.uint8),
        hand_status="HAND DETECTED",
        prediction="alef",
        confidence=0.90,
        text_sequence="alef baa",
        arabic_text="اب",
        tts_active=True,
        stt_active=False,
        has_stt_text=False,
        stt_has_error=False,
    )

    assert any("TEXT (FALLBACK): alef baa" in text for text in rendered_text)
