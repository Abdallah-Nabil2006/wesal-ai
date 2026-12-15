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
        text_sequence=sequence,
        arabic_text="أ ب ت",
    )

    assert rendered_text
    assert all(text.isascii() for text in rendered_text)
    assert any(text == "SPACE" for text in rendered_text)
    assert any("Speak the sentence" in text for text in rendered_text)
    assert not any("CONFIDENCE" in text for text in rendered_text)
    assert np.any(frame)


def test_realtime_overlay_distinguishes_uncertain_and_no_hand_states(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    rendered_text = []
    monkeypatch.setattr(
        app_mod.cv2,
        "putText",
        lambda frame, text, *args, **kwargs: rendered_text.append(text) or frame,
    )

    for status, prediction in (
        ("UNCERTAIN", "baa"),
        ("NO HAND", ""),
    ):
        app_mod._draw_realtime_overlay(
            np.zeros((480, 640, 3), dtype=np.uint8),
            hand_status=status,
            prediction=prediction,
            text_sequence="",
            arabic_text="",
        )

    assert "UNCERTAIN" in rendered_text
    assert "NO HAND" in rendered_text


def test_app_window_opens_fullscreen_with_a_windowed_fallback(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    calls = []
    monkeypatch.setattr(
        app_mod.cv2,
        "namedWindow",
        lambda name, flags: calls.append(("namedWindow", name, flags)),
    )
    monkeypatch.setattr(
        app_mod.cv2,
        "resizeWindow",
        lambda name, width, height: calls.append(("resizeWindow", name, width, height)),
    )
    monkeypatch.setattr(
        app_mod.cv2,
        "setWindowProperty",
        lambda name, prop, value: calls.append(("setWindowProperty", name, prop, value)),
    )

    app_mod._create_app_window()

    assert calls == [
        ("namedWindow", app_mod.WINDOW_NAME, app_mod.cv2.WINDOW_NORMAL),
        ("resizeWindow", app_mod.WINDOW_NAME, *app_mod._default_window_size()),
        (
            "setWindowProperty",
            app_mod.WINDOW_NAME,
            app_mod.cv2.WND_PROP_FULLSCREEN,
            app_mod.cv2.WINDOW_FULLSCREEN,
        ),
    ]


@pytest.mark.parametrize(
    "width,height,expected",
    [
        (1280, 720, 1.0),
        (1366, 768, 1.0667),
        (1920, 1080, 1.35),
        (2560, 1440, 1.35),
        (1024, 600, 0.8),
    ],
)
def test_ui_scale_adapts_with_the_window_then_stops_growing(width, height, expected):
    app_mod = importlib.import_module("3_run_app")
    assert app_mod._ui_scale(width, height) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    "width,height", [(1920, 1080), (1366, 768), (1280, 720), (2560, 1440)]
)
def test_camera_pane_matches_the_feed_aspect_and_leaves_no_dead_space(width, height):
    app_mod = importlib.import_module("3_run_app")
    camera_frame = np.full((480, 640, 3), 255, dtype=np.uint8)

    canvas = app_mod._compose_display(
        camera_frame,
        display_size=(width, height),
        stage=app_mod.STAGE_LIVE,
        hand_status="HAND DETECTED",
        prediction="baa",
        text_sequence="baa",
        arabic_text="مرحبا",
    )

    panel_left, panel_right = app_mod._panel_bounds(width, height, 640 / 480)
    assert panel_left == round(height * 4 / 3)
    assert panel_right - panel_left >= round(width * app_mod.MIN_PANEL_WIDTH_RATIO)
    assert np.all(canvas[:, :panel_left] == 255)


@pytest.mark.parametrize(
    "width,height", [(1920, 1080), (1366, 768), (1280, 720), (2560, 1440)]
)
def test_camera_pane_stays_clearly_larger_than_the_panel(width, height):
    app_mod = importlib.import_module("3_run_app")
    panel_left, panel_right = app_mod._panel_bounds(width, height, 4 / 3)
    camera_width = panel_left
    panel_width = panel_right - panel_left

    assert camera_width >= panel_width * 2.5


def test_wide_camera_feed_is_shown_whole_instead_of_cropped(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    # إطار 16:9 بإطار أحمر رفيع حول الحواف: لو انقصّ طرفه اختفى الأحمر
    camera_frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
    camera_frame[:4, :] = (0, 0, 255)
    camera_frame[-4:, :] = (0, 0, 255)
    camera_frame[:, :4] = (0, 0, 255)
    camera_frame[:, -4:] = (0, 0, 255)

    canvas = app_mod._compose_display(
        camera_frame,
        display_size=(1920, 1080),
        stage=app_mod.STAGE_LIVE,
        hand_status="HAND DETECTED",
        prediction="baa",
        text_sequence="baa",
        arabic_text="مرحبا",
    )

    panel_left, _ = app_mod._panel_bounds(1920, 1080, 1280 / 720)
    pane = canvas[:, :panel_left]
    mid_row = pane[pane.shape[0] // 2]
    red = np.array([0, 0, 255], dtype=np.uint8)

    # الحواف الحمراء اليمنى واليسرى موجودة، أي أن الصورة لم تُقصّ
    assert np.array_equal(mid_row[0], red)
    assert np.array_equal(mid_row[-1], red)
    # والباقي فراغ بلون اللوحة، لا أسود
    assert not np.any(np.all(pane == 0, axis=2))


def test_legend_keeps_every_row_inside_the_panel(monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    drawn = []

    def capture(frame, text, org, font, scale, color, thickness, *args, **kwargs):
        drawn.append((text, org[0], scale, thickness))
        return frame

    monkeypatch.setattr(app_mod.cv2, "putText", capture)
    legend_texts = {key for key, _ in app_mod.CONTROL_LEGEND} | {
        action for _, action in app_mod.CONTROL_LEGEND
    }

    for width, height in ((1280, 720), (1366, 768), (1920, 1080), (2560, 1440)):
        drawn.clear()
        app_mod._draw_realtime_overlay(
            np.zeros((height, width, 3), dtype=np.uint8),
            hand_status="HAND DETECTED",
            prediction="baa",
            text_sequence="baa alef lam",
            arabic_text="مرحبا",
        )

        panel_left, panel_right = app_mod._panel_bounds(width)
        legend_rows = [(t, x, s, w) for t, x, s, w in drawn if t in legend_texts]
        assert len(legend_rows) == 2 * len(app_mod.CONTROL_LEGEND)

        for text, x, scale, thickness in legend_rows:
            text_width = app_mod.cv2.getTextSize(
                text, app_mod.cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
            )[0][0]
            assert x >= panel_left
            assert x + text_width <= panel_right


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
        text_sequence="alef",
        arabic_text="",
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

def _panel_split(width, height, app_mod):
    panel_left, panel_right = app_mod._panel_bounds(width, height, 4 / 3)
    return panel_left, panel_right - panel_left


@pytest.mark.parametrize(
    "width,height", [(1920, 1080), (1366, 768), (1280, 720), (2560, 1440)]
)
def test_both_channels_are_labelled_and_stay_in_their_own_bands(
    width, height, monkeypatch
):
    app_mod = importlib.import_module("3_run_app")
    drawn = []
    monkeypatch.setattr(
        app_mod.cv2,
        "putText",
        lambda frame, text, org, *a, **k: drawn.append((text, org[1])) or frame,
    )

    app_mod._draw_realtime_overlay(
        np.zeros((height, width, 3), dtype=np.uint8),
        hand_status="HAND DETECTED",
        prediction="baa",
        text_sequence="baa",
        arabic_text="مرحبا",
        speech_text="إزيك النهاردة",
    )

    texts = [text for text, _ in drawn]
    assert app_mod.SIGN_LABEL in texts
    assert app_mod.SPEECH_LABEL in texts

    _, panel_width = _panel_split(width, height, app_mod)
    sentence_label_y = [y for text, y in drawn if text == app_mod.SIGN_LABEL][0]
    bands = app_mod._panel_bands(
        height,
        app_mod._ui_scale(width, height),
        panel_width,
        sentence_label_y + 1,
    )
    sentence_top, sentence_bottom = bands["sentence"]
    speech_top, speech_bottom = bands["speech"]
    legend_top, legend_bottom = bands["legend"]

    assert sentence_bottom <= speech_top
    assert speech_bottom <= legend_top
    assert legend_top < legend_bottom
    # الجملة تفضل أكبر عنصر على الشاشة
    assert sentence_bottom - sentence_top > speech_bottom - speech_top


@pytest.mark.parametrize("width,height", [(1920, 1080), (1366, 768)])
def test_speech_text_length_does_not_move_the_layout(width, height, monkeypatch):
    app_mod = importlib.import_module("3_run_app")
    keys = [key for key, _ in app_mod.CONTROL_LEGEND]

    def legend_positions(speech_text):
        drawn = []
        monkeypatch.setattr(
            app_mod.cv2,
            "putText",
            lambda frame, text, org, *a, **k: drawn.append((text, org[1])) or frame,
        )
        app_mod._draw_realtime_overlay(
            np.zeros((height, width, 3), dtype=np.uint8),
            hand_status="HAND DETECTED",
            prediction="baa",
            text_sequence="baa",
            arabic_text="مرحبا",
            speech_text=speech_text,
        )
        return [y for text, y in drawn if text in keys]

    short = legend_positions("أهلاً")
    long = legend_positions(
        "أهلاً يا محمد، إزيك النهاردة؟ أنا بخير الحمد لله، أخبارك إيه؟ "
        "إحنا كنا بنتكلم عن المشروع الجديد ولسه فاضل حاجات كتير."
    )

    assert short == long


def test_transcript_keeps_only_the_newest_lines():
    app_mod = importlib.import_module("3_run_app")
    text = (
        "أهلاً يا محمد، إزيك النهاردة؟ أنا بخير الحمد لله، أخبارك إيه؟ "
        "إحنا كنا بنتكلم عن المشروع الجديد ولسه فاضل حاجات كتير نخلصها."
    )

    lines = app_mod._wrap_arabic_lines(text, 400, 40, 3)

    assert 0 < len(lines) <= 3
    assert text.split()[-1] in lines[-1]
    assert "أهلاً" not in " ".join(lines)
