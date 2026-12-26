"""
tests/test_engine.py
====================
اختبارات وحدة للمحرك الأساسي ``WesalEngine`` دون كاميرا أو نوافذ OpenCV
أو نماذج حقيقية.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.audio.stt import STTResult
from src.config import FOLDER_TO_ARABIC, WORD_FEATURE_DIM, WORD_SEQ_LEN, WORD_TO_ARABIC
from src.engine import (
    AppState,
    FrameSnapshot,
    WORD_PAUSE_FRAMES,
    WesalEngine,
    WordWindowTracker,
    make_stt_callback,
)
from src.nlp.deduplicator import Deduplicator


class _FakeExtractor:
    def __init__(self, features=None, word_features=None, events=None, fail_on_close=False):
        self.features = features
        self.word_features = word_features
        self.events = events if events is not None else []
        self.fail_on_close = fail_on_close
        self.closed = False

    def __enter__(self):
        self.events.append("extractor.enter")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.closed = True
        self.events.append("extractor.close")
        if self.fail_on_close:
            raise RuntimeError("extractor close error")
        return False

    def extract_normalized(self, frame):
        return self.features

    def extract_word_frame(self, frame):
        return self.word_features


class _FakeClassifier:
    def __init__(self, label: str = "alef", confidence: float = 0.9):
        self.label = label
        self.confidence = confidence

    def predict_with_confidence(self, features):
        return self.label, self.confidence


class _FakeWordModel:
    classes_ = np.array(["salam", "fever"])

    def __init__(self, probs=(0.91, 0.09)):
        self.probs = np.array([probs], dtype=np.float32)
        self.seen_shapes = []

    def predict_proba(self, batch):
        self.seen_shapes.append(batch.shape)
        return self.probs


class _FakeTTS:
    def __init__(self, auto_speak: bool = True, events=None, fail_on_stop=False):
        self.auto_speak = auto_speak
        self.events = events if events is not None else []
        self.fail_on_stop = fail_on_stop
        self.spoken: list[tuple[str, bool]] = []
        self._speaking = False

    def toggle_auto_speak(self) -> bool:
        self.auto_speak = not self.auto_speak
        return self.auto_speak

    def speak_latest(self, text: str, force: bool = False) -> None:
        self.spoken.append((text, force))

    def is_speaking(self) -> bool:
        return self._speaking

    def stop(self, wait_for_queue: bool = False) -> None:
        self.events.append("tts.stop")
        if self.fail_on_stop:
            raise RuntimeError("tts stop error")


class _FakeSTT:
    def __init__(self, events=None, fail_on_stop=False):
        self.events = events if events is not None else []
        self.fail_on_stop = fail_on_stop
        self.is_listening = False
        self.cloud_consent = False

    def set_cloud_consent(self, consent: bool) -> None:
        self.cloud_consent = consent

    def start_listening(self) -> bool:
        self.is_listening = True
        return True

    def stop_listening(self) -> None:
        self.is_listening = False
        self.events.append("stt.stop_listening")
        if self.fail_on_stop:
            raise RuntimeError("stt stop error")


def _make_engine(**overrides) -> WesalEngine:
    defaults = dict(
        clf=_FakeClassifier("alef", 0.9),
        words_estimator=None,
        extractor=_FakeExtractor(features=np.zeros(63, dtype=np.float32)),
        dedup=Deduplicator(
            stability_threshold=1,
            release_threshold=1,
            confidence_threshold=0.65,
            repeat_delay=0.0,
        ),
        word_tracker=WordWindowTracker(cooldown_frames=0),
        state=AppState(),
        tts=_FakeTTS(auto_speak=True),
        stt=_FakeSTT(),
    )
    defaults.update(overrides)
    return WesalEngine(**defaults)


def test_engine_package_has_no_ui_or_input_calls():
    engine_dir = Path(__file__).resolve().parent.parent / "src" / "engine"
    py_files = list(engine_dir.glob("*.py"))
    assert py_files

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "input":
                raise AssertionError(f"Found input() call in {path.name}:{node.lineno}")
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "cv2"
                and func.attr in ("imshow", "waitKey")
            ):
                raise AssertionError(
                    f"Found cv2.{func.attr}() call in {path.name}:{node.lineno}"
                )


def test_toggle_mode_switches_and_resets_word_tracker():
    tracker = WordWindowTracker(cooldown_frames=0)
    tracker.status_note = "WATCHING 5/90"
    engine = _make_engine(word_tracker=tracker)

    assert engine.state.get_mode() == "letters"
    assert engine.handle_action("toggle_mode") == "words"
    assert engine.state.get_mode() == "words"
    assert tracker.status_note == "COLLECTING"

    assert engine.handle_action("toggle_mode") == "letters"
    assert engine.state.get_mode() == "letters"


def test_clear_add_space_and_backspace_actions():
    engine = _make_engine()
    dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)

    snap1 = engine.process_frame(dummy_frame)
    assert snap1.arabic_text == FOLDER_TO_ARABIC["alef"]

    assert engine.handle_action("add_space") == f"{FOLDER_TO_ARABIC['alef']} "
    assert engine.state.get_sign_text() == f"{FOLDER_TO_ARABIC['alef']} "

    # حذف المسافة ثم الحرف
    assert engine.handle_action("backspace") == FOLDER_TO_ARABIC["alef"]
    assert engine.handle_action("backspace") == ""

    engine.process_frame(dummy_frame)
    assert engine.state.get_sign_text() == FOLDER_TO_ARABIC["alef"]

    assert engine.handle_action("clear") == ""
    assert engine.state.get_sign_text() == ""
    assert engine.dedup.get_text() == ""


def test_add_space_and_backspace_do_not_mutate_words_mode_text():
    engine = _make_engine()
    engine.state.set_mode("words")
    engine.state.set_sign_text("السلام عليكم")

    assert engine.handle_action("add_space") == "السلام عليكم"
    assert engine.handle_action("backspace") == "السلام عليكم"


def test_toggle_tts_and_speak_current():
    tts = _FakeTTS(auto_speak=True)
    engine = _make_engine(tts=tts)

    assert engine.handle_action("toggle_tts") is False
    assert engine.state.tts_enabled is False
    assert tts.auto_speak is False

    # بدون نص لا ينطق
    assert engine.handle_action("speak_current") is None
    assert tts.spoken == []

    engine.state.set_sign_text("  مرحبا  ")
    assert engine.handle_action("speak_current") == "مرحبا"
    assert tts.spoken == [("مرحبا", True)]

    # عند غياب TTS تعيد None بأمان
    engine_no_tts = _make_engine(tts=None)
    assert engine_no_tts.handle_action("toggle_tts") is None
    engine_no_tts.state.set_sign_text("مرحبا")
    assert engine_no_tts.handle_action("speak_current") is None


def test_toggle_stt_and_callback():
    stt = _FakeSTT()
    engine = _make_engine(stt=stt)

    assert engine.handle_action("toggle_stt") is True
    assert stt.cloud_consent is True
    assert stt.is_listening is True

    engine.state.set_stt_result("أهلاً", "[STT 95%] المتحدث: أهلاً", is_error=False)
    assert engine.handle_action("toggle_stt") is False
    assert stt.is_listening is False
    text, status, is_error = engine.state.get_stt_snapshot()
    assert text == "أهلاً"
    assert status == ""
    assert is_error is False

    cb = make_stt_callback(engine.state)
    cb(STTResult(text="إزيك", confidence=0.88, success=True))
    assert engine.state.get_stt_snapshot() == (
        "إزيك",
        "[STT 88%] المتحدث: إزيك",
        False,
    )
    cb(STTResult.failure("تعذر السماع"))
    assert engine.state.get_stt_snapshot() == ("إزيك", "تعذر السماع", True)


def test_unknown_action_raises_value_error():
    engine = _make_engine()
    with pytest.raises(ValueError, match="Unknown engine action"):
        engine.handle_action("invalid_action")


def test_process_frame_letters_mode_returns_snapshot_and_auto_speaks():
    tts = _FakeTTS(auto_speak=True)
    extractor = _FakeExtractor(features=np.zeros(63, dtype=np.float32))
    engine = _make_engine(
        clf=_FakeClassifier("baa", 0.92),
        extractor=extractor,
        tts=tts,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    snap = engine.process_frame(frame)
    assert isinstance(snap, FrameSnapshot)
    assert snap.hand_status == "HAND DETECTED"
    assert snap.prediction == "baa"
    assert snap.confidence == pytest.approx(0.92)
    assert snap.arabic_text == FOLDER_TO_ARABIC["baa"]
    assert snap.text_sequence == "baa"
    assert snap.mode == "letters"
    assert snap.tts_enabled is True
    assert snap.stt_available is True
    assert snap.stt_listening is False

    # بعد إضافة مسافة يكتمل الحرف/الكلمة ويُنطق تلقائياً عند active=True (مع عدم وجود إشارة جديدة)
    engine.handle_action("add_space")
    extractor.features = None
    snap_after_space = engine.process_frame(frame, active=True)
    assert snap_after_space.spoken_unit == FOLDER_TO_ARABIC["baa"]
    assert tts.spoken == [(FOLDER_TO_ARABIC["baa"], False)]

    # عدم تكرار النطق لنفس الكلمة
    snap_repeat = engine.process_frame(frame, active=True)
    assert snap_repeat.spoken_unit == ""
    assert len(tts.spoken) == 1

    # ثقة منخفضة -> UNCERTAIN
    extractor.features = np.zeros(63, dtype=np.float32)
    engine.clf = _FakeClassifier("baa", 0.2)
    snap_low = engine.process_frame(frame)
    assert snap_low.hand_status == "UNCERTAIN"

    # غياب اليد -> NO HAND
    extractor.features = None
    snap_none = engine.process_frame(frame)
    assert snap_none.hand_status == "NO HAND"


def test_process_frame_words_mode_missing_and_valid_model():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    engine_missing = _make_engine(
        words_estimator=None,
        extractor=_FakeExtractor(word_features=np.zeros(WORD_FEATURE_DIM, dtype=np.float32)),
    )
    engine_missing.state.set_mode("words")
    snap_missing = engine_missing.process_frame(frame)
    assert snap_missing.hand_status == "UNCERTAIN"
    assert snap_missing.prediction == "no_words_model"

    model = _FakeWordModel(probs=(0.91, 0.09))
    tts = _FakeTTS(auto_speak=True)
    extractor = _FakeExtractor()
    engine = _make_engine(words_estimator=model, extractor=extractor, tts=tts)
    engine.state.set_mode("words")

    for idx in range(20):
        extractor.word_features = np.full(
            WORD_FEATURE_DIM, 0.1 * np.sin(idx / 2.0), dtype=np.float32
        )
        engine.process_frame(frame, active=True)

    triggered_snap = None
    extractor.word_features = np.zeros(WORD_FEATURE_DIM, dtype=np.float32)
    for _ in range(WORD_PAUSE_FRAMES + 1):
        snap = engine.process_frame(frame, active=True)
        if snap.new_word:
            triggered_snap = snap

    assert triggered_snap is not None
    assert triggered_snap.prediction == "salam"
    assert triggered_snap.arabic_text == WORD_TO_ARABIC["salam"]
    assert triggered_snap.spoken_unit == WORD_TO_ARABIC["salam"]
    assert model.seen_shapes == [(1, WORD_SEQ_LEN, WORD_FEATURE_DIM)]


def test_close_releases_all_resources_even_on_errors_and_is_idempotent():
    events: list[str] = []
    extractor = _FakeExtractor(events=events, fail_on_close=True)
    stt = _FakeSTT(events=events, fail_on_stop=True)
    tts = _FakeTTS(events=events, fail_on_stop=True)

    engine = _make_engine(extractor=extractor, stt=stt, tts=tts)
    engine.close()
    engine.close()

    assert events == [
        "extractor.enter",
        "extractor.close",
        "stt.stop_listening",
        "tts.stop",
    ]
    assert extractor.closed is True


def test_close_supports_plain_close_without_context_manager():
    events: list[str] = []

    class _PlainExtractor:
        def extract_normalized(self, frame):
            return None

        def close(self):
            events.append("plain.close")

    engine = _make_engine(
        extractor=_PlainExtractor(),
        stt=_FakeSTT(events=events),
        tts=_FakeTTS(events=events),
    )
    engine.close()
    assert events == ["plain.close", "stt.stop_listening", "tts.stop"]
