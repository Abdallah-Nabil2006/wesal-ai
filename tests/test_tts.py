"""اختبارات منطق النطق: آخر نص فقط، وإسقاط النصوص القديمة."""

import time

import pytest

import src.audio.tts as tts_module
from src.audio.tts import ArabicTTS


@pytest.fixture(autouse=True)
def _isolate_offline_tts(monkeypatch):
    """يعزل الاختبارات عن الشبكة (Edge-TTS) وأجهزة الصوت لتعمل Offline بحتمية كاملة."""
    monkeypatch.setattr(tts_module, "_EDGE_TTS_AVAILABLE", False)
    monkeypatch.setattr(tts_module, "_PYGAME_AVAILABLE", False)
    monkeypatch.setattr(tts_module, "_PYTTSX3_AVAILABLE", False)


class _RecordingTTS(ArabicTTS):
    """نسخة بلا صوت: تسجّل ما كان سيُنطق بدل تشغيله."""

    def __init__(self):
        self.spoken = []
        super().__init__(auto_speak=True)

    def _speak_fallback(self, text, offline_engine):
        self.spoken.append(text)
        time.sleep(0.05)


def test_speak_latest_drops_queued_text_and_speaks_the_newest():
    tts = _RecordingTTS()
    try:
        tts.speak_latest("one")
        time.sleep(0.02)
        tts.speak_latest("two")
        tts.speak_latest("three")
        time.sleep(0.6)

        assert tts.spoken[-1] == "three"
        assert tts.spoken.count("two") == 0
    finally:
        tts.stop(wait_for_queue=False)


def test_speak_keeps_the_old_fifo_behaviour():
    tts = _RecordingTTS()
    try:
        tts.speak("alpha")
        tts.speak("beta")
        time.sleep(0.5)

        assert tts.spoken == ["alpha", "beta"]
    finally:
        tts.stop(wait_for_queue=False)


class _SlowTTS(ArabicTTS):
    """نطق بطيء متعمّد: يكشف أي انتظار في طابور."""

    sleep_s = 0.3

    def __init__(self):
        self.spoken = []
        super().__init__(auto_speak=True)

    def _speak_fallback(self, text, offline_engine):
        self.spoken.append(text)
        time.sleep(self.sleep_s)


def test_speak_latest_returns_immediately_so_the_capture_loop_never_waits():
    tts = _SlowTTS()
    try:
        worst = 0.0
        for index in range(5):
            started = time.monotonic()
            tts.speak_latest(f"word{index}")
            worst = max(worst, time.monotonic() - started)
        assert worst < 0.05, worst
    finally:
        tts.stop(wait_for_queue=False)


def test_rapid_words_do_not_build_a_backlog():
    tts = _SlowTTS()
    try:
        for index in range(10):
            tts.speak_latest(f"w{index}")
            time.sleep(0.01)
        time.sleep(0.5)

        assert len(tts.spoken) <= 3, tts.spoken
        assert tts.spoken[-1] == "w9", tts.spoken
    finally:
        tts.stop(wait_for_queue=False)


def test_newer_word_stops_the_one_playing_now():
    tts = _SlowTTS()
    try:
        tts.speak_latest("first")
        time.sleep(0.1)
        assert tts.is_speaking()
        tts.speak_latest("second")
        time.sleep(0.5)

        assert tts.spoken[-1] == "second"
        assert tts.spoken == ["first", "second"], tts.spoken
    finally:
        tts.stop(wait_for_queue=False)


def test_force_speaks_the_same_sentence_again():
    tts = _RecordingTTS()
    try:
        tts.speak_latest("same words", force=True)
        time.sleep(0.2)
        tts.speak_latest("same words", force=True)
        time.sleep(0.2)

        assert tts.spoken == ["same words", "same words"], tts.spoken
    finally:
        tts.stop(wait_for_queue=False)
