"""
tests/test_stage4_audio_nlp.py
==============================
اختبارات المرحلة الرابعة: تزامن TTS/STT، الـ Circuit Breaker، وربط
``ArabicSpellCorrector`` بالمحرك. تعمل بالكامل بدون إنترنت أو ميكروفون.
"""

from __future__ import annotations

import asyncio
import threading
import time
import types

import numpy as np
import pytest

import src.audio.stt as stt_mod
import src.audio.tts as tts_module
from src.audio.tts import ArabicTTS
from src.engine import AppState, WesalEngine, WordWindowTracker
from src.nlp.deduplicator import Deduplicator


@pytest.fixture(autouse=True)
def _offline_audio(monkeypatch):
    """يعزل الاختبارات عن الشبكة وأجهزة الصوت تمامًا."""
    monkeypatch.setattr(tts_module, "_EDGE_TTS_AVAILABLE", False)
    monkeypatch.setattr(tts_module, "_PYGAME_AVAILABLE", False)
    monkeypatch.setattr(tts_module, "_PYTTSX3_AVAILABLE", False)


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


class _RecordingTTS(ArabicTTS):
    """نسخة بلا صوت: تسجّل ما كان سيُنطق بدل تشغيله."""

    def __init__(self):
        self.spoken = []
        super().__init__(auto_speak=True)

    def _speak_fallback(self, text, offline_engine):
        self.spoken.append(text)


class _FakeMusic:
    """بديل pygame.mixer.music يسجّل أي تشغيل فعلي."""

    def __init__(self):
        self.played = []

    def load(self, buffer, fmt):
        self.played.append(("load", fmt))

    def play(self):
        self.played.append(("play", None))

    def get_busy(self):
        return False

    def stop(self):
        self.played.append(("stop", None))

    def unload(self):
        pass


def _patch_streaming_audio(monkeypatch, music, chunk_delay=0.05):
    """يبدّل edge_tts و pygame بنسخ تبطئ البث عمدًا لكشف الإلغاء."""

    async def stream():
        for _ in range(20):
            await asyncio.sleep(chunk_delay)
            yield {"type": "audio", "data": b"x" * 64}

    fake_edge = types.SimpleNamespace(
        Communicate=lambda text, voice: types.SimpleNamespace(stream=stream)
    )
    monkeypatch.setattr(tts_module, "edge_tts", fake_edge)
    monkeypatch.setattr(
        tts_module, "pygame", types.SimpleNamespace(mixer=types.SimpleNamespace(music=music))
    )
    monkeypatch.setattr(tts_module, "_EDGE_TTS_AVAILABLE", True)


def test_newer_word_drops_the_stream_before_playback(monkeypatch):
    """تغيّر _generation أثناء البث يلغي الطلب القديم قبل أن يُشغَّل أي صوت."""
    music = _FakeMusic()
    _patch_streaming_audio(monkeypatch, music)

    streaming = threading.Event()

    async def slow_stream():
        for _ in range(20):
            streaming.set()
            await asyncio.sleep(0.05)
            yield {"type": "audio", "data": b"x" * 64}

    monkeypatch.setattr(
        tts_module,
        "edge_tts",
        types.SimpleNamespace(
            Communicate=lambda text, voice: types.SimpleNamespace(stream=slow_stream)
        ),
    )

    tts = _RecordingTTS()
    tts._mixer_ready = True
    try:
        worker = threading.Thread(
            target=lambda: asyncio.run(tts._speak_edge("كلام قديم", tts._generation))
        )
        worker.start()
        assert streaming.wait(timeout=2.0) is True

        # نص أحدث وصل: لا نريد سماع القديم
        tts._mixer_ready = False  # حتى لا يلمس الخيط العامل نفس الأصوات الوهمية
        tts.speak_latest("كلام جديد")

        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert music.played == []
    finally:
        tts.stop(wait_for_queue=False)


def test_edge_failure_trips_the_cooldown_and_skips_the_next_attempt(monkeypatch):
    """فشل اتصال Edge-TTS يوجّه الكلمة التالية للأوفلاين فورًا بلا مهلة 5 ثوانٍ."""
    monkeypatch.setattr(tts_module, "_EDGE_TTS_AVAILABLE", True)
    tts = _RecordingTTS()
    try:
        tts._mixer_ready = True
        tts.edge_cooldown_seconds = 60.0
        edge_calls = []

        async def failing_edge(text, generation=None):
            edge_calls.append(text)
            raise ConnectionError("no internet")

        tts._speak_edge = failing_edge

        started = time.monotonic()
        tts.speak_latest("كلمة أولى")
        time.sleep(0.3)
        assert tts.spoken == ["كلمة أولى"]
        assert tts.edge_cooldown_active() is True

        tts.speak_latest("كلمة تانية")
        time.sleep(0.3)
        assert tts.spoken == ["كلمة أولى", "كلمة تانية"]
        assert edge_calls == ["كلمة أولى"]
        assert time.monotonic() - started < 2.0
    finally:
        tts.stop(wait_for_queue=False)


def test_offline_engine_is_closed_when_the_worker_stops(monkeypatch):
    """pyttsx3 يُغلق في نهاية الخيط العامل بدل تركه معلّقًا."""

    class _FakeOfflineEngine:
        def __init__(self):
            self.stopped = False
            self.said = []

        def setProperty(self, *args):
            pass

        def getProperty(self, name):
            return []

        def say(self, text):
            self.said.append(text)

        def runAndWait(self):
            pass

        def stop(self):
            self.stopped = True

    engine = _FakeOfflineEngine()
    monkeypatch.setattr(tts_module, "_PYTTSX3_AVAILABLE", True)
    monkeypatch.setattr(tts_module, "pyttsx3", types.SimpleNamespace(init=lambda: engine))

    tts = ArabicTTS(auto_speak=True)  # النطق الأوفلاين الحقيقي (بمحرك وهمي)
    time.sleep(0.1)  # الخيط العامل يهيّئ محرك الأوفلاين أولاً
    tts.speak("مرحبا")
    time.sleep(0.2)
    tts.stop(wait_for_queue=True)

    assert engine.said == ["مرحبا"]
    assert engine.stopped is True


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------


def _install_fake_sr(monkeypatch):
    """نسخة وهمية من speech_recognition: ميكروفون بلا كلام (مهلة فقط)."""

    class _FakeWaitTimeoutError(Exception):
        pass

    class _FakeMicrophone:
        def __enter__(self):
            return "fake-mic"

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    class _FakeRecognizer:
        energy_threshold = 300
        pause_threshold = 0.8
        dynamic_energy_threshold = True

        def adjust_for_ambient_noise(self, source, duration=0.5):
            pass

        def listen(self, source, timeout=None, phrase_time_limit=None):
            time.sleep(0.005)
            raise _FakeWaitTimeoutError()

        def recognize_google(self, audio, language="ar-EG", show_all=True):
            return {"alternative": []}

    fake_sr = types.SimpleNamespace(
        Recognizer=_FakeRecognizer,
        Microphone=_FakeMicrophone,
        AudioFile=lambda path: None,
        WaitTimeoutError=_FakeWaitTimeoutError,
        UnknownValueError=type("UnknownValueError", (Exception,), {}),
        RequestError=type("RequestError", (Exception,), {}),
    )
    monkeypatch.setattr(stt_mod, "sr", fake_sr, raising=False)
    monkeypatch.setattr(stt_mod, "_SR_AVAILABLE", True)
    monkeypatch.setattr(stt_mod, "_PYAUDIO_AVAILABLE", True)


def test_rapid_start_stop_keeps_one_microphone_thread(monkeypatch):
    """التبديل السريع لا يفتح خيطين على نفس الميكروفون."""
    _install_fake_sr(monkeypatch)
    stt = stt_mod.ArabicSTT(cloud_consent=True)

    for _ in range(5):
        assert stt.start_listening() is True
        assert stt.start_listening() is True  # نداء ثانٍ لا يفتح خيطًا جديدًا
        assert stt.state == "listening"
        assert len([t for t in threading.enumerate() if t.name == "ArabicSTT-Stream"]) == 1
        stt.stop_listening()
        assert stt.state == "idle"
        assert [t for t in threading.enumerate() if t.name == "ArabicSTT-Stream"] == []


def test_result_queue_stays_bounded_and_keeps_the_newest(monkeypatch):
    """الطابور لا يتضخّم بلا حد، والأحدث هو ما يبقى."""
    _install_fake_sr(monkeypatch)
    stt = stt_mod.ArabicSTT(cloud_consent=True)

    for index in range(200):
        stt._emit_result(stt_mod.STTResult(text=f"t{index}"))

    assert stt._result_queue.qsize() <= stt_mod.MAX_QUEUED_RESULTS

    newest = None
    while True:
        result = stt.get_result()
        if result is None:
            break
        newest = result
    assert newest is not None and newest.text == "t199"


def test_microphone_error_state_is_exposed_for_the_ui(monkeypatch):
    """حالة الميكروفون ورسالة الخطأ متاحتان للعرض بدل الطباعة فقط."""
    _install_fake_sr(monkeypatch)
    monkeypatch.setattr(stt_mod, "_PYAUDIO_AVAILABLE", False)

    stt = stt_mod.ArabicSTT(cloud_consent=True)
    assert stt.start_listening() is False
    assert stt.state == "error"
    assert "pyaudio" in stt.last_error


# ---------------------------------------------------------------------------
# المحرك + المصحح الإملائي
# ---------------------------------------------------------------------------


class _FakeExtractor:
    def extract_normalized(self, frame):
        return None

    def extract_word_frame(self, frame):
        return None


class _FakeClassifier:
    def predict_with_confidence(self, features):
        return "alef", 0.9


class _FakeTTS:
    def __init__(self):
        self.auto_speak = True

    def toggle_auto_speak(self):
        self.auto_speak = not self.auto_speak
        return self.auto_speak

    def speak_latest(self, text, force=False):
        pass

    def is_speaking(self):
        return False

    def stop(self, wait_for_queue=False):
        pass


class _FakeSTT:
    def __init__(self):
        self.is_listening = False
        self.state = "idle"

    def set_cloud_consent(self, consent):
        pass

    def start_listening(self):
        self.is_listening = True
        return True

    def stop_listening(self):
        self.is_listening = False


def _make_engine(**overrides):
    dedup = Deduplicator(
        stability_threshold=1,
        release_threshold=1,
        confidence_threshold=0.65,
        repeat_delay=0.0,
    )
    defaults = dict(
        clf=_FakeClassifier(),
        words_estimator=None,
        extractor=_FakeExtractor(),
        dedup=dedup,
        word_tracker=WordWindowTracker(cooldown_frames=0),
        state=AppState(),
        tts=_FakeTTS(),
        stt=_FakeSTT(),
    )
    defaults.update(overrides)
    return WesalEngine(**defaults)


def test_spell_corrector_fixes_the_completed_word_on_add_space():
    dedup = Deduplicator(
        stability_threshold=1,
        release_threshold=1,
        confidence_threshold=0.65,
        repeat_delay=0.0,
    )
    dedup.text = "احممد"
    engine = _make_engine(dedup=dedup, enable_spell_corrector=True)

    assert engine.handle_action("add_space") == "احمد "
    assert engine.state.get_sign_text() == "احمد "
    assert engine.dedup.get_text() == "احمد "


def test_spell_corrector_is_off_by_default():
    dedup = Deduplicator(
        stability_threshold=1,
        release_threshold=1,
        confidence_threshold=0.65,
        repeat_delay=0.0,
    )
    dedup.text = "احممد"
    engine = _make_engine(dedup=dedup)

    assert engine.handle_action("add_space") == "احممد "


def test_snapshot_carries_the_microphone_state():
    stt = _FakeSTT()
    engine = _make_engine(stt=stt)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    assert engine.process_frame(frame).stt_state == "idle"

    stt.state = "listening"
    assert engine.process_frame(frame).stt_state == "listening"

    engine_no_stt = _make_engine(stt=None)
    assert engine_no_stt.process_frame(frame).stt_state == "unavailable"
