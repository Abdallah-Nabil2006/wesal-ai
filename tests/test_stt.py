"""
test_stt.py
===========
اختبارات الوحدة لوحدة تحويل الكلام العربي إلى نص (src/audio/stt.py).
تعمل بالكامل بدون ميكروفون أو إنترنت باستخدام Mocking.
"""

import threading
import types

import pytest

from src.audio import stt as stt_mod


class _FakeWaitTimeoutError(Exception):
    pass


class _FakeUnknownValueError(Exception):
    pass


class _FakeRequestError(Exception):
    pass


def _install_fake_sr(monkeypatch, recognize_fn=None, listen_fn=None):
    """تثبيت نسخة وهمية من speech_recognition للاختبارات المعزولة."""

    class _FakeMicrophone:
        def __enter__(self):
            return "fake-mic-source"

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    class _FakeAudioFile:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return f"fake-audio-source:{self.path}"

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    class _FakeRecognizer:
        def __init__(self):
            self.energy_threshold = 300
            self.pause_threshold = 0.8
            self.dynamic_energy_threshold = True

        def adjust_for_ambient_noise(self, source, duration=0.5):
            pass

        def record(self, source):
            return b"recorded-audio"

        def listen(self, source, timeout=None, phrase_time_limit=None):
            if listen_fn is not None:
                return listen_fn(source, timeout, phrase_time_limit)
            return b"mic-audio"

        def recognize_google(self, audio, language="ar-EG", show_all=True):
            if recognize_fn is not None:
                return recognize_fn(audio, language, show_all)
            return {"alternative": [{"transcript": "السلام عليكم", "confidence": 0.94}]}

    fake_sr = types.SimpleNamespace(
        Recognizer=_FakeRecognizer,
        Microphone=_FakeMicrophone,
        AudioFile=_FakeAudioFile,
        WaitTimeoutError=_FakeWaitTimeoutError,
        UnknownValueError=_FakeUnknownValueError,
        RequestError=_FakeRequestError,
    )

    monkeypatch.setattr(stt_mod, "sr", fake_sr, raising=False)
    monkeypatch.setattr(stt_mod, "_SR_AVAILABLE", True)
    monkeypatch.setattr(stt_mod, "_PYAUDIO_AVAILABLE", True)
    return fake_sr


def test_stt_result_failure_factory():
    res = stt_mod.STTResult.failure("سبب الخطأ")
    assert res.success is False
    assert res.text == ""
    assert res.confidence == 0.0
    assert res.error == "سبب الخطأ"


def test_init_raises_when_speech_recognition_missing(monkeypatch):
    monkeypatch.setattr(stt_mod, "_SR_AVAILABLE", False)
    with pytest.raises(ImportError, match="SpeechRecognition"):
        stt_mod.ArabicSTT()


def test_cloud_consent_blocks_audio_sending_until_granted(tmp_path, monkeypatch):
    called = []
    _install_fake_sr(
        monkeypatch,
        recognize_fn=lambda a, l, s: called.append(a),
    )

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF....WAVE")

    engine = stt_mod.ArabicSTT(cloud_consent=False)

    assert engine.listen_once().success is False
    assert engine.transcribe_file(str(wav)).success is False
    assert engine.start_listening() is False
    assert engine.is_listening is False
    assert called == []


def test_listen_once_returns_failure_when_pyaudio_missing(monkeypatch):
    _install_fake_sr(monkeypatch)
    monkeypatch.setattr(stt_mod, "_PYAUDIO_AVAILABLE", False)

    engine = stt_mod.ArabicSTT(cloud_consent=True)
    res = engine.listen_once()

    assert res.success is False
    assert "pyaudio" in res.error


def test_transcribe_file_success_and_missing_file(tmp_path, monkeypatch):
    _install_fake_sr(
        monkeypatch,
        recognize_fn=lambda a, l, s: {
            "alternative": [{"transcript": "أهلاً بك", "confidence": 0.91}]
        },
    )

    engine = stt_mod.ArabicSTT(cloud_consent=True)

    missing = engine.transcribe_file(str(tmp_path / "nonexistent.wav"))
    assert missing.success is False

    wav = tmp_path / "hello.wav"
    wav.write_bytes(b"RIFF....WAVE")
    ok = engine.transcribe_file(str(wav))
    assert ok.success is True
    assert ok.text == "أهلاً بك"
    assert ok.confidence == pytest.approx(0.91)


def test_recognize_handles_unknown_value_and_request_error(tmp_path, monkeypatch):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF....WAVE")

    def raise_unknown(a, l, s):
        raise _FakeUnknownValueError()

    _install_fake_sr(monkeypatch, recognize_fn=raise_unknown)
    engine = stt_mod.ArabicSTT(cloud_consent=True)
    res_unknown = engine.transcribe_file(str(wav))
    assert res_unknown.success is False
    assert "لم يُفهَم" in res_unknown.error

    def raise_request(a, l, s):
        raise _FakeRequestError("offline")

    _install_fake_sr(monkeypatch, recognize_fn=raise_request)
    engine = stt_mod.ArabicSTT(cloud_consent=True)
    res_req = engine.transcribe_file(str(wav))
    assert res_req.success is False
    assert "Google STT" in res_req.error


def test_start_listening_returns_false_without_pyaudio(monkeypatch):
    _install_fake_sr(monkeypatch)
    monkeypatch.setattr(stt_mod, "_PYAUDIO_AVAILABLE", False)

    received = []
    engine = stt_mod.ArabicSTT(cloud_consent=True, on_result=received.append)

    assert engine.start_listening() is False
    assert engine.is_listening is False
    assert len(received) == 1
    assert received[0].success is False


def test_streaming_mode_emits_result_and_stops_cleanly(monkeypatch):
    emitted_once = threading.Event()

    def fake_listen(source, timeout, phrase_time_limit):
        if not emitted_once.is_set():
            emitted_once.set()
            return b"chunk-1"
        raise _FakeWaitTimeoutError()

    _install_fake_sr(
        monkeypatch,
        listen_fn=fake_listen,
        recognize_fn=lambda a, l, s: {
            "alternative": [{"transcript": "مرحباً", "confidence": 0.95}]
        },
    )

    callback_results = []
    done = threading.Event()

    def on_res(r):
        callback_results.append(r)
        done.set()

    with stt_mod.ArabicSTT(cloud_consent=True, on_result=on_res) as engine:
        assert engine.start_listening() is True
        assert done.wait(timeout=2.0) is True

        queued = engine.get_result(block=True, timeout=1.0)
        assert queued is not None
        assert queued.success is True
        assert queued.text == "مرحباً"

    assert engine.is_listening is False
    assert len(callback_results) >= 1
