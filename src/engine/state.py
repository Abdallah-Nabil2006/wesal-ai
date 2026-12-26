"""
src/engine/state.py
===================
نماذج الحالة المشتركة وملخص نتيجة معالجة الإطار (بدون أي اعتماد على واجهة عرض).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading


@dataclass
class FrameSnapshot:
    """لقطة منظّمة لمخرجات معالجة إطار واحد من ``WesalEngine``."""

    hand_status: str = "NO HAND"
    prediction: str = ""
    confidence: float = 0.0
    arabic_text: str = ""
    text_sequence: str = ""
    mode: str = "letters"
    speaking: bool = False
    tts_enabled: bool = True
    stt_available: bool = False
    stt_listening: bool = False
    stt_text: str = ""
    stt_status: str = ""
    stt_has_error: bool = False
    # حالة الميكروفون المعروضة على الشاشة: idle / listening / error / unavailable
    stt_state: str = "idle"
    new_word: str = ""
    spoken_unit: str = ""


class AppState:
    """حاوية thread-safe لحالة التطبيق بين خيط الكاميرا وخيط الصوت."""

    def __init__(self):
        self._lock = threading.Lock()
        self.sign_text: str = ""
        self.mode: str = "letters"
        self.stt_text: str = ""
        self.stt_status: str = ""
        self.stt_has_error: bool = False
        self.tts_enabled: bool = True

    def set_sign_text(self, text: str) -> None:
        with self._lock:
            self.sign_text = text

    def get_sign_text(self) -> str:
        with self._lock:
            return self.sign_text

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode if mode in ("letters", "words") else "letters"

    def get_mode(self) -> str:
        with self._lock:
            return self.mode

    def set_stt_result(
        self, text: str | None, status: str, is_error: bool = False
    ) -> None:
        with self._lock:
            if text:
                self.stt_text = text
            self.stt_status = status
            self.stt_has_error = is_error

    def clear_stt_status(self) -> None:
        with self._lock:
            self.stt_status = ""
            self.stt_has_error = False

    def get_stt_snapshot(self) -> tuple[str, str, bool]:
        with self._lock:
            return self.stt_text, self.stt_status, self.stt_has_error
