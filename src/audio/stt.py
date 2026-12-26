"""
stt.py
======
وحدة تحويل الكلام إلى نص عربي (Speech-to-Text) لمشروع Wesal AI.

تدعم هذه الوحدة:
- التعرف على الكلام العربي من الميكروفون أو من ملف صوتي.
- توفير درجة ثقة (confidence) اختيارية مع كل نتيجة.
- وضع Streaming عبر callback لدمج النتيجة مباشرةً في الواجهة.
- التحقق من موافقة المستخدم الصريحة (cloud_consent) قبل إرسال الصوت لـ Google STT.
- واجهة thread-safe تعمل بشكل غير محجوب (non-blocking).
"""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# حزمة speech_recognition — المكتبة الأساسية (تثبيت: pip install SpeechRecognition)
# ---------------------------------------------------------------------------
try:
    import speech_recognition as sr
    _SR_AVAILABLE = True
except ImportError:
    sr = None  # type: ignore[assignment]
    _SR_AVAILABLE = False

# ---------------------------------------------------------------------------
# حزمة pyaudio — مطلوبة لالتقاط صوت الميكروفون
# ---------------------------------------------------------------------------
try:
    import pyaudio  # noqa: F401 — نتحقق فقط من وجودها
    _PYAUDIO_AVAILABLE = True
except ImportError:
    _PYAUDIO_AVAILABLE = False


# أقصى عدد نتائج محفوظة في الطابور قبل إسقاط الأقدم (منع تضخّم الذاكرة)
MAX_QUEUED_RESULTS = 32


# ---------------------------------------------------------------------------
# STTResult — حاوية مخرجات التعرف
# ---------------------------------------------------------------------------

@dataclass
class STTResult:
    """نتيجة عملية التعرف على الكلام."""

    text: str
    """النص العربي المُتعرَّف عليه (فارغ عند الفشل)."""

    confidence: float = 1.0
    """درجة الثقة بين 0.0 و 1.0 (تُرجَع كـ 1.0 إذا لم توفرها الواجهة)."""

    success: bool = True
    """هل نجح التعرف؟"""

    error: str = ""
    """رسالة خطأ وصفية عند الفشل (فارغة عند النجاح)."""

    @classmethod
    def failure(cls, reason: str) -> "STTResult":
        """إنشاء نتيجة فشل بسبب ``reason``."""
        return cls(text="", confidence=0.0, success=False, error=reason)


# ---------------------------------------------------------------------------
# ArabicSTT — المحرك الرئيسي
# ---------------------------------------------------------------------------

class ArabicSTT:
    """
    محرك تحويل الكلام العربي إلى نص (Speech-to-Text).

    يعمل بشكل غير محجوب (non-blocking) عبر خيط خلفي مستقل.
    يدعم الاستماع من الميكروفون أو من ملف WAV/AIFF/FLAC.
    """

    def __init__(
        self,
        language: str = "ar-EG",
        energy_threshold: int = 300,
        pause_threshold: float = 0.8,
        timeout: Optional[float] = 5.0,
        phrase_time_limit: Optional[float] = 10.0,
        on_result: Optional[Callable[[STTResult], None]] = None,
        cloud_consent: bool = False,
    ) -> None:
        if not _SR_AVAILABLE:
            raise ImportError(
                "[STT] مكتبة 'SpeechRecognition' غير مثبتة.\n"
                "شغّل: pip install SpeechRecognition"
            )

        self.language = language
        self.timeout = timeout
        self.phrase_time_limit = phrase_time_limit
        self.on_result = on_result
        self.cloud_consent = bool(cloud_consent)

        # إعداد المُعرِّف
        self._recognizer = sr.Recognizer()
        self._recognizer.energy_threshold = energy_threshold
        self._recognizer.pause_threshold = pause_threshold
        self._recognizer.dynamic_energy_threshold = True

        # متغيرات الخيط الخلفي
        self._listening = False
        self._stop_event = threading.Event()
        self._result_queue: queue.Queue[STTResult] = queue.Queue(
            maxsize=MAX_QUEUED_RESULTS
        )
        self._bg_thread: Optional[threading.Thread] = None
        # قفل دورة الحياة: يمنع فتح خيطين على نفس الميكروفون
        self._lifecycle_lock = threading.RLock()
        # قفل حالة الميكروفون المعروضة في الواجهة
        self._status_lock = threading.Lock()
        self._state = "idle"
        self._last_error = ""

    @property
    def is_listening(self) -> bool:
        """هل خيط الاستماع المستمر يعمل حالياً بالفعل؟"""
        return self._listening

    @property
    def state(self) -> str:
        """حالة الميكروفون: ``idle`` أو ``listening`` أو ``error``."""
        with self._status_lock:
            return self._state

    @property
    def last_error(self) -> str:
        """آخر رسالة خطأ من الميكروفون (فارغة إن لم يوجد)."""
        with self._status_lock:
            return self._last_error

    def _set_state(self, state: str, error: str = "") -> None:
        """تحديث حالة الميكروفون ورسالة الخطأ الأخيرة."""
        with self._status_lock:
            self._state = state
            if error:
                self._last_error = error

    def set_cloud_consent(self, granted: bool) -> None:
        """تحديث موافقة المستخدم على إرسال الصوت لخدمة Google STT."""
        self.cloud_consent = bool(granted)

    # ------------------------------------------------------------------
    # الاستماع المُتزامن — listen_once
    # ------------------------------------------------------------------

    def listen_once(self) -> STTResult:
        """
        التقاط جملة واحدة من الميكروفون وتحويلها إلى نص (مُتزامن/blocking).
        يفتح الميكروفون فقط عند الاستدعاء وبعد التحقق من الموافقة.
        """
        if not _PYAUDIO_AVAILABLE:
            return STTResult.failure(
                "[STT] مكتبة 'pyaudio' غير مثبتة. شغّل: pip install pyaudio"
            )

        if not self.cloud_consent:
            return STTResult.failure(
                "[STT] يتطلب موافقة المستخدم أولاً لإرسال الصوت إلى Google STT."
            )

        try:
            with sr.Microphone() as source:
                print("[STT] جارٍ ضبط مستوى الضوضاء المحيطة...")
                self._recognizer.adjust_for_ambient_noise(source, duration=0.5)
                print("[STT] تكلَّم الآن...")

                audio = self._recognizer.listen(
                    source,
                    timeout=self.timeout,
                    phrase_time_limit=self.phrase_time_limit,
                )

            return self._recognize(audio)

        except sr.WaitTimeoutError:
            return STTResult.failure("[STT] انتهى وقت الانتظار — لم يُكتشَف أي كلام.")
        except OSError as exc:
            return STTResult.failure(f"[STT] تعذّر فتح الميكروفون: {exc}")
        except Exception as exc:
            return STTResult.failure(f"[STT] خطأ غير متوقع: {exc}")

    # ------------------------------------------------------------------
    # تحويل ملف صوتي — transcribe_file
    # ------------------------------------------------------------------

    def transcribe_file(self, file_path: str) -> STTResult:
        """تحويل ملف صوتي (WAV / AIFF / FLAC) إلى نص عربي."""
        if not os.path.isfile(file_path):
            return STTResult.failure(f"[STT] الملف غير موجود: {file_path}")

        if not self.cloud_consent:
            return STTResult.failure(
                "[STT] يتطلب موافقة المستخدم أولاً لإرسال الصوت إلى Google STT."
            )

        try:
            with sr.AudioFile(file_path) as source:
                audio = self._recognizer.record(source)
            return self._recognize(audio)
        except Exception as exc:
            return STTResult.failure(f"[STT] تعذّر قراءة الملف الصوتي: {exc}")

    # ------------------------------------------------------------------
    # الاستماع المستمر (Streaming) — start_listening / stop_listening
    # ------------------------------------------------------------------

    def start_listening(self) -> bool:
        """
        بدء الاستماع المستمر من الميكروفون في خيط خلفي (non-blocking).

        Returns
        -------
        bool
            True إذا بدأ خيط الاستماع بنجاح (أو كان يعمل بالفعل)، وFalse عند الفشل.
        """
        with self._lifecycle_lock:
            if not _PYAUDIO_AVAILABLE:
                err = STTResult.failure(
                    "[STT] مكتبة 'pyaudio' غير مثبتة — لا يمكن فتح الميكروفون."
                )
                self._set_state("error", err.error)
                self._emit_result(err)
                return False

            if not self.cloud_consent:
                err = STTResult.failure(
                    "[STT] لم تُمنح الموافقة لإرسال الصوت إلى Google STT."
                )
                self._set_state("error", err.error)
                self._emit_result(err)
                return False

            # خيط واحد فقط يفتح الميكروفون
            if self._listening or (
                self._bg_thread is not None and self._bg_thread.is_alive()
            ):
                return True

            self._stop_event.clear()
            self._listening = True
            self._set_state("listening")
            self._bg_thread = threading.Thread(
                target=self._streaming_loop, daemon=True, name="ArabicSTT-Stream"
            )
            self._bg_thread.start()
            return True

    def stop_listening(self) -> None:
        """إيقاف الاستماع المستمر والانتظار حتى ينتهي الخيط الخلفي بأمان."""
        with self._lifecycle_lock:
            self._stop_event.set()
            thread = self._bg_thread
            if (
                thread is not None
                and thread.is_alive()
                and thread is not threading.current_thread()
            ):
                thread.join(timeout=3.0)
            self._listening = False
            # نُبقي حالة الخطأ ظاهرة حتى يعرف المستخدم السبب
            if self.state != "error":
                self._set_state("idle")

    def get_result(
        self, block: bool = False, timeout: float = 1.0
    ) -> Optional[STTResult]:
        """استرجاع أحدث نتيجة من القائمة الداخلية."""
        try:
            return self._result_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    # ------------------------------------------------------------------
    # الدوال الداخلية الخاصة
    # ------------------------------------------------------------------

    def _emit_result(self, result: STTResult) -> None:
        """إرسال النتيجة إلى الـ Queue و الـ Callback بأمان.

        الطابور محدود الحجم: عند امتلائه يُسقط الأقدم ويُبقي الأحدث.
        """
        for _ in range(MAX_QUEUED_RESULTS + 1):
            try:
                self._result_queue.put_nowait(result)
                break
            except queue.Full:
                try:
                    self._result_queue.get_nowait()
                    self._result_queue.task_done()
                except queue.Empty:
                    continue
        if self.on_result is not None:
            try:
                self.on_result(result)
            except Exception as exc:
                print(f"[STT Warning] خطأ في on_result callback: {exc}")

    def _streaming_loop(self) -> None:
        """حلقة الاستماع المستمر التي تعمل في الخيط الخلفي."""
        try:
            with sr.Microphone() as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=0.5)
                print("[STT] الميكروفون جاهز — تكلَّم في أي وقت...")

                while not self._stop_event.is_set():
                    try:
                        audio = self._recognizer.listen(
                            source,
                            timeout=1.0,
                            phrase_time_limit=self.phrase_time_limit,
                        )
                        if self._stop_event.is_set():
                            break
                        result = self._recognize(audio)
                        self._emit_result(result)
                    except sr.WaitTimeoutError:
                        continue

        except OSError as exc:
            message = f"[STT] تعذّر فتح الميكروفون: {exc}"
            self._set_state("error", message)
            self._emit_result(STTResult.failure(message))
        except Exception as exc:
            message = f"[STT] خطأ في خيط الاستماع: {exc}"
            self._set_state("error", message)
            self._emit_result(STTResult.failure(message))
        finally:
            self._listening = False
            if self.state == "listening":
                self._set_state("idle")

    def _recognize(self, audio: "sr.AudioData") -> STTResult:
        """إرسال بيانات الصوت إلى Google STT وإرجاع النتيجة كـ STTResult."""
        if not self.cloud_consent:
            return STTResult.failure(
                "[STT] يتطلب موافقة المستخدم أولاً لإرسال الصوت إلى Google STT."
            )

        try:
            response = self._recognizer.recognize_google(
                audio,
                language=self.language,
                show_all=True,
            )

            if isinstance(response, dict) and "alternative" in response:
                alternatives = response["alternative"]
                if alternatives:
                    best = alternatives[0]
                    text: str = str(best.get("transcript", "")).strip()
                    confidence: float = float(best.get("confidence", 1.0))
                    if text:
                        return STTResult(text=text, confidence=confidence)

            return STTResult.failure("[STT] لم يتعرف النظام على الكلام — حاول مرة أخرى.")

        except sr.UnknownValueError:
            return STTResult.failure(
                "[STT] لم يُفهَم الكلام — تكلَّم بوضوح وقرب من الميكروفون."
            )
        except sr.RequestError as exc:
            return STTResult.failure(
                f"[STT] تعذّر الاتصال بخدمة Google STT: {exc} (تأكد من الإنترنت)"
            )
        except Exception as exc:
            return STTResult.failure(f"[STT] خطأ أثناء التعرف: {exc}")

    # ------------------------------------------------------------------
    # Context Manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "ArabicSTT":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.stop_listening()
        return False


# ---------------------------------------------------------------------------
# اختبار سريع عند تشغيل الملف مباشرةً
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    print("=== Wesal AI — اختبار وحدة STT ===")
    print("تنبيه: سيتم إرسال الصوت إلى خدمة Google STT للتعرف عليه.\n")

    stt = ArabicSTT(
        language="ar-EG",
        energy_threshold=300,
        pause_threshold=0.8,
        timeout=5.0,
        phrase_time_limit=10.0,
        cloud_consent=True,
    )

    print("1. اختبار الاستماع المفرد (listen_once):")
    res = stt.listen_once()
    if res.success:
        print(f"   النص  : {res.text} ({res.confidence:.0%})")
    else:
        print(f"   فشل   : {res.error}")

    print("\n2. اختبار الاستماع المستمر لمدة 10 ثوانٍ:")

    def handle_result(r: STTResult) -> None:
        if r.success:
            print(f"   [Streaming] {r.text} ({r.confidence:.0%})")
        else:
            print(f"   [Streaming Error] {r.error}")

    stt.on_result = handle_result
    if stt.start_listening():
        time.sleep(10)
        stt.stop_listening()

    print("\n=== انتهى الاختبار ===")
