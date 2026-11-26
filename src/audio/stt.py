"""
stt.py
======
وحدة تحويل الكلام إلى نص عربي (Speech-to-Text) لمشروع Wesal AI.

تدعم هذه الوحدة:
- التعرف على الكلام العربي من الميكروفون أو من ملف صوتي.
- توفير درجة ثقة (confidence) اختيارية مع كل نتيجة.
- وضع Streaming عبر callback لدمج النتيجة مباشرةً في الواجهة.
- Fallback تلقائي لمحرك Google STT المجاني (بدون مفتاح API).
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
    _SR_AVAILABLE = False

# ---------------------------------------------------------------------------
# حزمة pyaudio — مطلوبة لالتقاط صوت الميكروفون
# (تثبيت: pip install pyaudio  أو  pip install pipwin && pipwin install pyaudio على Windows)
# ---------------------------------------------------------------------------
try:
    import pyaudio  # noqa: F401 — نتحقق فقط من وجودها
    _PYAUDIO_AVAILABLE = True
except ImportError:
    _PYAUDIO_AVAILABLE = False


# ---------------------------------------------------------------------------
# STTResult — حاوية مخرجات التعرف
# ---------------------------------------------------------------------------

@dataclass
class STTResult:
    """نتيجة عملية التعرف على الكلام."""

    text: str
    """النص العربي المُتعرَّف عليه (فارغ عند الفشل)."""

    confidence: float = 1.0
    """درجة الثقة بين 0.0 و 1.0 (تُرجَع كـ 1.0 إذا لم تتوفرها الواجهة)."""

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
    يدعم الاستماع من الميكروفون أو من ملف WAV/Audio.

    Parameters
    ----------
    language : str
        رمز اللغة المُستخدَم (افتراضياً ``"ar-EG"`` للعربية المصرية).
    energy_threshold : int
        حساسية الميكروفون لاكتشاف بداية الكلام (200–4000).
        قيمة أعلى = يتجاهل الضوضاء الخفيفة.
    pause_threshold : float
        الصمت بالثواني الذي يُعدّ نهاية الجملة (افتراضياً 0.8 ثانية).
    timeout : float | None
        أقصى وقت انتظار لبداية الكلام بالثواني (None = انتظار غير محدود).
    phrase_time_limit : float | None
        أقصى مدة لالتقاط جملة واحدة بالثواني (None = غير محدود).
    on_result : callable | None
        callback يُستدعى تلقائياً بكل ``STTResult`` جديدة (للـ Streaming mode).

    Examples
    --------
    >>> stt = ArabicSTT()
    >>> result = stt.listen_once()          # من الميكروفون
    >>> print(result.text, result.confidence)

    >>> result = stt.transcribe_file("audio.wav")   # من ملف
    >>> print(result.text)
    """

    def __init__(
        self,
        language: str = "ar-EG",
        energy_threshold: int = 300,
        pause_threshold: float = 0.8,
        timeout: Optional[float] = 5.0,
        phrase_time_limit: Optional[float] = 10.0,
        on_result: Optional[Callable[[STTResult], None]] = None,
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

        # إعداد المُعرِّف
        self._recognizer = sr.Recognizer()
        self._recognizer.energy_threshold = energy_threshold
        self._recognizer.pause_threshold = pause_threshold
        self._recognizer.dynamic_energy_threshold = True  # يُكيِّف مستوى الضوضاء تلقائياً

        # متغيرات الخيط الخلفي
        self._listening = False
        self._stop_event = threading.Event()
        self._result_queue: queue.Queue[STTResult] = queue.Queue()
        self._bg_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # الاستماع المُتزامن — listen_once
    # ------------------------------------------------------------------

    def listen_once(self) -> STTResult:
        """
        التقاط جملة واحدة من الميكروفون وتحويلها إلى نص (مُتزامن/blocking).

        يفتح الميكروفون فقط عند الاستدعاء ويُغلقه فور الانتهاء.

        Returns
        -------
        STTResult
            نتيجة التعرف مع النص والثقة، أو رسالة خطأ عند الفشل.
        """
        if not _PYAUDIO_AVAILABLE:
            return STTResult.failure(
                "[STT] مكتبة 'pyaudio' غير مثبتة.\n"
                "شغّل: pip install pyaudio"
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
        """
        تحويل ملف صوتي (WAV / AIFF / FLAC) إلى نص عربي.

        Parameters
        ----------
        file_path : str
            المسار الكامل للملف الصوتي.

        Returns
        -------
        STTResult
        """
        if not os.path.isfile(file_path):
            return STTResult.failure(f"[STT] الملف غير موجود: {file_path}")

        try:
            with sr.AudioFile(file_path) as source:
                audio = self._recognizer.record(source)
            return self._recognize(audio)
        except Exception as exc:
            return STTResult.failure(f"[STT] تعذّر قراءة الملف الصوتي: {exc}")

    # ------------------------------------------------------------------
    # الاستماع المستمر (Streaming) — start_listening / stop_listening
    # ------------------------------------------------------------------

    def start_listening(self) -> None:
        """
        بدء الاستماع المستمر من الميكروفون في خيط خلفي (non-blocking).

        كل نتيجة تُرسَل تلقائياً إلى ``self.on_result`` إذا كانت مُعرَّفة،
        وتُخزَّن أيضاً في ``self._result_queue`` للاستخدام اليدوي.

        يفتح الميكروفون فقط بعد استدعاء هذه الدالة.
        """
        if not _PYAUDIO_AVAILABLE:
            print(
                "[STT Warning] مكتبة 'pyaudio' غير مثبتة — "
                "لا يمكن الاستماع من الميكروفون.\n"
                "شغّل: pip install pyaudio"
            )
            return

        if self._listening:
            print("[STT] الاستماع المستمر يعمل بالفعل.")
            return

        self._stop_event.clear()
        self._listening = True
        self._bg_thread = threading.Thread(
            target=self._streaming_loop, daemon=True, name="ArabicSTT-Stream"
        )
        self._bg_thread.start()
        print("[STT] بدأ الاستماع المستمر في الخلفية...")

    def stop_listening(self) -> None:
        """إيقاف الاستماع المستمر والانتظار حتى ينتهي الخيط الخلفي."""
        if not self._listening:
            return
        self._stop_event.set()
        self._listening = False
        if self._bg_thread and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=3.0)
        print("[STT] تم إيقاف الاستماع المستمر.")

    def get_result(self, block: bool = False, timeout: float = 1.0) -> Optional[STTResult]:
        """
        استرجاع أحدث نتيجة من القائمة الداخلية.

        Parameters
        ----------
        block : bool
            إذا True، انتظر حتى تتوفر نتيجة (مُقيَّد بـ timeout).
        timeout : float
            أقصى وقت انتظار بالثواني.

        Returns
        -------
        STTResult أو None إذا لم تتوفر نتيجة.
        """
        try:
            return self._result_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    # ------------------------------------------------------------------
    # الدوال الداخلية الخاصة
    # ------------------------------------------------------------------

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
                            timeout=1.0,            # وقت انتظار قصير لفحص stop_event
                            phrase_time_limit=self.phrase_time_limit,
                        )
                        result = self._recognize(audio)
                        self._result_queue.put(result)
                        if self.on_result:
                            self.on_result(result)

                    except sr.WaitTimeoutError:
                        # لم يُكتشَف كلام في هذه الدورة — تابع الاستماع
                        continue

        except OSError as exc:
            err = STTResult.failure(f"[STT] تعذّر فتح الميكروفون: {exc}")
            self._result_queue.put(err)
            if self.on_result:
                self.on_result(err)
        except Exception as exc:
            err = STTResult.failure(f"[STT] خطأ في خيط الاستماع: {exc}")
            self._result_queue.put(err)
            if self.on_result:
                self.on_result(err)
        finally:
            self._listening = False

    def _recognize(self, audio: "sr.AudioData") -> STTResult:
        """
        إرسال بيانات الصوت إلى Google Speech Recognition (مجانية، بدون مفتاح)
        وإرجاع النتيجة كـ STTResult.

        لا يُرسَل أي صوت دون موافقة المستخدم (الموافقة ضمنية عند استدعاء
        ``listen_once`` أو ``start_listening``).
        """
        try:
            # Google STT المجانية — ترجع dict عند show_all=True
            response = self._recognizer.recognize_google(
                audio,
                language=self.language,
                show_all=True,
            )

            # استخراج النص والثقة من الاستجابة
            if isinstance(response, dict) and "alternative" in response:
                alternatives = response["alternative"]
                if alternatives:
                    best = alternatives[0]
                    text: str = best.get("transcript", "").strip()
                    confidence: float = float(best.get("confidence", 1.0))
                    if text:
                        print(f"[STT] تم التعرف: «{text}» (ثقة: {confidence:.0%})")
                        return STTResult(text=text, confidence=confidence)

            return STTResult.failure("[STT] لم يتعرف النظام على الكلام — حاول مرة أخرى.")

        except sr.UnknownValueError:
            return STTResult.failure(
                "[STT] لم يُفهَم الكلام — تكلَّم بوضوح وقرب من الميكروفون."
            )
        except sr.RequestError as exc:
            return STTResult.failure(
                f"[STT] تعذّر الاتصال بخدمة Google STT: {exc}\n"
                "تأكد من اتصال الإنترنت."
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

    print("=== Wesal AI — اختبار وحدة STT ===\n")

    stt = ArabicSTT(
        language="ar-EG",
        energy_threshold=300,
        pause_threshold=0.8,
        timeout=5.0,
        phrase_time_limit=10.0,
    )

    # --- اختبار 1: استماع مفرد ---
    print("1. اختبار الاستماع المفرد (listen_once):")
    result = stt.listen_once()
    if result.success:
        print(f"   النص   : {result.text}")
        print(f"   الثقة  : {result.confidence:.0%}")
    else:
        print(f"   فشل    : {result.error}")

    print()

    # --- اختبار 2: استماع مستمر لمدة 10 ثوانٍ ---
    print("2. اختبار الاستماع المستمر لمدة 10 ثوانٍ:")

    def handle_result(r: STTResult) -> None:
        if r.success:
            print(f"   [Streaming] {r.text}  ({r.confidence:.0%})")
        else:
            print(f"   [Streaming Error] {r.error}")

    stt.on_result = handle_result
    stt.start_listening()
    time.sleep(10)
    stt.stop_listening()

    print("\n=== انتهى الاختبار ===")
