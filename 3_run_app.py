"""
3_run_app.py
============
نقطة تشغيل Wesal AI — التواصل ثنائي الاتجاه في الوقت الفعلي.

مفاتيح التحكم أثناء التشغيل:
  Q           — الخروج
  C           — مسح النص المتكوّن من الإشارات
  Space       — إضافة مسافة ونطق الكلمة المكتملة
  Backspace   — حذف آخر حرف
  T           — تشغيل/إيقاف Auto-Speak (TTS) لنص الإشارة
  S           — تشغيل/إيقاف الاستماع بالميكروفون (STT - يرسل الصوت لـ Google STT)
  R           — قراءة آخر جملة STT بالصوت (TTS)
"""

import os
import threading
import cv2

from src.vision.hand_extractor import HandExtractor
from src.models.static_classifier import StaticSignClassifier
from src.nlp.deduplicator import Deduplicator
from src.audio.tts import ArabicTTS
from src.audio.stt import ArabicSTT, STTResult


# ---------------------------------------------------------------------------
# تحويل أسماء المجلدات ↔ الحروف العربية (28 حرفاً)
# ---------------------------------------------------------------------------

FOLDER_TO_ARABIC = {
    "alef": "أ", "baa": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "haa": "ح", "khaa": "خ", "dal": "د", "thal": "ذ", "raa": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "sad": "ص", "dad": "ض",
    "tah": "ط", "zah": "ظ", "ain": "ع", "ghain": "غ", "faa": "ف",
    "qaf": "ق", "kaf": "ك", "lam": "ل", "meem": "م", "noon": "ن",
    "heh": "هـ", "waw": "و", "yaa": "ي",
}

ARABIC_TO_FOLDER = {v: k for k, v in FOLDER_TO_ARABIC.items()}


# ---------------------------------------------------------------------------
# AppState — حالة التطبيق المشتركة بين الخيوط
# ---------------------------------------------------------------------------

class AppState:
    """حاوية thread-safe لحالة التطبيق بين خيط الكاميرا وخيط الصوت."""

    def __init__(self):
        self._lock = threading.Lock()
        self.sign_text: str = ""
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


# ---------------------------------------------------------------------------
# دالة callback لـ STT — تُستدعى من الخيط الخلفي
# ---------------------------------------------------------------------------

def _make_stt_callback(state: AppState):
    """إنشاء callback آمن للخيوط لتحديث حالة STT عند وصول نتيجة أو خطأ."""

    def on_stt_result(result: STTResult) -> None:
        if result.success and result.text:
            state.set_stt_result(
                text=result.text,
                status=f"[STT {result.confidence:.0%}] المتحدث: {result.text}",
                is_error=False,
            )
        else:
            err_msg = result.error or "[STT] لم يتم التعرف على الكلام."
            state.set_stt_result(text=None, status=err_msg, is_error=True)

    return on_stt_result


# ---------------------------------------------------------------------------
# رسم شريط المعلومات الصوتية على الإطار (ASCII فقط لتجنب علامات ??? في OpenCV)
# ---------------------------------------------------------------------------

def _draw_audio_overlay(
    frame,
    stt_active: bool,
    has_stt_text: bool,
    stt_has_error: bool,
) -> None:
    """يرسم شريط حالة الصوت أسفل الإطار بنصوص ASCII واضحة."""
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # السطر 1: حالة الميكروفون
    stt_label = "STT: ON  [S: OFF]" if stt_active else "STT: OFF [S: ON]"
    stt_color = (0, 220, 0) if stt_active else (140, 140, 140)
    cv2.putText(
        frame, stt_label, (10, h - 55),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, stt_color, 1,
    )

    # السطر 2: حالة آخر جملة أو خطأ (النص العربي يُطبع كاملاً في الـ Terminal)
    if stt_has_error:
        status_line = "Speaker: STT Error (check console)"
        status_color = (0, 140, 255)
    elif has_stt_text:
        status_line = "Speaker: Arabic text in console [R: Read]"
        status_color = (0, 255, 255)
    else:
        status_line = "Speaker: Waiting..."
        status_color = (180, 180, 180)

    cv2.putText(
        frame, status_line, (10, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 1,
    )

    # السطر 3: اختصارات التحكم
    cv2.putText(
        frame, "Q:Quit  C:Clear  Space:Word  T:TTS  S:STT  R:Read",
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1,
    )


# ---------------------------------------------------------------------------
# الحلقة الرئيسية
# ---------------------------------------------------------------------------

def run_realtime():
    model_path = os.path.join("saved_models", "letters_model.pkl")
    if not os.path.exists(model_path):
        print("[Error] Model file not found!")
        print("Run: python 2_train_model.py first.")
        return

    clf = StaticSignClassifier()
    clf.model = StaticSignClassifier.load(model_path)

    try:
        extractor = HandExtractor(static_mode=False)
    except RuntimeError as error:
        print(f"[Error] {error}")
        return

    with extractor:
        state = AppState()

        # تهيئة TTS داخل سياق extractor لضمان تحرير الموارد عند أي خطأ
        try:
            tts = ArabicTTS(voice="ar-EG-SalmaNeural", auto_speak=state.tts_enabled)
        except Exception as exc:
            print(f"[Warning] TTS غير متاح: {exc}")
            tts = None

        # تهيئة STT بموافقة مبدئية False (تُمنح فقط عند ضغط المستخدم على S)
        try:
            stt = ArabicSTT(
                language="ar-EG",
                energy_threshold=300,
                pause_threshold=0.8,
                timeout=None,
                phrase_time_limit=12.0,
                on_result=_make_stt_callback(state),
                cloud_consent=False,
            )
            stt_available = True
        except Exception as exc:
            print(f"[Warning] STT غير متاح: {exc}")
            stt = None
            stt_available = False

        dedup = Deduplicator(
            stability_threshold=15,
            release_threshold=5,
            confidence_threshold=0.65,
        )

        cap = cv2.VideoCapture(0)

        try:
            print("=" * 56)
            print("       Wesal AI — تواصل ثنائي الاتجاه")
            print("=" * 56)
            print("Q: خروج | C: مسح | Space: مسافة ونطق الكلمة | Backspace: حذف")
            print("T: تشغيل/إيقاف TTS | S: تشغيل/إيقاف STT (Google STT) | R: نطق STT")
            print("=" * 56)

            last_printed_text = ""
            prev_text = ""
            last_printed_stt_status = ""

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                # 1. استخراج ميزات اليد والتصنيف
                features = extractor.extract_normalized(frame)

                display_text = "No Hand"
                color = (0, 0, 255)

                if features is not None:
                    pred_folder, conf = clf.predict_with_confidence(features)
                    arabic_char = FOLDER_TO_ARABIC.get(pred_folder, pred_folder)
                    dedup.update(arabic_char, conf)

                    if conf >= 0.65:
                        display_text = f"{pred_folder.upper()} ({conf * 100:.0f}%)"
                        color = (0, 255, 0)
                    else:
                        display_text = f"Uncertain ({conf * 100:.0f}%)"
                        color = (0, 165, 255)
                else:
                    dedup.update(None)

                # 2. تحديث النص المتراكم ونطق الكلمة مرة واحدة عند اكتمالها بمسافة
                current_text = dedup.get_text()
                state.set_sign_text(current_text)

                if current_text != last_printed_text:
                    print(f"\rالكلمة المتكونة: {current_text}       ", end="", flush=True)
                    last_printed_text = current_text

                if tts and current_text.endswith(" ") and not prev_text.endswith(" "):
                    words = current_text.strip().split()
                    if words:
                        tts.speak(words[-1])

                prev_text = current_text

                # طباعة أي نتيجة أو خطأ جديد من STT في الـ Terminal فور وصوله
                stt_text, stt_status, stt_has_error = state.get_stt_snapshot()
                if stt_status and stt_status != last_printed_stt_status:
                    print(f"\n{stt_status}", flush=True)
                    last_printed_stt_status = stt_status

                # 3. رسم واجهة OpenCV
                english_seq = " ".join(
                    ARABIC_TO_FOLDER.get(ch, ch) for ch in current_text
                )

                cv2.putText(
                    frame, f"Live: {display_text}",
                    (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3,
                )
                cv2.putText(
                    frame, f"Seq: {english_seq}",
                    (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
                )

                tts_on = bool(tts and tts.auto_speak)
                tts_state = "TTS: ON" if tts_on else "TTS: OFF"
                tts_color = (0, 200, 0) if tts_on else (140, 140, 140)
                cv2.putText(
                    frame, tts_state,
                    (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tts_color, 2,
                )

                stt_active = bool(stt and stt.is_listening)
                _draw_audio_overlay(
                    frame,
                    stt_active=stt_active,
                    has_stt_text=bool(stt_text),
                    stt_has_error=stt_has_error,
                )

                cv2.imshow("Wesal AI - Bidirectional", frame)

                # 4. معالجة مفاتيح لوحة المفاتيح
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):
                    dedup.clear()
                    last_printed_text = ""
                    prev_text = ""
                    state.set_sign_text("")
                    print("\rتم مسح النص بالكامل!             ", end="", flush=True)

                elif key == ord(" "):
                    dedup.add_space()

                elif key in (8, 127):
                    dedup.backspace()

                elif key == ord("t"):
                    if tts:
                        tts.toggle_auto_speak()
                        state.tts_enabled = tts.auto_speak
                    else:
                        print("\n[Warning] TTS غير متاح.")

                elif key == ord("s"):
                    if not stt_available or stt is None:
                        print(
                            "\n[Warning] STT غير متاح — تأكد من تثبيت SpeechRecognition و pyaudio."
                        )
                    elif stt.is_listening:
                        stt.stop_listening()
                        state.clear_stt_status()
                        print("\n[STT] تم إيقاف الاستماع.")
                    else:
                        # ضغط المستخدم على S يُعدّ موافقة صريحة على تفعيل المايك وGoogle STT
                        stt.set_cloud_consent(True)
                        if stt.start_listening():
                            print("\n[STT] بدأ الاستماع من الميكروفون (Google STT)...")

                elif key == ord("r"):
                    latest_stt, _, _ = state.get_stt_snapshot()
                    if tts and latest_stt:
                        tts.speak(latest_stt, force=True)
                        print(f"\n[TTS] ينطق: {latest_stt}")
                    elif not latest_stt:
                        print("\n[Info] لا توجد جملة STT لنطقها بعد.")

        finally:
            # 5. إغلاق آمن ومضمون لجميع الموارد
            print("\n[App] جارٍ الإغلاق...")

            if stt is not None:
                try:
                    stt.stop_listening()
                except Exception:
                    pass

            if tts is not None:
                try:
                    tts.stop(wait_for_queue=False)
                except Exception:
                    pass

            cap.release()
            cv2.destroyAllWindows()

        final_stt, _, _ = state.get_stt_snapshot()
        print(f"\nنص الإشارة النهائي : {dedup.get_text()}")
        print(f"آخر جملة STT       : {final_stt}")


if __name__ == "__main__":
    run_realtime()
