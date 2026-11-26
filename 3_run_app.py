"""
3_run_app.py
============
نقطة تشغيل Wesal AI — التواصل ثنائي الاتجاه في الوقت الفعلي.

الوضع الافتراضي: الكاميرا تترجم لغة الإشارة المصرية (28 حرفاً) إلى نص وصوت.
                 الميكروفون يستمع للشخص المتحدث ويعرض كلامه نصاً على الشاشة.

مفاتيح التحكم أثناء التشغيل:
  Q           — الخروج
  C           — مسح النص المتكوّن من الإشارات
  Space       — إضافة مسافة
  Backspace   — حذف آخر حرف
  T           — تشغيل/إيقاف Auto-Speak (TTS) لنص الإشارة
  S           — تشغيل/إيقاف الاستماع بالميكروفون (STT)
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
# تحويل أسماء المجلدات ↔ الحروف العربية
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
    """حاوية thread-safe لحالة التطبيق الكاملة."""

    def __init__(self):
        self._lock = threading.Lock()

        # --- نص الإشارات ---
        self.sign_text: str = ""             # النص المتراكم من إشارات اليد
        self.last_spoken_sign: str = ""      # آخر نص نُطق بالتزامن مع الإشارة

        # --- نص الكلام (STT) ---
        self.stt_text: str = ""              # آخر جملة حوّلها STT
        self.stt_status: str = ""           # حالة STT (للعرض)

        # --- تبديلات ---
        self.tts_enabled: bool = True        # هل يُنطق نص الإشارة تلقائياً؟
        self.stt_enabled: bool = False       # هل الاستماع نشط؟ (يفعّله المستخدم بـ S)

    # --- Setters آمنة ---

    def set_sign_text(self, text: str):
        with self._lock:
            self.sign_text = text

    def get_sign_text(self) -> str:
        with self._lock:
            return self.sign_text

    def set_stt_text(self, text: str):
        with self._lock:
            self.stt_text = text

    def get_stt_text(self) -> str:
        with self._lock:
            return self.stt_text

    def set_stt_status(self, status: str):
        with self._lock:
            self.stt_status = status

    def get_stt_status(self) -> str:
        with self._lock:
            return self.stt_status


# ---------------------------------------------------------------------------
# دالة callback لـ STT — تُستدعى من الخيط الخلفي
# ---------------------------------------------------------------------------

def _make_stt_callback(state: AppState, tts: ArabicTTS):
    """
    تُنشئ callback يُنفَّذ في خيط STT الخلفي عند وصول جملة جديدة.
    النتيجة تُخزَّن في AppState للعرض في الحلقة الرئيسية (OpenCV-safe).
    """
    def on_stt_result(result: STTResult) -> None:
        if result.success and result.text:
            state.set_stt_text(result.text)
            state.set_stt_status(f"STT ({result.confidence:.0%}): {result.text}")
            # TTS ينطق كلام الشخص المتحدث بصوت (للصم الذي يرى الشاشة)
            # → لا نُشغّله افتراضياً حتى لا يتعارض مع صوت الإشارة
        else:
            state.set_stt_status(f"[STT] {result.error}" if result.error else "")
    return on_stt_result


# ---------------------------------------------------------------------------
# رسم معلومات الصوت على الإطار
# ---------------------------------------------------------------------------

def _draw_audio_overlay(frame, state: AppState, stt_active: bool):
    """يرسم شريط المعلومات الصوتية في الجزء السفلي من الإطار."""
    h, w = frame.shape[:2]

    # خلفية شبه شفافة للشريط السفلي
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # حالة STT
    stt_label = "STT: ON  [S to OFF]" if stt_active else "STT: OFF [S to ON]"
    stt_color = (0, 220, 0) if stt_active else (100, 100, 100)
    cv2.putText(frame, stt_label, (10, h - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, stt_color, 1)

    # آخر جملة STT (مقتصرة لتناسب الشاشة)
    stt_text = state.get_stt_text()
    if stt_text:
        display = stt_text if len(stt_text) <= 40 else stt_text[:37] + "..."
        cv2.putText(frame, f"Speaker: {display}", (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    # مفاتيح التحكم السريع
    cv2.putText(frame, "Q:Quit  C:Clear  T:TTS  S:STT  R:Read",
                (10, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)


# ---------------------------------------------------------------------------
# الحلقة الرئيسية
# ---------------------------------------------------------------------------

def run_realtime():
    # --- التحقق من وجود الموديل ---
    model_path = os.path.join("saved_models", "letters_model.pkl")
    if not os.path.exists(model_path):
        print("[Error] Model file not found!")
        print("Run:  python 2_train_model.py  first.")
        return

    # --- تهيئة المكوّنات الأساسية ---
    clf = StaticSignClassifier()
    clf.model = StaticSignClassifier.load(model_path)

    try:
        extractor = HandExtractor(static_mode=False)
    except RuntimeError as error:
        print(f"[Error] {error}")
        return

    state = AppState()

    # --- تهيئة TTS ---
    try:
        tts = ArabicTTS(voice="ar-EG-SalmaNeural", auto_speak=state.tts_enabled)
    except Exception as exc:
        print(f"[Warning] TTS غير متاح: {exc}")
        tts = None

    # --- تهيئة STT ---
    try:
        stt = ArabicSTT(
            language="ar-EG",
            energy_threshold=300,
            pause_threshold=0.8,
            timeout=None,           # انتظار غير محدود داخل الخيط الخلفي
            phrase_time_limit=12.0,
            on_result=_make_stt_callback(state, tts),
        )
        stt_available = True
    except ImportError as exc:
        print(f"[Warning] STT غير متاح: {exc}")
        stt = None
        stt_available = False

    with extractor:
        dedup = Deduplicator(
            stability_threshold=15,
            release_threshold=5,
            confidence_threshold=0.65,
        )

        cap = cv2.VideoCapture(0)

        try:
            print("=" * 50)
            print("       Wesal AI — تواصل ثنائي الاتجاه")
            print("=" * 50)
            print("Q: خروج | C: مسح | Space: مسافة | Backspace: حذف")
            print("T: تشغيل/إيقاف TTS | S: تشغيل/إيقاف STT | R: نطق STT")
            print("=" * 50)

            last_printed_text = ""
            last_sign_word = ""   # آخر كلمة أُرسلت للـ TTS

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                # ================================================================
                # 1. استخراج ميزات اليد والتصنيف
                # ================================================================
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

                # ================================================================
                # 2. تحديث النص المتراكم + TTS للكلمة الكاملة
                # ================================================================
                current_text = dedup.get_text()
                state.set_sign_text(current_text)

                if current_text != last_printed_text:
                    print(f"\rالكلمة المتكونة: {current_text}       ", end="", flush=True)
                    last_printed_text = current_text

                # نطق الكلمة عند وصول مسافة (أي اكتمال كلمة)
                if tts and current_text.endswith(" "):
                    words = current_text.strip().split()
                    if words:
                        last_word = words[-1]
                        if last_word != last_sign_word:
                            tts.speak(last_word)
                            last_sign_word = last_word

                # ================================================================
                # 3. رسم واجهة OpenCV
                # ================================================================
                # تحويل تسلسل الحروف للعرض باللغة الإنجليزية (OpenCV لا يدعم العربية)
                english_seq = " ".join(
                    ARABIC_TO_FOLDER.get(ch, ch) for ch in current_text
                )

                # السطر 1: التنبؤ المباشر
                cv2.putText(
                    frame, f"Live: {display_text}",
                    (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3,
                )

                # السطر 2: التسلسل المتراكم
                cv2.putText(
                    frame, f"Seq: {english_seq}",
                    (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
                )

                # السطر 3: حالة TTS
                tts_state = "TTS: ON" if (tts and tts.auto_speak) else "TTS: OFF"
                tts_color = (0, 200, 0) if (tts and tts.auto_speak) else (100, 100, 100)
                cv2.putText(
                    frame, tts_state,
                    (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tts_color, 2,
                )

                # الشريط السفلي (STT)
                _draw_audio_overlay(frame, state, state.stt_enabled)

                cv2.imshow("Wesal AI — Bidirectional", frame)

                # ================================================================
                # 4. معالجة مفاتيح لوحة المفاتيح
                # ================================================================
                key = cv2.waitKey(1) & 0xFF

                # Q — الخروج
                if key == ord("q"):
                    break

                # C — مسح النص
                elif key == ord("c"):
                    dedup.clear()
                    last_printed_text = ""
                    last_sign_word = ""
                    state.set_sign_text("")
                    print("\rتم مسح النص بالكامل!             ", end="", flush=True)

                # Space — مسافة + نطق الكلمة الحالية
                elif key == ord(" "):
                    word_before = dedup.get_text().strip().split()
                    dedup.add_space()
                    if tts and word_before:
                        tts.speak(word_before[-1])
                        last_sign_word = word_before[-1]

                # Backspace — حذف آخر حرف
                elif key in (8, 127):
                    dedup.backspace()

                # T — تبديل TTS
                elif key == ord("t"):
                    if tts:
                        tts.toggle_auto_speak()
                        state.tts_enabled = tts.auto_speak
                    else:
                        print("\n[Warning] TTS غير متاح.")

                # S — تبديل STT (تشغيل/إيقاف الميكروفون)
                elif key == ord("s"):
                    if not stt_available:
                        print("\n[Warning] STT غير متاح — تأكد من تثبيت SpeechRecognition و pyaudio.")
                    elif stt is not None:
                        if state.stt_enabled:
                            stt.stop_listening()
                            state.stt_enabled = False
                            state.set_stt_status("")
                            print("\n[STT] تم إيقاف الاستماع.")
                        else:
                            stt.start_listening()
                            state.stt_enabled = True
                            print("\n[STT] بدأ الاستماع من الميكروفون...")

                # R — نطق آخر جملة STT بالصوت
                elif key == ord("r"):
                    stt_text = state.get_stt_text()
                    if tts and stt_text:
                        tts.speak(stt_text, force=True)
                        print(f"\n[TTS] ينطق: {stt_text}")
                    elif not stt_text:
                        print("\n[Info] لا توجد جملة STT لنطقها بعد.")

        finally:
            # ================================================================
            # 5. إغلاق آمن لجميع الموارد
            # ================================================================
            print("\n[App] جارٍ الإغلاق...")

            # إيقاف STT أولاً (خيط خلفي)
            if stt and state.stt_enabled:
                stt.stop_listening()

            # إيقاف TTS (ننتظر انتهاء الكلام الحالي)
            if tts:
                tts.stop(wait_for_queue=False)

            # تحرير الكاميرا
            cap.release()
            cv2.destroyAllWindows()

        print(f"\nNص الإشارة النهائي : {dedup.get_text()}")
        print(f"آخر جملة STT       : {state.get_stt_text()}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_realtime()
