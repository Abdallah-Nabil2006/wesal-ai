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
from functools import lru_cache
import threading
import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    import arabic_reshaper
    from bidi.algorithm import get_display
    _ARABIC_RENDERING_AVAILABLE = True
except ImportError:
    Image = ImageDraw = ImageFont = None
    arabic_reshaper = None
    get_display = None
    _ARABIC_RENDERING_AVAILABLE = False

from src.vision.hand_extractor import HandExtractor
from src.models.static_classifier import StaticSignClassifier
from src.nlp.deduplicator import Deduplicator
from src.audio.tts import ArabicTTS
from src.audio.stt import ArabicSTT, STTResult
from stability import LetterStabilizer


# ---------------------------------------------------------------------------
# تحويل أسماء المجلدات ↔ الحروف العربية (28 حرفاً)
# ---------------------------------------------------------------------------

FOLDER_TO_ARABIC = {
    "alef": "ا", "baa": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "haa": "ح", "khaa": "خ", "dal": "د", "thal": "ذ", "raa": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "sad": "ص", "dad": "ض",
    "tah": "ط", "zah": "ظ", "ain": "ع", "ghain": "غ", "faa": "ف",
    "qaf": "ق", "kaf": "ك", "lam": "ل", "meem": "م", "noon": "ن",
    "heh": "ه", "waw": "و", "yaa": "ي",
}

ARABIC_TO_FOLDER = {v: k for k, v in FOLDER_TO_ARABIC.items()}
WINDOW_NAME = "Wesal AI | Live Sign Language"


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
# واجهة OpenCV (نصوص ASCII لتجنب ظهور الحروف العربية كعلامات استفهام)
# ---------------------------------------------------------------------------

def _fit_overlay_text(
    text: str,
    max_width: int,
    font_scale: float,
    thickness: int,
    from_end: bool = False,
) -> str:
    """Keep overlay text within the frame while preserving useful context."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    if cv2.getTextSize(text, font, font_scale, thickness)[0][0] <= max_width:
        return text

    ellipsis = "..."
    prefix = ""
    if from_end and ": " in text:
        label, text = text.split(": ", 1)
        prefix = label + ": "
        prefix_width = cv2.getTextSize(prefix, font, font_scale, thickness)[0][0]
        max_width -= prefix_width
        if max_width <= cv2.getTextSize(ellipsis, font, font_scale, thickness)[0][0]:
            return _fit_overlay_text(
                prefix, max_width + prefix_width, font_scale, thickness
            )

    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        candidate = (
            ellipsis + text[-middle:]
            if from_end
            else text[:middle] + ellipsis
        )
        if cv2.getTextSize(candidate, font, font_scale, thickness)[0][0] <= max_width:
            low = middle
        else:
            high = middle - 1

    if low == 0:
        fitted = ellipsis
    else:
        fitted = ellipsis + text[-low:] if from_end else text[:low] + ellipsis
    return prefix + fitted


@lru_cache(maxsize=16)
def _load_arabic_font(font_size: int):
    """تحميل الخط العربي مرة واحدة وتخزينه في الذاكرة لتجنب بطء الـ FPS."""
    for font_path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ):
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_arabic_text(
    frame,
    text: str,
    box_left: int,
    box_top: int,
    box_right: int,
    box_bottom: int,
) -> bool:
    """يرسم النص العربي على منطقة الصندوق فقط (ROI) بأداء عالٍ."""
    if not _ARABIC_RENDERING_AVAILABLE or not text:
        return False

    h, w = frame.shape[:2]
    x1, y1 = max(0, box_left), max(0, box_top)
    x2, y2 = min(w, box_right), min(h, box_bottom)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 1 or box_height <= 1:
        return False

    roi = frame[y1:y2, x1:x2]
    image = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)

    display_text = get_display(arabic_reshaper.reshape(text))
    font_size = max(18, round(box_height * 0.62))
    font = _load_arabic_font(font_size)

    while font_size > 12:
        bbox = draw.textbbox((0, 0), display_text, font=font)
        if (bbox[2] - bbox[0]) <= box_width - 12:
            break
        font_size -= 2
        font = _load_arabic_font(font_size)

    bbox = draw.textbbox((0, 0), display_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    tx = max(4, box_width - text_w - 8)
    ty = max(0, (box_height - text_h) // 2 - bbox[1])
    draw.text((tx, ty), display_text, font=font, fill=(245, 248, 250))

    frame[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return True


def _draw_realtime_overlay(
    frame,
    hand_status: str,
    prediction: str,
    confidence: float,
    text_sequence: str,
    arabic_text: str,
    tts_active: bool,
    stt_active: bool,
    has_stt_text: bool,
    stt_has_error: bool,
) -> None:
    """Draw readable, resolution-aware status panels using OpenCV-safe text."""
    h, w = frame.shape[:2]
    scale = max(0.55, min(1.0, w / 960.0, h / 540.0))
    font_scale = max(0.42, 0.64 * scale)
    thickness = max(1, round(scale * 2))
    margin = max(8, round(14 * scale))
    top_height = min(h, round(122 * scale))
    bottom_height = min(max(0, h - top_height), round(136 * scale))
    for y1, y2 in ((0, top_height), (h - bottom_height, h)):
        if y2 > y1:
            panel = frame[y1:y2, :]
            overlay = panel.copy()
            cv2.rectangle(
                overlay, (0, 0), (w - 1, y2 - y1 - 1), (34, 20, 13), -1
            )
            cv2.addWeighted(overlay, 0.84, panel, 0.16, 0, panel)

    font = cv2.FONT_HERSHEY_SIMPLEX
    content_x = margin + round(12 * scale)

    def put_line(
        text: str,
        y: int,
        color: tuple,
        from_end: bool = False,
        x: int | None = None,
    ):
        x = content_x if x is None else x
        max_width = max(1, w - x - margin)
        visible_text = _fit_overlay_text(
            text, max_width, font_scale, thickness, from_end=from_end
        )
        cv2.putText(
            frame, visible_text, (x, max(1, min(h - 1, y))),
            font, font_scale, color, thickness, cv2.LINE_AA,
        )

    accent_x = margin
    cv2.line(
        frame,
        (accent_x, round(12 * scale)),
        (accent_x, min(top_height - 2, round(108 * scale))),
        (230, 202, 48),
        max(3, round(5 * scale)),
    )
    title_y = round(25 * scale)
    put_line("WESAL AI", title_y, (245, 248, 250))
    live_width = cv2.getTextSize("LIVE", font, font_scale, thickness)[0][0]
    live_x = max(content_x, w - margin - live_width)
    cv2.circle(
        frame,
        (max(content_x, live_x - round(10 * scale)), title_y - round(5 * scale)),
        max(3, round(4 * scale)),
        (116, 218, 91),
        -1,
    )
    put_line("LIVE", title_y, (116, 218, 91), x=live_x)
    status_colors = {
        "HAND DETECTED": (116, 218, 91),
        "UNCERTAIN": (40, 174, 255),
        "NO HAND": (95, 95, 242),
    }
    status_y = round(51 * scale)
    status_color = status_colors.get(hand_status, (235, 240, 245))
    cv2.circle(
        frame,
        (content_x + round(4 * scale), status_y - round(5 * scale)),
        max(3, round(4 * scale)),
        status_color,
        -1,
    )
    put_line(
        hand_status,
        status_y,
        status_color,
        x=content_x + round(13 * scale),
    )

    confidence = max(0.0, min(1.0, confidence))
    prediction_line = (
        f"SIGN: {prediction.upper()} | CONFIDENCE: {confidence:.0%}"
        if prediction
        else "SIGN: -- | CONFIDENCE: --"
    )
    put_line(prediction_line, round(77 * scale), (235, 240, 245))

    bar_left = content_x
    bar_right = max(bar_left + 1, w - margin)
    bar_y = max(1, min(top_height - 1, round(92 * scale)))
    bar_height = max(2, round(6 * scale))
    cv2.rectangle(
        frame, (bar_left, max(0, bar_y - bar_height)), (bar_right, bar_y),
        (85, 90, 98), -1,
    )
    fill_right = bar_left + round((bar_right - bar_left) * confidence)
    if fill_right > bar_left:
        bar_color = (70, 220, 110) if confidence >= 0.65 else (0, 175, 255)
        cv2.rectangle(
            frame, (bar_left, max(0, bar_y - bar_height)), (fill_right, bar_y),
            bar_color, -1,
        )

    # OpenCV's Hershey fonts do not shape Arabic; show readable letter names.
    bottom_top = h - bottom_height
    text_box_top = bottom_top + round(4 * scale)
    text_box_bottom = bottom_top + round(48 * scale)
    audio_y = min(h - 1, bottom_top + round(72 * scale))
    command_y = min(h - 1, bottom_top + round(96 * scale))

    if not arabic_text:
        put_line("TEXT: --", bottom_top + round(30 * scale), (190, 195, 205))
    elif not _draw_arabic_text(
        frame, arabic_text, content_x, text_box_top, w - margin, text_box_bottom
    ):
        put_line(
            f"TEXT (FALLBACK): {text_sequence or '--'}",
            bottom_top + round(30 * scale),
            (255, 220, 80),
            from_end=True,
        )

    if stt_has_error:
        speaker_state = "STT ERROR"
        status_color = (0, 140, 255)
    elif has_stt_text:
        speaker_state = "SPEECH TEXT READY"
        status_color = (0, 220, 220)
    else:
        speaker_state = "SPEECH WAITING"
        status_color = (180, 180, 180)

    put_line(
        f"TTS: {'ON' if tts_active else 'OFF'} | "
        f"STT: {'ON' if stt_active else 'OFF'} | {speaker_state}",
        audio_y,
        status_color,
    )
    put_line(
        "Q: QUIT | C: CLEAR | SPACE: WORD | BACKSPACE: DELETE",
        command_y,
        (190, 195, 205),
    )
    put_line(
        "T: AUTOTTS | S: MICROPHONE | R: SPEAK SIGN",
        min(h - 1, command_y + round(22 * scale)),
        (190, 195, 205),
    )


def _create_app_window() -> None:
    """Create a resizable window without enabling fullscreen mode."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 720)


def _create_stability_controls() -> None:
    cv2.createTrackbar("Confidence %", WINDOW_NAME, 65, 100, lambda _: None)
    cv2.createTrackbar("Stable frames", WINDOW_NAME, 5, 30, lambda _: None)


def _letterbox_for_window(frame: np.ndarray) -> np.ndarray:
    """Fit the camera frame inside the current window without stretching it."""
    rect = cv2.getWindowImageRect(WINDOW_NAME)
    _, _, window_width, window_height = rect
    if window_width <= 0 or window_height <= 0:
        return frame

    frame_height, frame_width = frame.shape[:2]
    scale = min(window_width / frame_width, window_height / frame_height)
    new_width = max(1, round(frame_width * scale))
    new_height = max(1, round(frame_height * scale))
    resized = cv2.resize(
        frame, (new_width, new_height), interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((window_height, window_width, 3), dtype=np.uint8)
    left = (window_width - new_width) // 2
    top = (window_height - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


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

        dedup = Deduplicator(stability_threshold=1, release_threshold=1)
        stabilizer = LetterStabilizer()

        cap = cv2.VideoCapture(0)

        try:
            _create_app_window()
            _create_stability_controls()
            print("=" * 56)
            print("       Wesal AI — تواصل ثنائي الاتجاه")
            print("=" * 56)
            print("Q: خروج | C: مسح | Space: مسافة ونطق الكلمة | Backspace: حذف")
            print("T: TTS | S: STT | R: قراءة STT")
            print("=" * 56)

            last_printed_text = ""
            prev_text = ""
            last_printed_stt_status = ""

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                stabilizer.confidence_threshold = (
                    cv2.getTrackbarPos("Confidence %", WINDOW_NAME) / 100.0
                )
                stabilizer.stable_frames = max(
                    1, cv2.getTrackbarPos("Stable frames", WINDOW_NAME)
                )

                # 1. استخراج ميزات اليد والتصنيف
                features = extractor.extract_normalized(frame)

                hand_status = "NO HAND"
                pred_folder = ""
                conf = 0.0

                if features is not None:
                    pred_folder, conf = clf.predict_with_confidence(features)
                    arabic_char = FOLDER_TO_ARABIC.get(pred_folder, pred_folder)
                    committed = stabilizer.update(arabic_char, conf)
                    if committed is not None:
                        dedup.update(committed, 1.0)
                    elif conf < stabilizer.confidence_threshold:
                        dedup.update(None)

                    if conf >= stabilizer.confidence_threshold:
                        hand_status = "HAND DETECTED"
                    else:
                        hand_status = "UNCERTAIN"
                else:
                    stabilizer.reset()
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

                tts_on = bool(tts and tts.auto_speak)
                stt_active = bool(stt and stt.is_listening)
                _draw_realtime_overlay(
                    frame,
                    hand_status=hand_status,
                    prediction=pred_folder,
                    confidence=conf,
                    text_sequence=english_seq,
                    arabic_text=current_text,
                    tts_active=tts_on,
                    stt_active=stt_active,
                    has_stt_text=bool(stt_text),
                    stt_has_error=stt_has_error,
                )

                cv2.imshow(WINDOW_NAME, _letterbox_for_window(frame))

                # 4. معالجة مفاتيح لوحة المفاتيح
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):
                    dedup.clear()
                    stabilizer.reset()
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
                    sign_sentence = dedup.get_text().strip()
                    if tts and sign_sentence:
                        tts.speak(sign_sentence, force=True)
                        print(f"\n[TTS] ينطق الإشارة: {sign_sentence}")
                    elif not sign_sentence:
                        print("\n[Info] لا يوجد نص إشارة لنطقه بعد.")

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
