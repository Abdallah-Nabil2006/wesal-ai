"""
3_run_app.py
============
نقطة تشغيل Wesal AI — التواصل ثنائي الاتجاه في الوقت الفعلي.

مفاتيح التحكم أثناء التشغيل:
  Q           — الخروج
  M           — التبديل بين وضع الحروف (Letters) ووضع الكلمات (Words)
  C           — مسح النص المتكوّن من الإشارات
  Space       — إضافة مسافة ونطق الكلمة المكتملة
  Backspace   — حذف آخر حرف
  T           — تشغيل/إيقاف Auto-Speak (TTS) لنص الإشارة
  S           — تشغيل/إيقاف الاستماع بالميكروفون (STT - يرسل الصوت لـ Google STT)
  R           — قراءة آخر جملة STT أو آخر كلمة بالصوت (TTS)

خيارات سطر الأوامر:
  --preview out.png — يرسم الواجهة على إطار اختباري (بدون كاميرا) ويحفظها كصورة.
"""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import os
import pickle
import sys
import threading
import time
import cv2
import numpy as np

try:
    import joblib
except ImportError:
    joblib = None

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


# ---------------------------------------------------------------------------
# المسارات والثوابت الأساسية
# ---------------------------------------------------------------------------

MODEL_PATH = os.path.join("saved_models", "letters_model.pkl")
WORDS_MODEL_PATH = os.path.join("saved_models", "words_model.pkl")
HAND_LANDMARKER_PATH = os.path.join("saved_models", "hand_landmarker.task")
TRAIN_COMMAND = "python 2_train_model.py"
TRAIN_WORDS_COMMAND = "python 5_train_words.py"

WORD_SEQ_LEN = 30
WORD_FEATURE_DIM = 65
WORD_SLIDING_STRIDE = 6
WORD_MOTION_THRESHOLD = 0.015
WORD_SPEAK_COOLDOWN_S = 2.0
WORD_CONFIDENCE_THRESHOLD = 0.35

FOLDER_TO_ARABIC = {
    "alef": "ا", "baa": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "haa": "ح", "khaa": "خ", "dal": "د", "thal": "ذ", "raa": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "sad": "ص", "dad": "ض",
    "tah": "ط", "zah": "ظ", "ain": "ع", "ghain": "غ", "faa": "ف",
    "qaf": "ق", "kaf": "ك", "lam": "ل", "meem": "م", "noon": "ن",
    "heh": "ه", "waw": "و", "yaa": "ي",
}

WORD_TO_ARABIC = {
    "fever": "حمى",
    "good_evening": "مساء الخير",
    "good_morning": "صباح الخير",
    "goodbye": "مع السلامة",
    "headache": "صداع",
    "my_name": "اسمي",
    "no": "لا",
    "ok": "اه",
    "pain": "ألم",
    "salam": "السلام عليكم",
    "thank_you": "شكراً",
}

ARABIC_TO_FOLDER = {v: k for k, v in FOLDER_TO_ARABIC.items()}
WINDOW_NAME = "Wesal AI | Live Sign Language"

# مسار المشروع والخط العربي المرفق معه (لا يعتمد على خطوط الويندوز)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(PROJECT_ROOT, "assets", "fonts")
ARABIC_FONT_FILES = ("IBMPlexSansArabic-Regular.ttf", "IBMPlexSansArabic-Bold.ttf")

# ألوان الواجهة (BGR) — هادئة، وكل النصوص على لوحات غامقة لتظل مقروءة فوق أي خلفية
COLOR_PANEL = (34, 28, 24)
COLOR_TEXT = (242, 242, 238)
COLOR_TEXT_DIM = (170, 170, 166)
COLOR_ACCENT = (41, 107, 232)
COLOR_OK = (120, 205, 130)
COLOR_WARN = (60, 180, 235)
COLOR_BAD = (96, 96, 220)
COLOR_TRACK = (70, 66, 62)
STATUS_COLORS = {
    "HAND DETECTED": COLOR_OK,
    "UNCERTAIN": COLOR_WARN,
    "NO HAND": COLOR_BAD,
}


# ---------------------------------------------------------------------------
# شاشة / تقرير حالة المكونات قبل التشغيل
# ---------------------------------------------------------------------------

@dataclass
class ReadinessReport:
    """ملخص حالة المكونات المطلوبة لتشغيل Wesal AI."""
    model_ready: bool
    hand_landmarker_ready: bool
    camera_ready: bool
    nlp_ready: bool
    audio_ready: bool
    messages: list[str]
    words_model_ready: bool = False

    @property
    def can_run(self) -> bool:
        return self.model_ready and self.hand_landmarker_ready and self.camera_ready


def check_system_readiness(
    model_path: str = MODEL_PATH,
    landmarker_path: str = HAND_LANDMARKER_PATH,
    camera_index: int = 0,
    probe_camera: bool = True,
    words_model_path: str = WORDS_MODEL_PATH,
) -> ReadinessReport:
    """يفحص جاهزية الموديلات، MediaPipe، الكاميرا، NLP، وAudio ويعرض تقريراً واضحاً."""
    messages: list[str] = []

    model_ready = os.path.isfile(model_path)
    if model_ready:
        messages.append(f"[OK] نموذج الحروف موجود: {model_path}")
    else:
        messages.append(f"[MISSING] نموذج الحروف غير موجود ({model_path}).")
        messages.append(f"          شغّل الأمر التالي أولاً لتدريب وحفظ النموذج: {TRAIN_COMMAND}")

    words_model_ready = os.path.isfile(words_model_path)
    if words_model_ready:
        messages.append(f"[OK] نموذج الكلمات موجود: {words_model_path}")
    else:
        messages.append(f"[INFO] نموذج الكلمات غير موجود ({words_model_path}) — وضع الحروف متاح.")

    hand_landmarker_ready = os.path.isfile(landmarker_path)
    if hand_landmarker_ready:
        messages.append(f"[OK] نموذج MediaPipe موجود: {landmarker_path}")
    else:
        messages.append(f"[WARNING] نموذج MediaPipe غير موجود ({landmarker_path}).")

    nlp_ready = Deduplicator is not None
    messages.append(
        "[OK] خدمة NLP (إزالة التكرار وتشكيل النص) جاهزة."
        if nlp_ready
        else "[WARNING] خدمة NLP غير متاحة."
    )

    audio_ready = (ArabicTTS is not None) or (ArabicSTT is not None)
    messages.append(
        "[OK] وحدات الصوت (TTS / STT) متاحة للتهيئة."
        if audio_ready
        else "[WARNING] وحدات الصوت غير متاحة."
    )

    camera_ready = False
    if probe_camera:
        cap = cv2.VideoCapture(camera_index)
        try:
            if cap.isOpened():
                ret, _ = cap.read()
                camera_ready = bool(ret)
        finally:
            cap.release()

        if camera_ready:
            messages.append(f"[OK] الكاميرا (index={camera_index}) جاهزة وتعمل.")
        else:
            messages.append(f"[ERROR] تعذر فتح الكاميرا أو قراءة صورة منها (index={camera_index}).")
    else:
        camera_ready = True

    return ReadinessReport(
        model_ready=model_ready,
        hand_landmarker_ready=hand_landmarker_ready,
        camera_ready=camera_ready,
        nlp_ready=nlp_ready,
        audio_ready=audio_ready,
        messages=messages,
        words_model_ready=words_model_ready,
    )


def print_readiness_screen(report: ReadinessReport) -> None:
    """يطبع شاشة حالة واضحة للمستخدم العربي في الطرفية."""
    print("\n" + "=" * 62)
    print("         Wesal AI — شاشة فحص جاهزية النظام (System Status)")
    print("=" * 62)
    for line in report.messages:
        print(f"  {line}")
    print("=" * 62)


# ---------------------------------------------------------------------------
# تحميل وتشغيل موديل الكلمات والنافذة الزمنية
# ---------------------------------------------------------------------------

def _load_words_artifact(words_model_path: str = WORDS_MODEL_PATH):
    """يحمّل نموذج الكلمات المحفوظ مرة واحدة دون إسقاط التطبيق عند غيابه."""
    if not words_model_path or not os.path.isfile(words_model_path):
        return None
    if joblib is not None:
        try:
            return joblib.load(words_model_path)
        except Exception:
            pass
    with open(words_model_path, "rb") as fh:
        return pickle.load(fh)


def _extract_model_estimator(artifact):
    """يستخرج الـ estimator سواء كان الكائن موديل مباشر أو dict يحتوي عليه."""
    if artifact is None:
        return None
    if isinstance(artifact, dict):
        for key in ("pipeline", "model", "estimator", "classifier"):
            if key in artifact and artifact[key] is not None:
                return artifact[key]
    return artifact


def _build_word_frame_features(raw_features: np.ndarray | list[float] | None) -> np.ndarray | None:
    """يبني متجه فريم الكلمات بطول 65 ميزة من مخرجات HandExtractor بأمان."""
    if raw_features is None:
        return None
    arr = np.asarray(raw_features, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if arr.size == WORD_FEATURE_DIM:
        return arr
    if arr.size == 63:
        # 63 landmark values + wrist (x, y) + 0 motion placeholder until sequence diff
        return np.concatenate([arr, arr[:2]], dtype=np.float32)
    if arr.size > WORD_FEATURE_DIM:
        return arr[:WORD_FEATURE_DIM]
    padded = np.zeros(WORD_FEATURE_DIM, dtype=np.float32)
    padded[: arr.size] = arr
    return padded


class WordWindowTracker:
    """يجمع نافذة منزلقة (30x65) ويطلق التنبؤ عند اكتمال النافذة وتوفر الحركة."""

    def __init__(
        self,
        seq_len: int = WORD_SEQ_LEN,
        feature_dim: int = WORD_FEATURE_DIM,
        stride: int = WORD_SLIDING_STRIDE,
        motion_threshold: float = WORD_MOTION_THRESHOLD,
    ):
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.stride = max(1, stride)
        self.motion_threshold = motion_threshold
        self._buffer: deque[np.ndarray] = deque(maxlen=seq_len)
        self._frames_since_infer: int = 0
        self.last_word_label: str = ""
        self.last_word_arabic: str = ""
        self.last_confidence: float = 0.0
        self.status_note: str = "COLLECTING"

    def reset(self) -> None:
        self._buffer.clear()
        self._frames_since_infer = 0
        self.status_note = "COLLECTING"

    def _has_sufficient_motion(self, seq: np.ndarray) -> bool:
        if seq.shape[0] < 2:
            return False
        diffs = np.linalg.norm(np.diff(seq, axis=0), axis=1)
        return float(np.mean(diffs)) >= self.motion_threshold

    def push_and_maybe_predict(
        self,
        frame_features: np.ndarray | None,
        estimator,
    ) -> tuple[str, str, float, bool]:
        """
        يضيف فريم (65,) ويعيد (label, arabic_word, confidence, triggered_now).
        """
        if frame_features is None:
            self.status_note = "NO HAND"
            return self.last_word_label, self.last_word_arabic, self.last_confidence, False

        self._buffer.append(np.asarray(frame_features, dtype=np.float32).reshape(self.feature_dim))
        self._frames_since_infer += 1

        if len(self._buffer) < self.seq_len:
            self.status_note = f"BUFFERING {len(self._buffer)}/{self.seq_len}"
            return self.last_word_label, self.last_word_arabic, self.last_confidence, False

        seq = np.stack(self._buffer, axis=0).astype(np.float32)  # (30, 65)
        if not self._has_sufficient_motion(seq):
            self.status_note = "LOW MOTION"
            return self.last_word_label, self.last_word_arabic, self.last_confidence, False

        if self._frames_since_infer < self.stride and self.last_word_label:
            self.status_note = "READY"
            return self.last_word_label, self.last_word_arabic, self.last_confidence, False

        if estimator is None:
            self.status_note = "MODEL MISSING"
            return self.last_word_label, self.last_word_arabic, self.last_confidence, False

        self._frames_since_infer = 0
        batch = seq[np.newaxis, :, :]  # (1, 30, 65)

        confidence = 1.0
        if hasattr(estimator, "predict_proba"):
            probs = np.asarray(estimator.predict_proba(batch), dtype=np.float32)
            idx = int(np.argmax(probs[0]))
            confidence = float(probs[0, idx])
            classes = getattr(estimator, "classes_", None)
            label = str(classes[idx]) if classes is not None else str(estimator.predict(batch)[0])
        else:
            label = str(estimator.predict(batch)[0])

        arabic_word = WORD_TO_ARABIC.get(label, label)
        self.last_word_label = label
        self.last_word_arabic = arabic_word
        self.last_confidence = confidence
        self.status_note = "WORD PREDICTED"
        return label, arabic_word, confidence, True


# ---------------------------------------------------------------------------
# AppState — حالة التطبيق المشتركة بين الخيوط
# ---------------------------------------------------------------------------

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
# واجهة OpenCV
# ---------------------------------------------------------------------------

_FONT_FALLBACK_WARNED = False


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


@lru_cache(maxsize=32)
def _load_arabic_font(font_size: int):
    """تحميل الخط العربي المرفق بالمشروع مرة واحدة وتخزينه في الذاكرة.

    المسار يُحسب من جذر المشروع لا من مجلد التشغيل، فالتطبيق يعمل من أي مكان.
    لو الملف غير موجود نرجع للخط الافتراضي ونطبع تحذيرًا مرة واحدة.
    """
    global _FONT_FALLBACK_WARNED

    for file_name in ARABIC_FONT_FILES:
        font_path = os.path.join(FONT_DIR, file_name)
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, font_size)
            except OSError:
                continue

    if not _FONT_FALLBACK_WARNED:
        print(
            f"[Warning] لم يتم العثور على الخط العربي في {FONT_DIR} "
            "— سيتم استخدام الخط الافتراضي (قد لا يظهر التشكيل العربي صحيحًا)."
        )
        _FONT_FALLBACK_WARNED = True
    return ImageFont.load_default()


@lru_cache(maxsize=64)
def _arabic_text_mask(display_text: str, font_size: int):
    """قصاصة شفافة (mask) للنص العربي المُشكَّل، مقصوصة على حدود الحبر الحقيقية."""
    font = _load_arabic_font(font_size)
    canvas_width = min(4096, max(64, font_size * (len(display_text) + 4)))
    canvas_height = max(32, font_size * 3)
    probe = Image.new("L", (canvas_width, canvas_height), 0)
    ImageDraw.Draw(probe).text(
        (font_size, font_size), display_text, font=font, fill=255
    )
    ink_box = probe.getbbox()
    if ink_box is None:
        return None
    return probe.crop(ink_box)


@lru_cache(maxsize=64)
def _fit_arabic_font_size(
    display_text: str, box_width: int, box_height: int, height_factor: float
) -> int:
    """أكبر حجم خط يجعل النص المُشكَّل يدخل بالكامل داخل الصندوق."""
    font_size = max(12, round(box_height * height_factor))
    while font_size > 12:
        mask = _arabic_text_mask(display_text, font_size)
        if (
            mask is not None
            and mask.width <= box_width - 16
            and mask.height <= box_height - 8
        ):
            return font_size
        font_size -= 2
    return 12


def _draw_arabic_text(
    frame,
    text: str,
    box_left: int,
    box_top: int,
    box_right: int,
    box_bottom: int,
    align: str = "right",
    height_factor: float = 0.62,
) -> bool:
    """يرسم النص العربي المُشكَّل داخل منطقة محددة (ROI) بأداء عالٍ.

    ``align="right"`` لسطر النص المتكوّن، و``align="center"`` للحرف/الكلمة الكبيرة.
    """
    if not _ARABIC_RENDERING_AVAILABLE or not text:
        return False

    height, width = frame.shape[:2]
    x1, y1 = max(0, box_left), max(0, box_top)
    x2, y2 = min(width, box_right), min(height, box_bottom)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 1 or box_height <= 1:
        return False

    display_text = get_display(arabic_reshaper.reshape(text))
    font_size = _fit_arabic_font_size(
        display_text, box_width, box_height, height_factor
    )
    mask = _arabic_text_mask(display_text, font_size)
    if mask is None:
        return False

    text_width, text_height = mask.size
    if align == "center":
        text_x = max(4, (box_width - text_width) // 2)
    else:
        text_x = max(4, box_width - text_width - 8)
    text_y = max(0, (box_height - text_height) // 2)

    region = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    region.paste((245, 248, 250), (text_x, text_y), mask)
    frame[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(region), cv2.COLOR_RGB2BGR)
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
    confidence_threshold: float = 0.65,
    mode: str = "letters",
) -> None:
    """يرسم كل عناصر الشاشة على الإطار المُمرَّر (لا يفتح كاميرا ولا نافذة).

    الترتيب من فوق لتحت: شريط الوضع، الإشارة الحالية بحجم كبير في المنتصف،
    شريط الثقة، سطر النص المتكوّن، ثم تلميحات المفاتيح. كل المقاسات مشتقة من
    تصميم 1280x720 حتى تظل مقروءة على أي دقة كاميرا.
    """
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return

    scale = max(0.2, min(1.0, width / 1280.0, height / 720.0))
    font = cv2.FONT_HERSHEY_SIMPLEX

    def px(value: float) -> int:
        return max(1, round(value * scale))

    def text_width(text: str, size: float, weight: int) -> int:
        return cv2.getTextSize(text, font, size, weight)[0][0]

    def put_text(text: str, x: int, y: int, size: float, color, weight: int) -> None:
        cv2.putText(
            frame,
            text,
            (max(0, x), max(1, min(height - 1, y))),
            font,
            size,
            color,
            weight,
            cv2.LINE_AA,
        )

    def panel(y1: int, y2: int, alpha: float) -> None:
        top, bottom = max(0, y1), min(height, y2)
        if bottom <= top:
            return
        region = frame[top:bottom, :]
        overlay = region.copy()
        cv2.rectangle(overlay, (0, 0), (width - 1, bottom - top - 1), COLOR_PANEL, -1)
        cv2.addWeighted(overlay, alpha, region, 1.0 - alpha, 0, region)

    # 1) شريط الوضع — أكبر نص في الشاشة، يُقرأ من بعيد
    banner_bottom = px(92)
    panel(0, banner_bottom, 0.90)
    cv2.rectangle(
        frame,
        (0, max(0, banner_bottom - px(4))),
        (width - 1, max(0, banner_bottom - 1)),
        COLOR_ACCENT,
        -1,
    )

    mode_label = "WORDS" if mode == "words" else "LETTERS"
    banner_text = f"MODE: {mode_label}"
    banner_size = 1.25 * scale
    banner_weight = max(2, px(3))
    status = hand_status or "NO HAND"
    status_color = STATUS_COLORS.get(status, COLOR_TEXT)
    status_size = 0.62 * scale
    status_weight = max(1, px(2))
    while (
        banner_size > 0.5
        and text_width(banner_text, banner_size, banner_weight)
        + text_width(status, status_size, status_weight)
        + px(120)
        > width
    ):
        banner_size -= 0.05

    banner_y = banner_bottom // 2 + px(14)
    put_text(banner_text, px(28), banner_y, banner_size, COLOR_ACCENT, banner_weight)
    status_x = max(px(8), width - px(28) - text_width(status, status_size, status_weight))
    cv2.circle(
        frame,
        (max(px(8), status_x - px(16)), banner_y - px(8)),
        max(2, px(6)),
        status_color,
        -1,
    )
    put_text(status, status_x, banner_y, status_size, status_color, status_weight)

    # 2) الإشارة الحالية بحجم كبير في المنتصف
    sign_top = banner_bottom
    sign_bottom = max(sign_top + px(40), px(430))
    panel(sign_top, sign_bottom, 0.55)

    if mode == "words":
        big_arabic = WORD_TO_ARABIC.get(prediction, "") if prediction else ""
    else:
        big_arabic = FOLDER_TO_ARABIC.get(prediction, "") if prediction else ""

    drew_big = False
    if big_arabic:
        drew_big = _draw_arabic_text(
            frame,
            big_arabic,
            px(40),
            sign_top + px(8),
            width - px(40),
            sign_bottom - px(8),
            align="center",
            height_factor=1.0,
        )

    if not drew_big:
        label = (prediction or "--").upper()
        size = 3.2 * scale
        weight = max(2, px(6))
        while size > 0.6 and text_width(label, size, weight) > width - px(160):
            size -= 0.1
        baseline = (sign_top + sign_bottom) // 2 + px(40)
        put_text(
            label,
            (width - text_width(label, size, weight)) // 2,
            baseline,
            size,
            COLOR_TEXT,
            weight,
        )

    # 3) شريط الثقة — يعكس قيمة الثقة الحقيقية من الموديل
    confidence = max(0.0, min(1.0, confidence))
    confidence_threshold = max(0.0, min(1.0, confidence_threshold))
    bar_left, bar_right = px(48), width - px(48)
    bar_top, bar_bottom = px(472), px(494)
    label_y = px(462)
    panel(px(430), px(500), 0.75)

    put_text(
        f"CONFIDENCE: {confidence:.0%}",
        bar_left,
        label_y,
        0.72 * scale,
        COLOR_TEXT,
        max(1, px(2)),
    )
    threshold_text = f"THRESHOLD: {confidence_threshold:.0%}"
    threshold_weight = max(1, px(1))
    put_text(
        threshold_text,
        max(bar_left, bar_right - text_width(threshold_text, 0.55 * scale, threshold_weight)),
        label_y,
        0.55 * scale,
        COLOR_TEXT_DIM,
        threshold_weight,
    )

    cv2.rectangle(frame, (bar_left, bar_top), (bar_right, bar_bottom), COLOR_TRACK, -1)
    fill_right = bar_left + round((bar_right - bar_left) * confidence)
    if fill_right > bar_left:
        bar_color = COLOR_OK if confidence >= confidence_threshold else COLOR_WARN
        cv2.rectangle(frame, (bar_left, bar_top), (fill_right, bar_bottom), bar_color, -1)

    threshold_x = bar_left + round((bar_right - bar_left) * confidence_threshold)
    cv2.line(
        frame,
        (threshold_x, max(0, bar_top - px(4))),
        (threshold_x, min(height - 1, bar_bottom + px(4))),
        COLOR_TEXT_DIM,
        max(1, px(2)),
    )

    # 4) سطر النص المتكوّن (عربي من اليمين لليسار)
    text_top = px(500)
    text_bottom = max(text_top + px(40), px(645))
    panel(text_top, text_bottom, 0.90)

    if stt_has_error:
        audio_state, audio_color = "STT ERROR", COLOR_WARN
    elif has_stt_text:
        audio_state, audio_color = "SPEECH TEXT READY", COLOR_OK
    else:
        audio_state, audio_color = "SPEECH WAITING", COLOR_TEXT_DIM

    put_text(
        f"TTS: {'ON' if tts_active else 'OFF'}  |  "
        f"STT: {'ON' if stt_active else 'OFF'}  |  {audio_state}",
        px(28),
        text_top + px(24),
        0.55 * scale,
        audio_color,
        max(1, px(1)),
    )

    if not arabic_text:
        put_text(
            "TEXT: --",
            px(28),
            text_top + px(92),
            0.9 * scale,
            COLOR_TEXT_DIM,
            max(1, px(2)),
        )
    elif not _draw_arabic_text(
        frame,
        arabic_text,
        px(28),
        text_top + px(30),
        width - px(28),
        text_bottom - px(6),
        height_factor=0.72,
    ):
        put_text(
            f"TEXT (FALLBACK): {text_sequence or '--'}",
            px(28),
            text_top + px(92),
            0.8 * scale,
            COLOR_WARN,
            max(1, px(2)),
        )

    # 5) تلميحات المفاتيح — كل اختصارات التشغيل القديمة كما هي
    keys_top = px(652)
    panel(keys_top, height, 0.90)
    keys_size = 0.5 * scale
    keys_weight = max(1, px(1))
    put_text(
        "Q: QUIT  |  M: MODE  |  C: CLEAR  |  SPACE: WORD  |  BKSP: DEL",
        px(28),
        keys_top + px(26),
        keys_size,
        COLOR_TEXT_DIM,
        keys_weight,
    )
    put_text(
        "T: AUTOTTS  |  S: MICROPHONE  |  R: SPEAK SIGN",
        px(28),
        keys_top + px(50),
        keys_size,
        COLOR_TEXT_DIM,
        keys_weight,
    )


def _render_overlay_preview(output_path: str, width: int = 1280, height: int = 720) -> str:
    """يرسم الواجهة على إطار اختباري (بدون كاميرا) ويحفظ الناتج كصورة PNG."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        ratio = y / max(1, height - 1)
        frame[y, :] = (
            int(36 + 24 * ratio),
            int(40 + 28 * ratio),
            int(46 + 30 * ratio),
        )

    _draw_realtime_overlay(
        frame,
        hand_status="HAND DETECTED",
        prediction="baa",
        confidence=0.87,
        text_sequence="baa alef lam meem",
        arabic_text="مرحبا",
        tts_active=True,
        stt_active=False,
        has_stt_text=False,
        stt_has_error=False,
        confidence_threshold=0.65,
        mode="letters",
    )

    cv2.imwrite(output_path, frame)
    return output_path


def _create_app_window() -> None:
    """Create a resizable window without enabling fullscreen mode."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 720)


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

def run_realtime(
    model_path: str = MODEL_PATH,
    landmarker_path: str = HAND_LANDMARKER_PATH,
    camera_index: int = 0,
    words_model_path: str = WORDS_MODEL_PATH,
) -> None:
    """يشغّل التطبيق الكامل مع فحص الحالة وإعادة المحاولة وإغلاق آمن."""
    while True:
        report = check_system_readiness(
            model_path=model_path,
            landmarker_path=landmarker_path,
            camera_index=camera_index,
            probe_camera=False,
            words_model_path=words_model_path,
        )
        print_readiness_screen(report)

        if not report.model_ready:
            print(f"\n[Action Required] لتجهيز الموديل، شغّل: {TRAIN_COMMAND}")
            choice = input("هل تريد إعادة الفحص بعد تشغيل التدريب؟ (r = إعادة فحص / أي مفتاح آخر = خروج): ").strip().lower()
            if choice == "r":
                continue
            return

        if not report.hand_landmarker_ready:
            print(f"[Action Required] تأكد من وجود ملف MediaPipe في: {landmarker_path}")
            choice = input("هل تريد إعادة الفحص؟ (r = إعادة فحص / أي مفتاح آخر = خروج): ").strip().lower()
            if choice == "r":
                continue
            return

        clf = StaticSignClassifier()
        try:
            clf.model = StaticSignClassifier.load(model_path)
        except Exception as exc:
            print(f"[Error] تعذر تحميل نموذج الحروف ({model_path}): {exc}")
            print(f"[Action Required] جرّب إعادة التدريب عبر: {TRAIN_COMMAND}")
            return

        words_estimator = None
        try:
            words_artifact = _load_words_artifact(words_model_path)
            words_estimator = _extract_model_estimator(words_artifact)
            if words_estimator is None:
                print(f"[Info] وضع الكلمات غير نشط لعدم توفر ({words_model_path}).")
        except Exception as exc:
            print(f"[Warning] تعذر تحميل نموذج الكلمات ({words_model_path}): {exc}")
            words_estimator = None

        try:
            extractor = HandExtractor(static_mode=False)
        except Exception as error:
            print(f"[Error] تعذر تشغيل وحدة الرؤية (MediaPipe): {error}")
            return

        state = AppState()
        dedup = Deduplicator(
            stability_threshold=10,
            release_threshold=5,
            confidence_threshold=0.65,
            repeat_delay=0.5,
        )
        word_tracker = WordWindowTracker()
        tts = None
        stt = None
        stt_available = False
        cap = None
        window_created = False
        retry_requested = False

        try:
            with extractor:
                try:
                    tts = ArabicTTS(voice="ar-EG-SalmaNeural", auto_speak=state.tts_enabled)
                except Exception as exc:
                    print(f"[Warning] TTS غير متاح: {exc}")
                    tts = None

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

                cap = cv2.VideoCapture(camera_index)
                if not cap.isOpened():
                    print(f"[Error] تعذر فتح الكاميرا (index={camera_index}).")
                    choice = input("هل تريد إعادة محاولة فتح الكاميرا؟ (r = إعادة محاولة / أي مفتاح آخر = خروج): ").strip().lower()
                    if choice == "r":
                        retry_requested = True
                        continue
                    return

                _create_app_window()
                window_created = True

                print("=" * 62)
                print("       Wesal AI — تواصل ثنائي الاتجاه (جاهز للتشغيل)")
                print("=" * 62)
                print("Q: خروج | M: تبديل الوضع | C: مسح | Space: مسافة | Backspace: حذف")
                print("T: TTS | S: STT | R: قراءة")
                print("=" * 62)

                last_printed_text = ""
                prev_text = ""
                last_printed_stt_status = ""
                last_spoken_word = ""
                last_spoken_at = 0.0
                failed_reads = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        failed_reads += 1
                        if failed_reads >= 10:
                            print("\n[Warning] انقطع البث من الكاميرا أو تعذر قراءة الإطارات.")
                            choice = input("إعادة تشغيل الجلسة؟ (r = إعادة محاولة / أي مفتاح آخر = خروج): ").strip().lower()
                            if choice == "r":
                                retry_requested = True
                            break
                        continue

                    failed_reads = 0
                    frame = cv2.flip(frame, 1)

                    current_mode = state.get_mode()
                    features = extractor.extract_normalized(frame)

                    hand_status = "NO HAND"
                    pred_label = ""
                    conf = 0.0

                    if current_mode == "words":
                        if words_estimator is None:
                            hand_status = "UNCERTAIN"
                            pred_label = "no_words_model"
                        else:
                            word_feat = _build_word_frame_features(features)
                            label, arabic_word, word_conf, triggered = word_tracker.push_and_maybe_predict(
                                word_feat, words_estimator
                            )
                            pred_label = label
                            conf = word_conf
                            if word_feat is None:
                                hand_status = "NO HAND"
                            elif conf >= WORD_CONFIDENCE_THRESHOLD and label:
                                hand_status = "HAND DETECTED"
                            else:
                                hand_status = "UNCERTAIN"

                            if triggered and arabic_word and conf >= WORD_CONFIDENCE_THRESHOLD:
                                state.set_sign_text(arabic_word)
                                now = time.monotonic()
                                can_speak = (
                                    arabic_word != last_spoken_word
                                    or (now - last_spoken_at) >= WORD_SPEAK_COOLDOWN_S
                                )
                                if tts and tts.auto_speak and can_speak:
                                    tts.speak(arabic_word)
                                    last_spoken_word = arabic_word
                                    last_spoken_at = now

                        current_text = state.get_sign_text()
                        english_seq = pred_label
                    else:
                        if features is not None:
                            pred_label, conf = clf.predict_with_confidence(features)
                            arabic_char = FOLDER_TO_ARABIC.get(pred_label, pred_label)
                            dedup.update(arabic_char, conf)

                            if conf >= dedup.confidence_threshold:
                                hand_status = "HAND DETECTED"
                            else:
                                hand_status = "UNCERTAIN"
                        else:
                            dedup.update(None)

                        current_text = dedup.get_text()
                        state.set_sign_text(current_text)

                        if tts and current_text.endswith(" ") and not prev_text.endswith(" "):
                            words = current_text.strip().split()
                            if words:
                                tts.speak(words[-1])

                        prev_text = current_text
                        english_seq = " ".join(
                            ARABIC_TO_FOLDER.get(ch, ch) for ch in current_text
                        )

                    if current_text != last_printed_text:
                        print(f"\rالنص المتكوّن: {current_text}       ", end="", flush=True)
                        last_printed_text = current_text

                    stt_text, stt_status, stt_has_error = state.get_stt_snapshot()
                    if stt_status and stt_status != last_printed_stt_status:
                        print(f"\n{stt_status}", flush=True)
                        last_printed_stt_status = stt_status

                    tts_on = bool(tts and tts.auto_speak)
                    stt_active = bool(stt and stt.is_listening)
                    _draw_realtime_overlay(
                        frame,
                        hand_status=hand_status,
                        prediction=pred_label,
                        confidence=conf,
                        text_sequence=english_seq,
                        arabic_text=current_text,
                        tts_active=tts_on,
                        stt_active=stt_active,
                        has_stt_text=bool(stt_text),
                        stt_has_error=stt_has_error,
                        confidence_threshold=dedup.confidence_threshold,
                        mode=current_mode,
                    )

                    cv2.imshow(WINDOW_NAME, _letterbox_for_window(frame))

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    elif key == ord("m"):
                        next_mode = "words" if state.get_mode() == "letters" else "letters"
                        state.set_mode(next_mode)
                        word_tracker.reset()
                        last_spoken_word = ""
                        print(f"\n[Mode] تم التبديل إلى وضع: {next_mode.upper()}")

                    elif key == ord("c"):
                        dedup.clear()
                        word_tracker.reset()
                        last_printed_text = ""
                        prev_text = ""
                        last_spoken_word = ""
                        state.set_sign_text("")
                        print("\rتم مسح النص بالكامل!             ", end="", flush=True)

                    elif key == ord(" "):
                        if state.get_mode() == "letters":
                            dedup.add_space()

                    elif key in (8, 127):
                        if state.get_mode() == "letters":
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
                            stt.set_cloud_consent(True)
                            if stt.start_listening():
                                print("\n[STT] بدأ الاستماع من الميكروفون (Google STT)...")

                    elif key == ord("r"):
                        sign_sentence = state.get_sign_text().strip()
                        if tts and sign_sentence:
                            tts.speak(sign_sentence, force=True)
                            print(f"\n[TTS] ينطق الإشارة: {sign_sentence}")
                        elif not sign_sentence:
                            print("\n[Info] لا يوجد نص إشارة لنطقه بعد.")
        except Exception as exc:
            print(f"\n[Error] حدث خطأ غير متوقع أثناء التشغيل: {exc}")
            choice = input("هل تريد إعادة المحاولة؟ (r = إعادة محاولة / أي مفتاح آخر = خروج): ").strip().lower()
            if choice == "r":
                retry_requested = True
        finally:
            print("\n[App] جارٍ الإغلاق وتنظيف الموارد...")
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

            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

            if window_created:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

        final_stt, _, _ = state.get_stt_snapshot()
        print(f"\nنص الإشارة النهائي : {state.get_sign_text()}")
        print(f"آخر جملة STT       : {final_stt}")

        if not retry_requested:
            return


if __name__ == "__main__":
    if "--preview" in sys.argv:
        index = sys.argv.index("--preview")
        output_path = (
            sys.argv[index + 1]
            if len(sys.argv) > index + 1
            else os.path.join(PROJECT_ROOT, "ui_preview.png")
        )
        saved_path = _render_overlay_preview(output_path)
        print(f"[Preview] تم حفظ صورة الواجهة في: {saved_path}")
    else:
        run_realtime()
