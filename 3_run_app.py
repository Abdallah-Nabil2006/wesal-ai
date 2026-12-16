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
  F           — ملء الشاشة / الرجوع إلى نافذة عادية (يبدأ التطبيق بملء الشاشة)

خيارات سطر الأوامر:
  --preview out.png — يرسم شاشة من شاشات الخدمة على إطار اختباري ويحفظها كصورة.
  --stage start|live|speaking — أي شاشة تُرسم مع --preview (الافتراضي live).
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
    from PIL import features as pil_features
    import arabic_reshaper
    from bidi.algorithm import get_display
    _ARABIC_RENDERING_AVAILABLE = True
    # Pillow المبني مع libraqm يقوم بالتشكيل وترتيب الاتجاهين بنفسه.
    _RAQM_AVAILABLE = bool(pil_features.check("raqm"))
except ImportError:
    Image = ImageDraw = ImageFont = None
    pil_features = None
    arabic_reshaper = None
    get_display = None
    _ARABIC_RENDERING_AVAILABLE = False
    _RAQM_AVAILABLE = False

from src.vision.hand_extractor import HandExtractor
from src.vision.sequence_preprocessor import (
    MOTION_THRESHOLD as SEQUENCE_MOTION_THRESHOLD,
    TARGET_SEQUENCE_LENGTH,
    process_sequence,
)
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

# نموذج الكلمات اتدرب على 30 إطار لكل إشارة بعد قصّ الصمت وإعادة التوزيع،
# وعلى 65 قيمة لكل إطار: 63 لشكل اليد بعد التطبيع + إحداثيات الرسغ في الصورة.
WORD_SEQ_LEN = TARGET_SEQUENCE_LENGTH
WORD_FEATURE_DIM = 65
WORD_WINDOW_SECONDS = 3.0   # مدة الإشارة الواحدة اللي اتدرب عليها الموديل
WORD_WINDOW_FRAMES = 90     # احتياطي لو لسه مقدرناش نقيس معدل إطارات الكاميرا
WORD_MIN_FRAMES = 12        # أقل عدد إطارات قبل ما نحاول نتنبأ
WORD_PAUSE_FRAMES = 10      # توقف قصير بعد الحركة يعني إن الإشارة خلصت
WORD_COOLDOWN_FRAMES = 15   # فاصل بعد كل كلمة عشان ما تتكررش مرتين
WORD_MOTION_THRESHOLD = SEQUENCE_MOTION_THRESHOLD
WORD_SPEAK_COOLDOWN_S = 2.0
WORD_CONFIDENCE_THRESHOLD = 0.35
# في الوضع التلقائي: بعد ما الكلمة تتقري، الحروف بتتوقف لحظات عشان نفس
# الإشارة ما تتسجلش كلمة وحروف مع بعض
WORD_LETTER_SUPPRESS_FRAMES = 20
CASCADE_MODES = ("auto", "letters", "words")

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

# المفاتيح ووظائفها كما تُعرض على الشاشة (بلغة واضحة)
CONTROL_LEGEND = (
    ("SPACE", "Space between words"),
    ("R", "Speak the sentence"),
    ("C", "Clear and start again"),
    ("M", "Auto / letters / words"),
    ("BACKSPACE", "Delete last letter"),
    ("T", "Auto-speak on / off"),
    ("S", "Microphone on / off"),
    ("F", "Fullscreen on / off"),
    ("Q", "Quit"),
)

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
COLOR_HINT = (120, 118, 114)
COLOR_CHIP = (52, 46, 42)
# بطاقة الكلام المسموع: خلفية أفتح قليلًا من اللوحة ولون مميز لها
COLOR_CARD = (44, 38, 34)
COLOR_SPEECH = (150, 176, 90)

# نسبة عرض لوحة الواجهة عندما لا تكون أبعاد صورة الكاميرا معروفة بعد
PANEL_WIDTH_RATIO = 0.34
# أقل عرض مسموح للوحة من عرض النافذة: تحته تصبح الجملة والدليل مضغوطين
MIN_PANEL_WIDTH_RATIO = 0.25
# أقصى نسبة من عرض صورة الكاميرا يمكن قصّها لتغطية المنطقة بلا فراغ ميت
MAX_CAMERA_CROP_RATIO = 0.08

# حدود مقياس الواجهة: العناصر تبقى بحجم مقروء على أي شاشة
# بدل أن تتضخم كلما زادت دقة الشاشة
MIN_UI_SCALE = 0.62
MAX_UI_SCALE = 1.35

# توقف قصير بعد آخر إشارة يعني أن الجملة اكتملت، فتُنطق كاملة

STAGE_START = "start"
STAGE_LIVE = "live"

# ملصق قناة الكلام المسموع، وقناة لغة الإشارة، وعدد أسطر النص المسموع الظاهرة
SPEECH_LABEL = "SPOKEN"
SIGN_LABEL = "SIGN LANGUAGE"
SPEECH_MAX_LINES = 3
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


def _build_word_frame_features(
    raw_features: np.ndarray | list[float] | None,
    wrist_xy: np.ndarray | list[float] | tuple[float, float] | None = None,
) -> np.ndarray | None:
    """يبني متجه فريم الكلمات (65) بنفس ترتيب الميزات اللي اتدرب عليه الموديل.

    آخر قيمتين لازم يكونوا إحداثيات الرسغ في الصورة (``extract_word_frame``).
    أول قيمتين في متجه الشكل دايمًا (0, 0) لأن التطبيع بيوسّط اليد حول الرسغ،
    فاستخدامهم مكان إحداثيات الرسغ بيدّي الموديل قيمتين ثابتتين مكان أهم
    إشارة عن مكان اليد. لو الإحداثيات مش متاحة بنرجّع ``None`` بدل ما نخترع.
    """
    if raw_features is None:
        return None
    arr = np.asarray(raw_features, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if arr.size == WORD_FEATURE_DIM:
        return arr
    if arr.size > WORD_FEATURE_DIM:
        return arr[:WORD_FEATURE_DIM]
    if arr.size == WORD_FEATURE_DIM - 2 and wrist_xy is not None:
        wrist = np.asarray(wrist_xy, dtype=np.float32).reshape(-1)
        if wrist.size != 2 or not np.all(np.isfinite(wrist)):
            return None
        return np.concatenate([arr, np.clip(wrist, 0.0, 1.0)]).astype(np.float32)
    return None


class WordWindowTracker:
    """يجمع نافذة بحجم إشارة كاملة، ينضّفها ويعيد توزيعها على 30 إطار.

    الموديل اتدرب على 30 إطار لكل إشارة بعد قصّ الصمت وإعادة التوزيع
    (``sequence_preprocessor.process_sequence``). تلاتين إطار خام من الكاميرا
    حوالي ثانية واحدة، أي تلت الإشارة تقريبًا، فالتنبؤ كان بيحصل على جزء من
    الحركة بس. هنا بنجمع حوالي ``WORD_WINDOW_SECONDS`` من الفريمات الخام،
    وبنعتبر إن الإشارة خلصت لما الحركة تهدى شوية، وبعد كده بنمرّر النافذة
    على نفس معالجة التدريب قبل التنبؤ.
    """

    def __init__(
        self,
        seq_len: int = WORD_SEQ_LEN,
        feature_dim: int = WORD_FEATURE_DIM,
        cooldown_frames: int = WORD_COOLDOWN_FRAMES,
        motion_threshold: float = WORD_MOTION_THRESHOLD,
        window_frames: int = WORD_WINDOW_FRAMES,
        min_frames: int = WORD_MIN_FRAMES,
        pause_frames: int = WORD_PAUSE_FRAMES,
    ):
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.cooldown_frames = max(0, cooldown_frames)
        self.motion_threshold = motion_threshold
        self.min_frames = max(2, min_frames)
        self.pause_frames = max(1, pause_frames)
        self._window_frames = max(self.min_frames, window_frames)
        self._buffer: deque[np.ndarray] = deque(maxlen=self._window_frames)
        self._previous: np.ndarray | None = None
        self._static_run = 0
        self._cooldown = 0
        self.last_word_label: str = ""
        self.last_word_arabic: str = ""
        self.last_confidence: float = 0.0
        self.status_note: str = "COLLECTING"

    @property
    def window_frames(self) -> int:
        """عدد الفريمات الخام اللي بتكوّن الإشارة الواحدة."""
        return self._window_frames

    def set_fps(self, fps: float) -> None:
        """يظبّط حجم النافذة على مدة الإشارة بمعدل إطارات الكاميرا الحقيقي."""
        if not np.isfinite(fps) or fps <= 1.0:
            return
        wanted = int(round(fps * WORD_WINDOW_SECONDS))
        wanted = max(self.min_frames * 2, min(wanted, 300))
        if wanted == self._window_frames:
            return
        self._window_frames = wanted
        self._buffer = deque(self._buffer, maxlen=wanted)

    def reset(self) -> None:
        self._buffer.clear()
        self._previous = None
        self._static_run = 0
        self._cooldown = 0
        self.status_note = "COLLECTING"

    def _last_result(self) -> tuple[str, str, float, bool]:
        return self.last_word_label, self.last_word_arabic, self.last_confidence, False

    def push_and_maybe_predict(
        self,
        frame_features: np.ndarray | None,
        estimator,
    ) -> tuple[str, str, float, bool]:
        """
        يضيف فريم (65,) ويعيد (label, arabic_word, confidence, triggered_now).
        """
        if frame_features is None:
            self._previous = None
            self._static_run = 0
            self.status_note = "NO HAND"
            return self._last_result()

        vector = np.asarray(frame_features, dtype=np.float32).reshape(self.feature_dim)

        step_motion = 0.0
        if self._previous is not None:
            step_motion = float(np.mean(np.abs(vector - self._previous)))
        self._previous = vector

        if self._cooldown > 0:
            self._cooldown -= 1
            self.status_note = "COOLDOWN"
            return self._last_result()

        self._buffer.append(vector)
        self._static_run = (
            self._static_run + 1 if step_motion <= self.motion_threshold else 0
        )

        if len(self._buffer) < self.min_frames:
            self.status_note = f"BUFFERING {len(self._buffer)}/{self._window_frames}"
            return self._last_result()

        window_full = len(self._buffer) >= self._window_frames
        if not (window_full or self._static_run >= self.pause_frames):
            self.status_note = f"WATCHING {len(self._buffer)}/{self._window_frames}"
            return self._last_result()

        raw_sequence = np.stack(self._buffer, axis=0).astype(np.float32)
        self._buffer.clear()
        self._previous = None
        self._static_run = 0
        self._cooldown = self.cooldown_frames

        if estimator is None:
            self.status_note = "MODEL MISSING"
            return self._last_result()

        try:
            sequence = process_sequence(
                raw_sequence,
                target_length=self.seq_len,
                motion_threshold=self.motion_threshold,
            )
        except ValueError:
            self.status_note = "LOW MOTION"
            return self._last_result()

        batch = sequence[np.newaxis, :, :]  # (1, 30, 65)

        confidence = 1.0
        if hasattr(estimator, "predict_proba"):
            probs = np.asarray(estimator.predict_proba(batch), dtype=np.float32)
            idx = int(np.argmax(probs[0]))
            confidence = float(probs[0, idx])
            classes = getattr(estimator, "classes_", None)
            label = (
                str(classes[idx])
                if classes is not None
                else str(estimator.predict(batch)[0])
            )
        else:
            label = str(estimator.predict(batch)[0])

        arabic_word = WORD_TO_ARABIC.get(label, label)
        self.last_word_label = label
        self.last_word_arabic = arabic_word
        self.last_confidence = confidence
        self.status_note = "WORD PREDICTED"
        return label, arabic_word, confidence, True


class CascadeMerger:
    """يدمج مسار الكلمات ومسار الحروف في جملة واحدة، بالكلمة الأول.

    الكلمة بتاخد الأولوية: لو موديل الكلمات طلّع كلمة بثقة كافية، بتتضاف
    للجملة كوحدة واحدة، والحروف بتتوقف شوية عشان نفس الإشارة ما تتسجلش
    كلمة وحروف مع بعض. ولو مفيش كلمة، الحروف بتتجمّع زي ما هي.
    """

    def __init__(
        self,
        dedup,
        confidence_threshold: float = WORD_CONFIDENCE_THRESHOLD,
        suppress_frames: int = WORD_LETTER_SUPPRESS_FRAMES,
    ):
        self.dedup = dedup
        self.confidence_threshold = confidence_threshold
        self.suppress_frames = max(0, suppress_frames)
        self._suppress_left = 0
        self.last_source = "letters"

    def reset(self) -> None:
        self._suppress_left = 0
        self.last_source = "letters"

    def update(
        self,
        letter_char: str | None,
        letter_confidence: float,
        word_arabic: str,
        word_confidence: float,
        word_triggered: bool,
    ) -> tuple[str, str, str]:
        """يفرّغ فريم واحد ويرجّع (نص الجملة، الوحدة اللي تتكلم، مصدر الفريم)."""
        spoken = ""
        source = "letters"

        if (
            word_triggered
            and word_arabic
            and word_confidence >= self.confidence_threshold
        ):
            self.dedup.add_word(word_arabic)
            self._suppress_left = self.suppress_frames
            spoken = word_arabic
            source = "words"
        elif self._suppress_left > 0:
            # الكلمة اتسجلت للتو: بنفكّي حالة الحروف بدل ما نضيف حرف من نفس الإشارة
            self._suppress_left -= 1
            self.dedup.update(None)
            source = "words"
        else:
            self.dedup.update(letter_char, letter_confidence)

        self.last_source = source
        return self.dedup.get_text(), spoken, source


# ---------------------------------------------------------------------------
# AppState — حالة التطبيق المشتركة بين الخيوط
# ---------------------------------------------------------------------------

class AppState:
    """حاوية thread-safe لحالة التطبيق بين خيط الكاميرا وخيط الصوت."""

    def __init__(self):
        self._lock = threading.Lock()
        self.sign_text: str = ""
        self.mode: str = "auto"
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
            self.mode = mode if mode in CASCADE_MODES else "auto"

    def cycle_mode(self) -> str:
        """يبدّل بين الأوضاع التلاتة: تلقائي ← حروف ← كلمات ← تلقائي."""
        with self._lock:
            order = ("auto", "letters", "words")
            current = self.mode if self.mode in order else "auto"
            self.mode = order[(order.index(current) + 1) % len(order)]
            return self.mode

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
def _arabic_text_mask(text: str, font_size: int):
    """قصاصة شفافة (mask) للنص العربي، مقصوصة على حدود الحبر الحقيقية.

    مع libraqm نرسم النص المنطقي كما هو وPillow يتولى التشكيل وترتيب الاتجاهين.
    بدونه نشكّل الحروف يدويًا ثم نرتّبها بـ get_display قبل الرسم.
    """
    font = _load_arabic_font(font_size)
    canvas_width = min(4096, max(64, font_size * (len(text) + 4)))
    canvas_height = max(32, font_size * 3)
    probe = Image.new("L", (canvas_width, canvas_height), 0)
    draw = ImageDraw.Draw(probe)
    if _RAQM_AVAILABLE:
        draw.text(
            (font_size, font_size),
            text,
            font=font,
            fill=255,
            direction="rtl",
            language="ar",
        )
    else:
        draw.text(
            (font_size, font_size),
            get_display(arabic_reshaper.reshape(text)),
            font=font,
            fill=255,
        )
    ink_box = probe.getbbox()
    if ink_box is None:
        return None
    return probe.crop(ink_box)


@lru_cache(maxsize=64)
def _fit_arabic_font_size(
    text: str, box_width: int, box_height: int, height_factor: float
) -> int:
    """أكبر حجم خط يجعل النص يدخل بالكامل داخل الصندوق."""
    font_size = max(12, round(box_height * height_factor))
    while font_size > 12:
        mask = _arabic_text_mask(text, font_size)
        if (
            mask is not None
            and mask.width <= box_width - 16
            and mask.height <= box_height - 8
        ):
            return font_size
        font_size -= 2
    return 12


@lru_cache(maxsize=32)
def _layout_arabic_lines(
    text: str, box_width: int, box_height: int, max_lines: int
) -> tuple:
    """يقسّم النص على سطر أو سطرين بأكبر حجم خط يدخل في الصندوق.

    يُجرّب كل عدد أسطر مسموح ويأخذ أكبر حجم بينها،
    لأن السطرين بحجم أكبر يُقرأان من بعيد أفضل من سطر واحد صغير.
    """
    words = text.split()
    if not words or box_width <= 16 or box_height <= 16:
        return 12, ()

    max_width = box_width - 16

    def fits(line: str, font_size: int, max_height: int) -> bool:
        mask = _arabic_text_mask(line, font_size)
        if mask is None:
            return False
        return mask.width <= max_width and mask.height <= max_height

    def wrap(font_size: int, max_height: int) -> list:
        lines = []
        current = []
        for word in words:
            candidate = " ".join(current + [word])
            if current and not fits(candidate, font_size, max_height):
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))
        return lines

    best_size, best_lines = 0, ()
    for line_count in range(1, max_lines + 1):
        line_height = box_height / line_count
        for font_size in range(max(12, round(line_height * 0.9)), 11, -2):
            lines = wrap(font_size, line_height)
            if len(lines) <= line_count and all(
                fits(line, font_size, line_height) for line in lines
            ):
                if font_size > best_size:
                    best_size, best_lines = font_size, tuple(lines)
                break

    if best_size:
        return best_size, best_lines
    return 12, (" ".join(words),)


def _draw_arabic_paragraph(
    frame,
    text: str,
    box_left: int,
    box_top: int,
    box_right: int,
    box_bottom: int,
    max_lines: int = 2,
) -> bool:
    """يرسم جملة عربية كاملة على سطر أو سطرين، متمركزة، بأكبر حجم ممكن."""
    box_width = max(1, box_right - box_left)
    box_height = max(1, box_bottom - box_top)
    font_size, lines = _layout_arabic_lines(text, box_width, box_height, max_lines)
    if not lines:
        return False

    line_height = box_height // max(1, len(lines))
    drew = False
    for index, line in enumerate(lines):
        top = box_top + index * line_height
        drew = _draw_arabic_text(
            frame,
            line,
            box_left,
            top,
            box_right,
            top + line_height,
            align="center",
            height_factor=0.95,
            font_size=font_size,
        ) or drew
    return drew


def _draw_arabic_text(
    frame,
    text: str,
    box_left: int,
    box_top: int,
    box_right: int,
    box_bottom: int,
    align: str = "right",
    height_factor: float = 0.62,
    font_size: int | None = None,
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

    if font_size is None:
        font_size = _fit_arabic_font_size(
            text, box_width, box_height, height_factor
        )
    mask = _arabic_text_mask(text, font_size)
    if mask is None:
        return False

    text_width, text_height = mask.size
    if align == "center":
        text_x = max(4, (box_width - text_width) // 2)
    elif align == "left":
        text_x = 4
    else:
        text_x = max(4, box_width - text_width - 8)
    text_y = max(0, (box_height - text_height) // 2)

    region = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    region.paste((245, 248, 250), (text_x, text_y), mask)
    frame[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(region), cv2.COLOR_RGB2BGR)
    return True


def _ui_scale(width: int, height: int) -> float:
    """مقياس واحد لكل عناصر الواجهة، يتكيّف مع مقاس الشاشة داخل حدود مقروءة.

    الأساس 1280x720 (مقياس 1.0). الشاشات الأكبر تكبّر النص حتى ``MAX_UI_SCALE``
    فقط، فالمساحة الزائدة تذهب إلى الجملة وصورة الكاميرا بدل أن تصبح كل
    الكلمات عملاقة، والشاشات الأصغر تصغّر حتى ``MIN_UI_SCALE``.
    """
    if width <= 0 or height <= 0:
        return 1.0
    raw = min(width / 1280.0, height / 720.0)
    return max(MIN_UI_SCALE, min(MAX_UI_SCALE, raw))


def _panel_bounds(
    width: int, height: int = 0, frame_aspect: float = 0.0
) -> tuple[int, int]:
    """حدود لوحة الواجهة على يمين الإطار: (البداية، النهاية).

    منطقة الكاميرا تأخذ أكبر مساحة ممكنة دون فراغ ميت: عرضها يُحسب من أبعاد
    صورة الكاميرا الحقيقية (``frame_aspect`` = العرض/الطول) بدل نسبة ثابتة،
    فتملأ الصورة ارتفاع النافذة كله بلا أشرطة سوداء فوقها أو تحتها. ولو كان
    ذلك سيضغط اللوحة تحت حدها الأدنى، تُثبَّت اللوحة عنده.
    """
    if height > 0 and frame_aspect > 0:
        ideal_camera = round(height * frame_aspect)
        min_panel = max(1, round(width * MIN_PANEL_WIDTH_RATIO))
        camera_width = min(ideal_camera, width - min_panel)
    else:
        camera_width = round(width * (1.0 - PANEL_WIDTH_RATIO))
    camera_width = max(1, min(width - 1, camera_width))
    return camera_width, width


def _draw_start_screen(frame) -> None:
    """شاشة البداية: الاسم، سطر واحد يشرح الخدمة، وإجراء واحد واضح."""
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return

    frame[:] = COLOR_PANEL
    scale = _ui_scale(width, height)
    font = cv2.FONT_HERSHEY_SIMPLEX
    centre_x = width // 2

    def px(value: float) -> int:
        return max(1, round(value * scale))

    def centred_text(text: str, y: int, size: float, color, weight: int) -> None:
        text_w = cv2.getTextSize(text, font, size, weight)[0][0]
        cv2.putText(
            frame,
            text,
            (max(0, centre_x - text_w // 2), max(1, min(height - 1, y))),
            font,
            size,
            color,
            weight,
            cv2.LINE_AA,
        )

    centred_text("WESAL AI", round(height * 0.30), 1.7 * scale, COLOR_ACCENT, max(2, px(4)))
    rule_half = px(90)
    cv2.rectangle(
        frame,
        (centre_x - rule_half, round(height * 0.30) + px(16)),
        (centre_x + rule_half, round(height * 0.30) + px(20)),
        COLOR_ACCENT,
        -1,
    )
    centred_text(
        "Sign language, written and spoken for the person in front of you.",
        round(height * 0.42),
        0.66 * scale,
        COLOR_TEXT,
        max(1, px(2)),
    )
    centred_text(
        "Start the camera when you are ready. Nothing is recorded.",
        round(height * 0.48),
        0.52 * scale,
        COLOR_HINT,
        max(1, px(1)),
    )

    button_text = "Press SPACE to start"
    button_size = 0.78 * scale
    button_weight = max(1, px(2))
    button_w = cv2.getTextSize(button_text, font, button_size, button_weight)[0][0]
    button_pad_x = px(34)
    button_pad_y = px(22)
    button_center_y = round(height * 0.64)
    cv2.rectangle(
        frame,
        (centre_x - button_w // 2 - button_pad_x, button_center_y - button_pad_y),
        (centre_x + button_w // 2 + button_pad_x, button_center_y + px(10)),
        COLOR_ACCENT,
        -1,
    )
    centred_text(button_text, button_center_y, button_size, COLOR_TEXT, button_weight)

    centred_text(
        "F fullscreen    Q quit",
        round(height * 0.86),
        0.44 * scale,
        COLOR_HINT,
        max(1, px(1)),
    )


def _draw_legend(
    frame,
    left: int,
    right: int,
    top: int,
    bottom: int,
    scale: float,
    active: tuple = (),
    primary: tuple = (),
) -> None:
    """دليل المفاتيح: كل مفتاح داخل شريحة صغيرة ووصفه بجانبه.

    ``active`` هي المفاتيح المتاحة الآن (نص أوضح)، و``primary`` هي الإجراء
    الأساسي وحده الذي يأخذ لون التمييز.
    """
    rows = len(CONTROL_LEGEND)
    line_height = max(10, (bottom - top) // max(1, rows))
    font = cv2.FONT_HERSHEY_SIMPLEX
    chip_pad = max(3, round(line_height * 0.16))
    gap = max(6, round(line_height * 0.5))

    # حجم الخط يتبع مقياس الواجهة، وينزل تدريجيًا حتى يدخل أطول وصف بجانب
    # مفتاحه، فيظل الدليل كاملًا ومرئيًا على أي عرض شاشة.
    available = max(40, right - left)
    size = max(0.26, min(0.46 * scale, line_height / 74.0))
    while True:
        weight = max(1, round(size * 2.4))
        key_width = max(
            cv2.getTextSize(key, font, size, weight)[0][0]
            for key, _ in CONTROL_LEGEND
        )
        widest = max(
            cv2.getTextSize(action, font, size, weight)[0][0]
            for _, action in CONTROL_LEGEND
        )
        if size <= 0.26 or key_width + chip_pad * 2 + gap + widest <= available:
            break
        size = round(size - 0.02, 2)

    weight = max(1, round(size * 2.4))
    chip_width = key_width + chip_pad * 2
    description_x = left + chip_width + gap

    for index, (key, action) in enumerate(CONTROL_LEGEND):
        row_top = top + index * line_height
        baseline = row_top + line_height - max(2, round(line_height * 0.22))
        text_h = cv2.getTextSize(key, font, size, weight)[0][1]
        is_active = key in active or key in primary
        cv2.rectangle(
            frame,
            (left, baseline - text_h - chip_pad),
            (left + chip_width, baseline + chip_pad),
            COLOR_ACCENT if key in primary else COLOR_CHIP,
            -1,
        )
        cv2.putText(
            frame,
            key,
            (left + chip_pad, baseline),
            font,
            size,
            COLOR_TEXT,
            weight,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            action,
            (min(description_x, max(left, right - 4)), baseline),
            font,
            size,
            COLOR_TEXT if is_active else COLOR_HINT,
            weight,
            cv2.LINE_AA,
        )


def _panel_bands(height: int, scale: float, panel_width: int, sentence_top: int) -> dict:
    """توزيع المساحة الرأسية في اللوحة: الجملة، آخر إشارة، الكلام المسموع، الدليل.

    كل الحدود محسوبة من اللي قبلها، فالترتيب والمسافات واحدة على أي شاشة،
    وصندوق الجملة يبقى الأكبر فيبقى النص الأكبر على الشاشة.
    """

    def px(value: float) -> int:
        return max(1, round(value * scale))

    sentence_bottom = min(
        round(height * 0.38), sentence_top + round(panel_width * 0.70)
    )
    sentence_bottom = max(sentence_bottom, sentence_top + px(40))
    sign_y = sentence_bottom + px(30)
    speech_top = sign_y + px(26)
    speech_bottom = max(speech_top + px(64), round(height * 0.60))
    legend_top = max(speech_bottom + px(24), round(height * 0.62))
    return {
        "sentence": (sentence_top, sentence_bottom),
        "sign_y": sign_y,
        "speech": (speech_top, speech_bottom),
        "legend": (legend_top, height - px(20)),
    }


@lru_cache(maxsize=64)
def _wrap_arabic_lines(
    text: str, box_width: int, font_size: int, max_lines: int
) -> tuple:
    """يقسّم النص العربي على أسطر بمقاس خط ثابت ويحتفظ بآخر الأسطر فقط.

    في الكلام الحي أهم جزء هو آخر ما قيل، فلو طال النص يخرج الأقدم من أعلى
    ويبقى صندوق البطاقة ثابتًا فلا تتحرك الواجهة مع كل كلمة جديدة.
    """
    words = text.split()
    if not words:
        return ()

    lines = []
    current = []
    for word in words:
        candidate = " ".join(current + [word])
        mask = _arabic_text_mask(candidate, font_size)
        if current and (mask is None or mask.width > box_width):
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return tuple(lines[-max_lines:])


def _draw_speech_card(
    frame,
    text: str,
    left: int,
    right: int,
    top: int,
    bottom: int,
    scale: float,
) -> None:
    """بطاقة الكلام المسموع، مميزة بنيتها لا لونها فقط.

    خلفية أفتح من اللوحة، شريط جانبي على جهة بداية القراءة العربية، ملصق
    SPOKEN بنقطة ملوّنة، والنص محاذى لليمين ومقسّم على أسطر بمقاس ثابت.

    مقاس الخط يُحسب من ارتفاع المنطقة الكامل، فمقاس النص ما يتغيرش لو طال
    الكلام؛ البطاقة نفسها تطول لتحت بس، والمساحة المحجوزة في اللوحة ثابتة
    فالواجهة ما بتتحركش مع كل كلمة.
    """
    height, width = frame.shape[:2]
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, right), min(height, bottom)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return

    def px(value: float) -> int:
        return max(1, round(value * scale))

    font = cv2.FONT_HERSHEY_SIMPLEX
    label_size = 0.36 * scale
    label_weight = max(1, px(1))
    label_y = y1 + px(16)
    text_left = x1 + px(10)
    text_right = x2 - px(12)
    text_top = label_y + px(8)
    text_bottom = y2 - px(8)
    if text_bottom - text_top < 12 or text_right - text_left < 12:
        return

    line_height = max(12, (text_bottom - text_top) // SPEECH_MAX_LINES)
    font_size = max(12, round(line_height * 0.82))
    lines = (
        _wrap_arabic_lines(
            text.strip(), text_right - text_left, font_size, SPEECH_MAX_LINES
        )
        if text.strip()
        else ()
    )

    # البطاقة على قدر الكلام المكتوب حاليًا، في حدود المساحة المحجوزة
    used_lines = max(1, len(lines))
    card_bottom = min(y2, text_top + used_lines * line_height + px(8))
    cv2.rectangle(frame, (x1, y1), (x2, card_bottom), COLOR_CARD, -1)
    cv2.rectangle(frame, (x2 - px(3), y1), (x2, card_bottom), COLOR_SPEECH, -1)

    cv2.putText(
        frame,
        SPEECH_LABEL,
        (x1 + px(10), label_y),
        font,
        label_size,
        COLOR_SPEECH,
        label_weight,
        cv2.LINE_AA,
    )
    label_width = cv2.getTextSize(SPEECH_LABEL, font, label_size, label_weight)[0][0]
    cv2.circle(
        frame,
        (x1 + px(10) + label_width + px(7), label_y - px(4)),
        max(2, px(3)),
        COLOR_SPEECH,
        -1,
    )

    if not lines:
        placeholder = "--"
        placeholder_width = cv2.getTextSize(
            placeholder, font, 0.5 * scale, max(1, px(1))
        )[0][0]
        cv2.putText(
            frame,
            placeholder,
            (max(x1 + px(12), text_right - placeholder_width), text_top + line_height - px(4)),
            font,
            0.5 * scale,
            COLOR_HINT,
            max(1, px(1)),
            cv2.LINE_AA,
        )
        return

    drew = False
    for index, line in enumerate(lines):
        line_top = text_top + index * line_height
        drew = _draw_arabic_text(
            frame,
            line,
            text_left,
            line_top,
            text_right,
            line_top + line_height,
            align="right",
            font_size=font_size,
        ) or drew
    if not drew:
        cv2.putText(
            frame,
            _fit_overlay_text(" ".join(lines), text_right - text_left, 0.5 * scale, 1),
            (x1 + px(12), text_top + line_height - px(4)),
            font,
            0.5 * scale,
            COLOR_TEXT,
            max(1, px(1)),
            cv2.LINE_AA,
        )


def _draw_realtime_overlay(
    frame,
    hand_status: str,
    prediction: str,
    text_sequence: str,
    arabic_text: str,
    mode: str = "letters",
    speaking: bool = False,
    frame_aspect: float = 0.0,
    speech_text: str = "",
    word_status: str = "",
) -> None:
    """يرسم لوحة الخدمة على يمين الإطار، ولا يلمس بكسلات الكاميرا إطلاقًا.

    الترتيب: العلامة وحالة اليد، الوضع، جملة لغة الإشارة (العنصر الأكبر لأن
    الشخص المقابل هو من يقرأها)، آخر إشارة كتغذية راجعة للناطق، كلام الشخص
    السامع، ثم دليل المفاتيح. القناتان ملصقتان (SIGN LANGUAGE / SPOKEN) فتعرف
    من يتكلم من نظرة واحدة.
    """
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return

    panel_left, panel_right = _panel_bounds(width, height, frame_aspect)
    panel_width = panel_right - panel_left
    if panel_width <= 4:
        return

    frame[:, panel_left:panel_right] = COLOR_PANEL

    scale = _ui_scale(width, height)
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = max(6, round(20 * scale))

    def px(value: float) -> int:
        return max(1, round(value * scale))

    def text_width(text: str, size: float, weight: int) -> int:
        return cv2.getTextSize(text, font, size, weight)[0][0]

    def put_text(text: str, x: int, y: int, size: float, color, weight: int) -> None:
        cv2.putText(
            frame,
            text,
            (max(panel_left + 2, x), max(1, min(height - 1, y))),
            font,
            size,
            color,
            weight,
            cv2.LINE_AA,
        )

    content_left = panel_left + pad
    content_right = panel_right - pad

    # 1) العلامة وحالة اليد
    brand_y = pad + px(18)
    put_text("WESAL AI", content_left, brand_y, 0.58 * scale, COLOR_ACCENT, max(1, px(2)))
    cv2.rectangle(
        frame,
        (content_left, brand_y + px(7)),
        (content_left + px(48), brand_y + px(9)),
        COLOR_ACCENT,
        -1,
    )

    status = hand_status or "NO HAND"
    status_color = STATUS_COLORS.get(status, COLOR_TEXT)
    status_size = 0.42 * scale
    status_weight = max(1, px(1))
    status_x = content_right - text_width(status, status_size, status_weight)
    cv2.circle(
        frame,
        (max(content_left, status_x - px(10)), brand_y - px(4)),
        max(2, px(4)),
        status_color,
        -1,
    )
    put_text(status, status_x, brand_y, status_size, status_color, status_weight)

    # 2) الوضع + مؤشر النطق
    mode_label = {
        "words": "WORDS MODE",
        "auto": "AUTO MODE",
    }.get(mode, "LETTERS MODE")
    mode_y = brand_y + px(34)
    put_text(mode_label, content_left, mode_y, 0.44 * scale, COLOR_TEXT_DIM, max(1, px(1)))
    if word_status:
        # القناة اللي بتشتغل دلوقتي في الوضع التلقائي: كلمة ولا حروف
        mode_width = text_width(mode_label, 0.44 * scale, max(1, px(1)))
        put_text(
            f"· {word_status}",
            content_left + mode_width + px(10),
            mode_y,
            0.34 * scale,
            COLOR_HINT,
            max(1, px(1)),
        )
    if speaking:
        speaking_text = "SPEAKING"
        put_text(
            speaking_text,
            content_right - text_width(speaking_text, 0.42 * scale, max(1, px(1))),
            mode_y,
            0.42 * scale,
            COLOR_ACCENT,
            max(1, px(1)),
        )

    # 3) الجملة — العنصر الأكبر، لأن الشخص المقابل هو من يقرأها.
    # ارتفاعها محكوم كذلك بعرض اللوحة، فلا تتضخم على الشاشات العالية
    # حتى تبدو الكاميرا بجانبها صورة مصغّرة.
    put_text(
        SIGN_LABEL,
        content_left,
        mode_y + px(30),
        0.36 * scale,
        COLOR_TEXT_DIM,
        max(1, px(1)),
    )
    bands = _panel_bands(height, scale, panel_width, mode_y + px(48))
    sentence_top, sentence_bottom = bands["sentence"]
    if arabic_text.strip():
        if not _draw_arabic_paragraph(
            frame, arabic_text, content_left, sentence_top, content_right, sentence_bottom
        ):
            put_text(
                f"TEXT (FALLBACK): {text_sequence or '--'}",
                content_left,
                sentence_bottom - px(6),
                0.5 * scale,
                COLOR_WARN,
                max(1, px(1)),
            )
    else:
        put_text(
            "TEXT: --",
            content_left,
            sentence_bottom - px(10),
            0.62 * scale,
            COLOR_HINT,
            max(1, px(1)),
        )

    # 4) آخر إشارة — تغذية راجعة للناطق نفسه
    sign_y = bands["sign_y"]
    put_text("SIGN", content_left, sign_y, 0.44 * scale, COLOR_TEXT_DIM, max(1, px(1)))
    last_sign = (prediction or "--").upper()
    sign_size = 0.62 * scale
    sign_weight = max(1, px(2))
    while sign_size > 0.3 and text_width(last_sign, sign_size, sign_weight) > panel_width - px(110):
        sign_size -= 0.04
    put_text(
        last_sign,
        content_left + px(72),
        sign_y,
        sign_size,
        COLOR_TEXT,
        sign_weight,
    )

    # 5) كلام الشخص السامع — قناة تانية على الشاشة، بتعامل مختلف عن لغة الإشارة
    speech_top, speech_bottom = bands["speech"]
    _draw_speech_card(
        frame, speech_text, content_left, content_right, speech_top, speech_bottom, scale
    )

    # 6) دليل المفاتيح
    legend_top, legend_bottom = bands["legend"]
    _draw_legend(
        frame,
        content_left,
        content_right,
        legend_top,
        legend_bottom,
        scale,
        active=("R", "C") if arabic_text.strip() else ("SPACE",),
        primary=("R",) if arabic_text.strip() else (),
    )


def _compose_display(camera_frame, display_size=None, stage=STAGE_LIVE, **ui) -> np.ndarray:
    """شاشة البداية كاملة، أو الكاميرا يسارًا ولوحة الخدمة يمينًا في التشغيل."""
    if display_size:
        width, height = display_size
    else:
        width, height = _window_size()
        if width <= 0 or height <= 0:
            height, width = camera_frame.shape[:2]

    if stage == STAGE_START:
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        _draw_start_screen(canvas)
        return canvas

    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = COLOR_PANEL

    frame_height, frame_width = camera_frame.shape[:2]
    frame_aspect = frame_width / frame_height if frame_height > 0 else 0.0
    panel_left, _ = _panel_bounds(width, height, frame_aspect)
    if panel_left > 0:
        canvas[:, :panel_left] = _fit_camera_to_pane(
            camera_frame, panel_left, height
        )

    _draw_realtime_overlay(canvas, frame_aspect=frame_aspect, **ui)
    return canvas


def _render_overlay_preview(
    output_path: str,
    width: int = 1280,
    height: int = 720,
    stage: str = STAGE_LIVE,
    speaking: bool = False,
    arabic_text: str = "مرحبا",
    prediction: str = "baa",
    mode: str = "letters",
    speech_text: str = "",
    word_status: str = "",
) -> str:
    """يرسم شاشة من شاشات الخدمة على إطار اختباري (بدون كاميرا) ويحفظها PNG."""
    # إطار اختباري بنسبة 4:3، نفس نسبة معظم كاميرات اللابتوب
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    for y in range(720):
        ratio = y / 719
        frame[y, :] = (
            int(36 + 24 * ratio),
            int(40 + 28 * ratio),
            int(46 + 30 * ratio),
        )

    display = _compose_display(
        frame,
        display_size=(width, height),
        stage=stage,
        hand_status="HAND DETECTED",
        prediction=prediction,
        text_sequence="baa alef lam meem",
        arabic_text=arabic_text,
        mode=mode,
        speaking=speaking,
        speech_text=speech_text,
        word_status=word_status,
    )
    cv2.imwrite(output_path, display)
    return output_path


def _screen_size() -> tuple[int, int]:
    """مقاس الشاشة بالبكسل إن أمكن قراءته، وإلا (0, 0)."""
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return 0, 0


def _default_window_size() -> tuple[int, int]:
    """مقاس النافذة العادية: الشاشة ناقص هامش شريط العنوان وشريط المهام.

    التطبيق يبدأ بملء الشاشة، وهذا هو المقاس الذي يعود إليه المفتاح F.
    الهامش ثابت بالبكسل لا بالنسبة، فتكبر النافذة مع الشاشة
    وتبقى مقروءة على الشاشات الصغيرة دون أن تخرج عنها.
    """
    screen_width, screen_height = _screen_size()
    if screen_width <= 0 or screen_height <= 0:
        return 1280, 720

    margin_x = max(48, round(screen_width * 0.03))
    margin_y = max(96, round(screen_height * 0.10))
    width = max(640, min(screen_width - margin_x, screen_width))
    height = max(480, min(screen_height - margin_y, screen_height))
    return width, height


def _create_app_window() -> None:
    """Open the display fullscreen, whatever the screen size is.

    The windowed size is set first (screen minus the title and task bars), so
    pressing F has a sensible window to fall back to, then the window is put
    into fullscreen so the first frame already fills the whole screen.
    """
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    width, height = _default_window_size()
    cv2.resizeWindow(WINDOW_NAME, width, height)
    cv2.setWindowProperty(
        WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
    )


def _window_size() -> tuple[int, int]:
    """مقاس منطقة الرسم في النافذة الحالية، أو (0, 0) لو تعذّرت قراءته."""
    try:
        _, _, window_width, window_height = cv2.getWindowImageRect(WINDOW_NAME)
    except Exception:
        return 0, 0
    if window_width <= 0 or window_height <= 0:
        return 0, 0
    return window_width, window_height


def _resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """يغيّر مقاس الإطار بأفضل طريقة: تنعيم عند التصغير وحدّة عند التكبير.

    صورة الكاميرا تُكبَّر لتملأ منطقتها، فالتكبير بالـ CUBIC يطلع أنقى من
    الـ AREA (تكلفته حوالي 0.1 مللي ثانية على 640x480).
    """
    frame_height, frame_width = frame.shape[:2]
    shrinking = width < frame_width or height < frame_height
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(frame, (width, height), interpolation=interpolation)


def _fit_frame(
    frame: np.ndarray,
    target_width: int,
    target_height: int,
    fill: tuple | None = None,
) -> np.ndarray:
    """يحوّل الإطار لمقاس الهدف مع الحفاظ على النسبة (أشرطة سوداء عند اللزوم)."""
    frame_height, frame_width = frame.shape[:2]
    scale = min(target_width / frame_width, target_height / frame_height)
    new_width = max(1, round(frame_width * scale))
    new_height = max(1, round(frame_height * scale))
    resized = _resize_frame(frame, new_width, new_height)

    if fill is None:
        canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    else:
        canvas = np.empty((target_height, target_width, 3), dtype=np.uint8)
        canvas[:] = fill
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def _fill_frame(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """يكبّر الإطار ليغطي المنطقة بالكامل ثم يقص الفائض من الجانبين."""
    frame_height, frame_width = frame.shape[:2]
    scale = max(target_width / frame_width, target_height / frame_height)
    new_width = max(target_width, round(frame_width * scale))
    new_height = max(target_height, round(frame_height * scale))
    resized = _resize_frame(frame, new_width, new_height)
    left = (new_width - target_width) // 2
    top = (new_height - target_height) // 2
    return resized[top:top + target_height, left:left + target_width].copy()


def _fit_camera_to_pane(
    frame: np.ndarray, pane_width: int, pane_height: int
) -> np.ndarray:
    """يضع صورة الكاميرا في منطقة الكاميرا بأكبر حجم وأقل قصّ ممكن.

    لما تكون المنطقة بنفس أبعاد الصورة تملاها بالكامل: لا فراغ ميت ولا قصّ.
    ولو كانت أضيق نقصّ من الجانبين بشرط ألا يتجاوز القصّ الحد المسموح، وإلا
    نعرض الصورة كاملة مع أشرطة صغيرة بدل أن تُقطع يد الناطق من الحافة.
    """
    frame_height, frame_width = frame.shape[:2]
    if frame_width <= 0 or frame_height <= 0 or pane_width <= 0 or pane_height <= 0:
        return frame

    frame_aspect = frame_width / frame_height
    pane_aspect = pane_width / pane_height

    # نسبة القصّ لو غطّت الصورة المنطقة بالكامل، في البعدين
    scale = max(pane_width / frame_width, pane_height / frame_height)
    crop_x = max(0.0, 1.0 - pane_width / (frame_width * scale))
    crop_y = max(0.0, 1.0 - pane_height / (frame_height * scale))
    if max(crop_x, crop_y) <= MAX_CAMERA_CROP_RATIO + 1e-6:
        return _fill_frame(frame, pane_width, pane_height)
    return _fit_frame(frame, pane_width, pane_height, fill=COLOR_PANEL)


def _letterbox_for_window(frame: np.ndarray) -> np.ndarray:
    """Fit the camera frame inside the current window without stretching it."""
    window_width, window_height = _window_size()
    if window_width <= 0 or window_height <= 0:
        return frame
    return _fit_frame(frame, window_width, window_height)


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
        merger = CascadeMerger(dedup)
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
                print("Q: خروج | M: تلقائي/حروف/كلمات | C: مسح | F: ملء الشاشة | Space: مسافة | Backspace: حذف")
                print("T: TTS | S: STT | R: قراءة")
                print("=" * 62)

                last_printed_text = ""
                last_logged_label = ""
                last_spoken_sentence = ""
                spoken_word_count = 0
                started = False
                # العرض يبدأ بملء الشاشة، فالمفتاح F هو الذي يرجع لنافذة عادية
                fullscreen = True
                prev_text = ""
                last_printed_stt_status = ""
                failed_reads = 0
                fps_window_start = time.monotonic()
                fps_window_frames = 0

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

                    # نافذة الكلمات بتتقاس بمدة الإشارة، فبنقيس معدل إطارات
                    # الكاميرا مرة كل ثانية ونظبّط حجم النافذة عليه
                    fps_window_frames += 1
                    fps_elapsed = time.monotonic() - fps_window_start
                    if fps_elapsed >= 1.0:
                        word_tracker.set_fps(fps_window_frames / fps_elapsed)
                        fps_window_frames = 0
                        fps_window_start = time.monotonic()

                    current_mode = state.get_mode()
                    if current_mode == "words":
                        # نموذج الكلمات متدرب على 65 قيمة: شكل اليد + إحداثيات
                        # الرسغ في الصورة، ودي اللي extract_word_frame بيرجّعها
                        features = extractor.extract_word_frame(frame)
                    else:
                        features = extractor.extract_normalized(frame)

                    hand_status = "NO HAND"
                    pred_label = ""
                    conf = 0.0
                    new_word = ""
                    channel_note = ""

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
                                new_word = arabic_word

                        current_text = state.get_sign_text()
                        english_seq = pred_label
                    elif current_mode == "auto":
                        # الوضع التلقائي: الموديلين بيشتغلوا مع بعض — الكلمة
                        # الأول، ولو مفيش كلمة الحروف بتكمّل في نفس الجملة
                        letter_label = ""
                        letter_conf = 0.0
                        if features is not None:
                            letter_label, letter_conf = clf.predict_with_confidence(
                                features[:63]
                            )
                        arabic_char = (
                            FOLDER_TO_ARABIC.get(letter_label, letter_label)
                            if letter_label
                            else None
                        )

                        if words_estimator is None:
                            word_label, word_arabic = "", ""
                            word_conf, word_triggered = 0.0, False
                        else:
                            (
                                word_label,
                                word_arabic,
                                word_conf,
                                word_triggered,
                            ) = word_tracker.push_and_maybe_predict(
                                features, words_estimator
                            )

                        current_text, spoken_unit, source = merger.update(
                            arabic_char,
                            letter_conf,
                            word_arabic,
                            word_conf,
                            word_triggered,
                        )
                        state.set_sign_text(current_text)
                        channel_note = source.upper()

                        if source == "words" and word_label:
                            pred_label = word_label
                            conf = word_conf
                            new_word = spoken_unit
                            hand_status = (
                                "HAND DETECTED"
                                if word_conf >= WORD_CONFIDENCE_THRESHOLD
                                else "UNCERTAIN"
                            )
                        else:
                            pred_label = letter_label
                            conf = letter_conf
                            if features is None:
                                hand_status = "NO HAND"
                            elif letter_conf >= dedup.confidence_threshold:
                                hand_status = "HAND DETECTED"
                            else:
                                hand_status = "UNCERTAIN"

                            if current_text != current_text.rstrip():
                                parts = current_text.split()
                                if len(parts) > spoken_word_count:
                                    new_word = parts[-1]
                                    spoken_word_count = len(parts)

                        english_seq = " ".join(
                            ARABIC_TO_FOLDER.get(ch, ch) for ch in current_text
                        )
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

                    if pred_label and pred_label != last_logged_label:
                        print(
                            f"\n[Model] {pred_label} — confidence {conf:.2f}",
                            flush=True,
                        )
                        last_logged_label = pred_label

                    # النطق: أحدث كلمة فوراً بلا طابور —
                    # والكلمة الجديدة تلغي ما قبلها وتوقف ما يُنطق الآن.
                    if started and tts is not None and tts.auto_speak:
                        unit = ""
                        if current_mode in ("words", "auto"):
                            unit = new_word
                        elif current_text != current_text.rstrip():
                            parts = current_text.split()
                            if len(parts) > spoken_word_count:
                                unit = parts[-1]
                                spoken_word_count = len(parts)
                        if unit:
                            tts.speak_latest(unit)
                            print(f"\n[TTS] ينطق: {unit}")

                    cv2.imshow(
                        WINDOW_NAME,
                        _compose_display(
                            frame,
                            stage=STAGE_LIVE if started else STAGE_START,
                            hand_status=hand_status,
                            prediction=pred_label,
                            text_sequence=english_seq,
                            arabic_text=current_text,
                            mode=current_mode,
                            speaking=bool(tts is not None and tts.is_speaking()),
                            speech_text=stt_text,
                            word_status=channel_note,
                        ),
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if not started:
                        if key == ord(" "):
                            started = True
                            print("\n[App] بدأ التشغيل — وجّه الكاميرا نحو الناطق.")
                        elif key == ord("q"):
                            break
                        elif key == ord("f"):
                            fullscreen = not fullscreen
                            cv2.setWindowProperty(
                                WINDOW_NAME,
                                cv2.WND_PROP_FULLSCREEN,
                                cv2.WINDOW_FULLSCREEN
                                if fullscreen
                                else cv2.WINDOW_NORMAL,
                            )
                        continue

                    if key == ord("q"):
                        break

                    elif key == ord("m"):
                        next_mode = state.cycle_mode()
                        word_tracker.reset()
                        merger.reset()
                        print(f"\n[Mode] الوضع الحالي: {next_mode.upper()}")

                    elif key == ord("f"):
                        fullscreen = not fullscreen
                        cv2.setWindowProperty(
                            WINDOW_NAME,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN
                            if fullscreen
                            else cv2.WINDOW_NORMAL,
                        )
                        print(
                            f"\n[Display] {'ملء الشاشة' if fullscreen else 'نافذة عادية'}"
                        )

                    elif key == ord("c"):
                        dedup.clear()
                        word_tracker.reset()
                        last_printed_text = ""
                        prev_text = ""
                        last_spoken_sentence = ""
                        spoken_word_count = 0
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
                            tts.speak_latest(sign_sentence, force=True)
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
        stage = STAGE_LIVE
        speaking = False
        extra = {}
        for flag, key in (
            ("--arabic-text", "arabic_text"),
            ("--speech-text", "speech_text"),
            ("--word-status", "word_status"),
            ("--prediction", "prediction"),
            ("--mode", "mode"),
            ("--width", "width"),
            ("--height", "height"),
        ):
            if flag in sys.argv and len(sys.argv) > sys.argv.index(flag) + 1:
                value = sys.argv[sys.argv.index(flag) + 1]
                extra[key] = int(value) if key in ("width", "height") else value
        if "--stage" in sys.argv:
            stage_name = sys.argv[sys.argv.index("--stage") + 1]
            if stage_name == "start":
                stage = STAGE_START
            elif stage_name == "speaking":
                speaking = True
        saved_path = _render_overlay_preview(
            output_path, stage=stage, speaking=speaking, **extra
        )
        print(f"[Preview] تم حفظ صورة الواجهة في: {saved_path}")
    else:
        run_realtime()
