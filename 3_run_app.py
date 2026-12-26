"""
3_run_app.py
============
نقطة تشغيل رشيقة لـ Wesal AI — تفوّض التشغيل إلى ``src/ui/opencv_app.py``
و``src/engine/`` مع إعادة تصدير الرموز للحفاظ الكامل على التوافق الخلفي.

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
  --ui opencv|gradio — واجهة التشغيل (الافتراضي opencv، وgradio اختيارية).
  --preview out.png — يرسم شاشة من شاشات الخدمة على إطار اختباري ويحفظها كصورة.
  --stage start|live|speaking — أي شاشة تُرسم مع --preview (الافتراضي live).
"""

import os
import sys

import cv2

from src.audio.stt import ArabicSTT, STTResult
from src.audio.tts import ArabicTTS
from src.config import (
    ARABIC_TO_FOLDER,
    FOLDER_TO_ARABIC,
    WORD_FEATURE_DIM,
    WORD_SEQ_LEN,
    WORD_TO_ARABIC,
)
from src.engine import (
    AppState,
    FrameSnapshot,
    HAND_LANDMARKER_PATH,
    LETTERS_MODEL_PATH,
    MODEL_PATH,
    ReadinessReport,
    TRAIN_COMMAND,
    WORDS_MODEL_PATH,
    WORD_CONFIDENCE_THRESHOLD,
    WORD_COOLDOWN_FRAMES,
    WORD_MIN_FRAMES,
    WORD_MOTION_THRESHOLD,
    WORD_PAUSE_FRAMES,
    WORD_WINDOW_FRAMES,
    WORD_WINDOW_SECONDS,
    WesalEngine,
    WordWindowTracker,
    _build_word_frame_features,
    _extract_model_estimator,
    _load_words_artifact,
    check_system_readiness,
    make_stt_callback as _make_stt_callback,
    print_readiness_screen,
)
from src.models.static_classifier import StaticSignClassifier
from src.nlp.deduplicator import Deduplicator
from src.ui.arabic_text import (
    ARABIC_FONT_FILES,
    FONT_DIR,
    _ARABIC_RENDERING_AVAILABLE,
    _RAQM_AVAILABLE,
    _arabic_text_mask,
    _draw_arabic_paragraph,
    _draw_arabic_text,
    _fit_arabic_font_size,
    _layout_arabic_lines,
    _load_arabic_font,
    _wrap_arabic_lines,
)
from src.ui.opencv_app import (
    PROJECT_ROOT,
    main as _opencv_main,
    run_realtime as _opencv_run_realtime,
)
from src.ui.opencv_renderer import (
    COLOR_ACCENT,
    COLOR_BAD,
    COLOR_CARD,
    COLOR_CHIP,
    COLOR_HINT,
    COLOR_OK,
    COLOR_PANEL,
    COLOR_SPEECH,
    COLOR_TEXT,
    COLOR_TEXT_DIM,
    COLOR_WARN,
    CONTROL_LEGEND,
    MAX_CAMERA_CROP_RATIO,
    MAX_UI_SCALE,
    MIN_PANEL_WIDTH_RATIO,
    MIN_UI_SCALE,
    PANEL_WIDTH_RATIO,
    SIGN_LABEL,
    SPEECH_LABEL,
    SPEECH_MAX_LINES,
    STAGE_LIVE,
    STAGE_START,
    STATUS_COLORS,
    WINDOW_NAME,
    _compose_display,
    _create_app_window,
    _default_window_size,
    _draw_legend,
    _draw_realtime_overlay,
    _draw_speech_card,
    _draw_start_screen,
    _fill_frame,
    _fit_camera_to_pane,
    _fit_frame,
    _fit_overlay_text,
    _letterbox_for_window,
    _panel_bands,
    _panel_bounds,
    _render_overlay_preview,
    _resize_frame,
    _screen_size,
    _ui_scale,
    _window_size,
)
from src.vision.hand_extractor import HandExtractor


def run_realtime(
    model_path: str = MODEL_PATH,
    landmarker_path: str = HAND_LANDMARKER_PATH,
    camera_index: int = 0,
    words_model_path: str = WORDS_MODEL_PATH,
    *,
    mirror: bool | None = None,
) -> None:
    """يشغّل التطبيق الكامل عبر ``src.ui.opencv_app.run_realtime``."""
    _opencv_run_realtime(
        model_path=model_path,
        landmarker_path=landmarker_path,
        camera_index=camera_index,
        words_model_path=words_model_path,
        mirror=mirror,
        check_readiness_fn=check_system_readiness,
        print_readiness_fn=print_readiness_screen,
        classifier_cls=StaticSignClassifier,
        extractor_cls=HandExtractor,
        tts_cls=ArabicTTS,
        stt_cls=ArabicSTT,
        default_window_size_fn=_default_window_size,
    )


def main(argv: list[str] | None = None) -> None:
    """نقطة الدخول: OpenCV افتراضياً، أو Gradio عبر ``--ui gradio``."""
    args = list(sys.argv if argv is None else argv)
    ui = "opencv"
    if "--ui" in args:
        index = args.index("--ui")
        if len(args) > index + 1:
            ui = args[index + 1].strip().lower()
            args = args[:index] + args[index + 2 :]

    if ui == "gradio":
        from src.ui.gradio_app import main as gradio_main

        gradio_main(args)
        return
    _opencv_main(args)


if __name__ == "__main__":
    main(sys.argv)
