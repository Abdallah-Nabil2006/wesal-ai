"""
src/engine/__init__.py
======================
الواجهة العامة لطبقة المحرك الأساسي المستقل عن واجهة العرض.
"""

from src.engine.readiness import (
    HAND_LANDMARKER_PATH,
    LETTERS_MODEL_PATH,
    MODEL_PATH,
    TRAIN_COMMAND,
    WORDS_MODEL_PATH,
    ReadinessReport,
    check_system_readiness,
    print_readiness_screen,
)
from src.engine.session import WesalEngine, make_stt_callback
from src.engine.state import AppState, FrameSnapshot
from src.engine.word_tracker import (
    WORD_CONFIDENCE_THRESHOLD,
    WORD_COOLDOWN_FRAMES,
    WORD_MIN_FRAMES,
    WORD_MOTION_THRESHOLD,
    WORD_PAUSE_FRAMES,
    WORD_WINDOW_FRAMES,
    WORD_WINDOW_SECONDS,
    WordWindowTracker,
    _build_word_frame_features,
    _extract_model_estimator,
    _load_words_artifact,
)

__all__ = [
    "AppState",
    "FrameSnapshot",
    "HAND_LANDMARKER_PATH",
    "LETTERS_MODEL_PATH",
    "MODEL_PATH",
    "ReadinessReport",
    "TRAIN_COMMAND",
    "WORDS_MODEL_PATH",
    "WORD_CONFIDENCE_THRESHOLD",
    "WORD_COOLDOWN_FRAMES",
    "WORD_MIN_FRAMES",
    "WORD_MOTION_THRESHOLD",
    "WORD_PAUSE_FRAMES",
    "WORD_WINDOW_FRAMES",
    "WORD_WINDOW_SECONDS",
    "WesalEngine",
    "WordWindowTracker",
    "_build_word_frame_features",
    "_extract_model_estimator",
    "_load_words_artifact",
    "check_system_readiness",
    "make_stt_callback",
    "print_readiness_screen",
]
