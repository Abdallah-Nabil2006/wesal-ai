"""
src/engine/word_tracker.py
==========================
تحميل نموذج الكلمات الديناميكي، بناء متجه ميزات الإطار، وتتبع النافذة الزمنية.
"""

from __future__ import annotations

from collections import deque
from math import ceil
import os
import pickle

import numpy as np

try:
    import joblib
except ImportError:
    joblib = None

from src.config import (
    IDLE_LABELS,
    WORD_FEATURE_DIM,
    WORD_SEQ_LEN,
    WORD_TO_ARABIC,
    WORDS_MODEL_PATH as _CONFIG_WORDS_MODEL_PATH,
)
from src.vision.sequence_preprocessor import (
    MIN_SEQUENCE_LENGTH,
    MOTION_THRESHOLD as SEQUENCE_MOTION_THRESHOLD,
    process_sequence,
)

WORDS_MODEL_PATH = str(_CONFIG_WORDS_MODEL_PATH)

# نموذج الكلمات اتدرب على 30 إطار لكل إشارة بعد قصّ الصمت وإعادة التوزيع،
# وعلى 65 قيمة لكل إطار: 63 لشكل اليد بعد التطبيع + إحداثيات الرسغ في الصورة.
WORD_WINDOW_SECONDS = 3.0   # مدة الإشارة الواحدة اللي اتدرب عليها الموديل
WORD_WINDOW_FRAMES = 90     # احتياطي لو لسه مقدرناش نقيس معدل إطارات الكاميرا
WORD_MIN_FRAMES = 12        # أقل عدد إطارات قبل ما نحاول نتنبأ
WORD_PAUSE_FRAMES = 10      # توقف قصير بعد الحركة يعني إن الإشارة خلصت
WORD_COOLDOWN_FRAMES = 15   # فاصل بعد كل كلمة عشان ما تتكررش مرتين
WORD_MOTION_THRESHOLD = SEQUENCE_MOTION_THRESHOLD
WORD_CONFIDENCE_THRESHOLD = 0.35
REFERENCE_FPS = 30.0
NO_HAND_RESET_SECONDS = 0.4
TIME_EPSILON = 1e-9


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
        confidence_margin: float = 0.12,
    ):
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.motion_threshold = motion_threshold
        self.confidence_margin = confidence_margin
        # Legacy frame arguments specify durations at the training reference rate.
        self._min_seconds = max(2, min_frames) / REFERENCE_FPS
        self._pause_seconds = max(1, pause_frames) / REFERENCE_FPS
        self._cooldown_seconds = max(0, cooldown_frames) / REFERENCE_FPS
        self._fps = REFERENCE_FPS
        self._frame_seconds = 1 / self._fps
        self._window_frames = max(min_frames, window_frames, 2)
        self._buffer: deque[np.ndarray] = deque(maxlen=self._window_frames)
        self._previous: np.ndarray | None = None
        self._static_run = 0.0
        self._cooldown = 0.0
        self._no_hand_time = 0.0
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
        self._fps = fps
        self._frame_seconds = 1 / fps
        wanted = int(round(fps * WORD_WINDOW_SECONDS))
        wanted = max(2 * ceil(self._min_seconds * fps), min(wanted, 300))
        if wanted == self._window_frames:
            return
        self._window_frames = wanted
        self._buffer = deque(self._buffer, maxlen=wanted)

    def _clear_window(self) -> None:
        self._buffer.clear()
        self._previous = None
        self._static_run = 0.0

    def reset(self) -> None:
        self._clear_window()
        self._no_hand_time = 0.0
        self._cooldown = 0.0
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
        cooling = self._cooldown > TIME_EPSILON
        self._cooldown = max(0.0, self._cooldown - self._frame_seconds)
        if frame_features is None:
            self._no_hand_time += self._frame_seconds
            if self._no_hand_time > NO_HAND_RESET_SECONDS + TIME_EPSILON:
                self._clear_window()
            self._previous = None
            self._static_run = 0.0
            self.status_note = "NO HAND"
            return self._last_result()

        self._no_hand_time = 0.0
        vector = np.asarray(frame_features, dtype=np.float32).reshape(self.feature_dim)
        # Motion is measured per frame, so scale the training threshold to this FPS.
        motion_threshold = self.motion_threshold * REFERENCE_FPS / self._fps
        step_motion = 0.0
        if self._previous is not None:
            step_motion = float(np.mean(np.abs(vector - self._previous)))
        self._previous = vector

        if cooling:
            self.status_note = "COOLDOWN"
            return self._last_result()

        self._buffer.append(vector)
        self._static_run = (
            self._static_run + self._frame_seconds
            if step_motion <= motion_threshold else 0.0
        )

        if len(self._buffer) * self._frame_seconds + TIME_EPSILON < self._min_seconds:
            self.status_note = f"BUFFERING {len(self._buffer)}/{self._window_frames}"
            return self._last_result()

        window_full = len(self._buffer) >= self._window_frames
        if not window_full and self._static_run + TIME_EPSILON < self._pause_seconds:
            self.status_note = f"WATCHING {len(self._buffer)}/{self._window_frames}"
            return self._last_result()

        raw_sequence = np.stack(self._buffer, axis=0).astype(np.float32)
        self._clear_window()
        self._cooldown = self._cooldown_seconds

        if estimator is None:
            self.status_note = "MODEL MISSING"
            return self._last_result()

        try:
            sequence = process_sequence(
                raw_sequence,
                target_length=self.seq_len,
                motion_threshold=motion_threshold,
                min_sequence_length=max(2, ceil(MIN_SEQUENCE_LENGTH * self._fps / REFERENCE_FPS)),
            )
        except ValueError:
            self.status_note = "LOW MOTION"
            return self._last_result()

        batch = sequence[np.newaxis, :, :]  # (1, 30, 65)

        confidence = 1.0
        if hasattr(estimator, "predict_proba"):
            probs = np.asarray(estimator.predict_proba(batch), dtype=float)[0]
            idx = int(np.argmax(probs))
            confidence = float(probs[idx])
            runner_up = float(np.partition(probs, -2)[-2]) if probs.size > 1 else 0.0
            margin = confidence - runner_up
            if (
                confidence + 1e-8 < WORD_CONFIDENCE_THRESHOLD
                or margin + 1e-8 < self.confidence_margin
            ):
                self.status_note = "UNCERTAIN"
                return "", "", confidence, False
            classes = getattr(estimator, "classes_", None)
            label = (
                str(classes[idx])
                if classes is not None
                else str(estimator.predict(batch)[0])
            )
        else:
            label = str(estimator.predict(batch)[0])

        # فئة idle / no_sign معناها إن مفيش إشارة: نكتم الإخراج بدل ما نطلع كلمة
        if label in IDLE_LABELS:
            self.last_word_label = ""
            self.last_word_arabic = ""
            self.last_confidence = confidence
            self.status_note = "IDLE"
            return "", "", confidence, False

        arabic_word = WORD_TO_ARABIC.get(label, label)
        self.last_word_label = label
        self.last_word_arabic = arabic_word
        self.last_confidence = confidence
        self.status_note = "WORD PREDICTED"
        return label, arabic_word, confidence, True
