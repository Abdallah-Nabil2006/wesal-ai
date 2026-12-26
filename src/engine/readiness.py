"""
src/engine/readiness.py
=======================
فحص جاهزية مكونات Wesal AI قبل التشغيل (دون أي تفاعل ``input()``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import cv2

from src.audio.stt import ArabicSTT
from src.audio.tts import ArabicTTS
from src.config import (
    HAND_LANDMARKER_PATH as _CONFIG_HAND_LANDMARKER_PATH,
    LETTERS_MODEL_PATH as _CONFIG_LETTERS_MODEL_PATH,
    WORDS_MODEL_PATH as _CONFIG_WORDS_MODEL_PATH,
)
from src.nlp.deduplicator import Deduplicator

LETTERS_MODEL_PATH = str(_CONFIG_LETTERS_MODEL_PATH)
MODEL_PATH = LETTERS_MODEL_PATH
WORDS_MODEL_PATH = str(_CONFIG_WORDS_MODEL_PATH)
HAND_LANDMARKER_PATH = str(_CONFIG_HAND_LANDMARKER_PATH)
TRAIN_COMMAND = "python 2_train_model.py"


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
