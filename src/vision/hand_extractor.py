import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join("saved_models", "hand_landmarker.task")


class HandExtractor:
    def __init__(self, static_mode: bool = False, min_detection_confidence: float = 0.7):
        self.use_legacy = hasattr(mp, "solutions")

        if self.use_legacy:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=static_mode,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=0.5,
            )
        else:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            if not os.path.exists(MODEL_PATH):
                os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
                print("جاري تحميل ملف نموذج اليد من MediaPipe (مرة واحدة فقط)...")
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=min_detection_confidence,
                min_tracking_confidence=0.5,
                running_mode=vision.RunningMode.IMAGE,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def extract_normalized(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        يستخرج 21 نقطة لليد ويحولها لمتجه من 63 رقم مطبّع (Normalized).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.use_legacy:
            results = self.hands.process(rgb)
            if not results.multi_hand_landmarks:
                return None
            landmarks = results.multi_hand_landmarks[0].landmark
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = self.detector.detect(mp_image)
            if not results.hand_landmarks:
                return None
            landmarks = results.hand_landmarks[0]

        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

        # 1. توسيط الإحداثيات حول الرسغ (النقطة 0) لإلغاء تأثير مكان اليد في الكادر
        coords -= coords[0]

        # 2. القسمة على أكبر مسافة لإلغاء تأثير قرب أو بعد اليد عن الكاميرا
        max_val = np.max(np.abs(coords))
        if max_val > 0:
            coords /= max_val

        return coords.flatten()  # 63 رقم