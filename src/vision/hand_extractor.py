import cv2
import mediapipe as mp
import numpy as np


class HandExtractor:
    def __init__(self, static_mode: bool = False, min_detection_confidence: float = 0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_mode,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def extract_normalized(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        يستخرج 21 نقطة لليد ويحولها لمتجه من 63 رقم مطبّع (Normalized).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None

        hand_lms = results.multi_hand_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32)

        # 1. توسيط الإحداثيات حول الرسغ (النقطة 0) لإلغاء تأثير مكان اليد في الكادر
        coords -= coords[0]

        # 2. القسمة على أكبر مسافة لإلغاء تأثير قرب أو بعد اليد عن الكاميرا
        max_val = np.max(np.abs(coords))
        if max_val > 0:
            coords /= max_val

        return coords.flatten()  # 63 رقم