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


def download_model():
    """Download the MediaPipe hand model safely."""

    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return

    model_dir = os.path.dirname(MODEL_PATH)
    os.makedirs(model_dir, exist_ok=True)

    temp_path = MODEL_PATH + ".part"

    try:
        if os.path.exists(temp_path):
            os.remove(temp_path)

        print("جاري تحميل نموذج اليد من MediaPipe...")

        urllib.request.urlretrieve(MODEL_URL, temp_path)

        if not os.path.isfile(temp_path) or os.path.getsize(temp_path) == 0:
            raise RuntimeError("Downloaded model file is empty.")

        os.replace(temp_path, MODEL_PATH)

        print("تم تحميل نموذج اليد بنجاح.")

    except Exception as error:
        # Remove the temporary file without masking the original error.
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass

        raise RuntimeError(
            "تعذر تحميل نموذج اليد من MediaPipe.\n"
            "تأكد من اتصال الإنترنت وحاول مرة أخرى.\n"
            "إذا كنت تعمل بدون إنترنت، يجب توفير ملف النموذج محليًا."
        ) from error


class HandExtractor:

    def __init__(
        self,
        static_mode: bool = False,
        min_detection_confidence: float = 0.7
    ):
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

            if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:
                download_model()

            try:
                base_options = python.BaseOptions(
                    model_asset_path=MODEL_PATH
                )

                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=1,
                    min_hand_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=0.5,
                    running_mode=vision.RunningMode.IMAGE,
                )

                self.detector = vision.HandLandmarker.create_from_options(
                    options
                )

            except Exception as error:
                raise RuntimeError(
                    "تعذر تشغيل نموذج اليد. "
                    "قد يكون ملف النموذج تالفًا أو غير متوافق مع إصدار MediaPipe."
                ) from error

    def extract_normalized(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        Extract 21 hand landmarks and convert them into
        a normalized vector containing 63 values.
        """

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.use_legacy:
            results = self.hands.process(rgb)

            if not results.multi_hand_landmarks:
                return None

            landmarks = results.multi_hand_landmarks[0].landmark

        else:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            results = self.detector.detect(mp_image)

            if not results.hand_landmarks:
                return None

            landmarks = results.hand_landmarks[0]

        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32
        )

        # Center coordinates around the wrist.
        coords -= coords[0]

        # Normalize coordinates to remove hand scale differences.
        max_val = np.max(np.abs(coords))

        if max_val > 0:
            coords /= max_val

        return coords.flatten()

    def close(self):
        """Release MediaPipe resources."""

        if self.use_legacy:
            self.hands.close()
        else:
            self.detector.close()
