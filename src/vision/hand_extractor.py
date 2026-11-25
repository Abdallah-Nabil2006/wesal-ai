import os
import socket
import time
import urllib.request
import zipfile

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MODEL_PATH = os.path.join(_PROJECT_ROOT, "saved_models", "hand_landmarker.task")
DOWNLOAD_TIMEOUT = 30.0
EXPECTED_MODEL_FILES = {
    "hand_detector.tflite",
    "hand_landmarks_detector.tflite",
}


def is_valid_model_file(path: str) -> bool:
    """Return True if path is a non-empty, structurally valid MediaPipe task archive."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False

    try:
        with zipfile.ZipFile(path, "r") as archive:
            if archive.testzip() is not None:
                return False
            infos = archive.infolist()
            names = {info.filename for info in infos}
            if not EXPECTED_MODEL_FILES.issubset(names):
                return False
            if any(
                info.file_size <= 0
                for info in infos
                if info.filename in EXPECTED_MODEL_FILES
            ):
                return False
    except (zipfile.BadZipFile, OSError):
        return False

    return True


def download_model(timeout: float = DOWNLOAD_TIMEOUT):
    """Download the MediaPipe hand model safely with timeout and validation."""

    if is_valid_model_file(MODEL_PATH):
        return

    model_dir = os.path.dirname(MODEL_PATH)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    temp_path = MODEL_PATH + ".part"

    try:
        if os.path.exists(temp_path):
            os.remove(temp_path)

        print("جاري تحميل نموذج اليد من MediaPipe...")

        with urllib.request.urlopen(MODEL_URL, timeout=timeout) as response:
            with open(temp_path, "wb") as out_file:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out_file.write(chunk)

        if not is_valid_model_file(temp_path):
            raise RuntimeError("Downloaded model file is empty or corrupted.")

        os.replace(temp_path, MODEL_PATH)

        print("تم تحميل نموذج اليد بنجاح.")

    except Exception as error:
        # Remove the temporary file without masking the original error.
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass

        if isinstance(error, (TimeoutError, socket.timeout)):
            raise RuntimeError(
                "انتهت مهلة الاتصال أثناء تحميل نموذج اليد من MediaPipe.\n"
                "تأكد من سرعة اتصال الإنترنت وحاول مرة أخرى."
            ) from error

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
        self._closed = False
        self.static_mode = static_mode
        self._last_timestamp_ms = -1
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

            if not is_valid_model_file(MODEL_PATH):
                download_model()

            if not is_valid_model_file(MODEL_PATH):
                raise RuntimeError(
                    "ملف نموذج اليد غير صالح أو تالف ولا يمكن تحميله."
                )

            try:
                base_options = python.BaseOptions(
                    model_asset_path=MODEL_PATH
                )

                running_mode = (
                    vision.RunningMode.IMAGE
                    if self.static_mode
                    else vision.RunningMode.VIDEO
                )

                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=1,
                    min_hand_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=0.5,
                    running_mode=running_mode,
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

            if self.static_mode:
                results = self.detector.detect(mp_image)
            else:
                now_ms = time.monotonic_ns() // 1_000_000
                timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
                self._last_timestamp_ms = timestamp_ms
                results = self.detector.detect_for_video(mp_image, timestamp_ms)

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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        """Release MediaPipe resources safely."""
        if getattr(self, "_closed", False):
            return
        self._closed = True

        if self.use_legacy:
            hands = getattr(self, "hands", None)
            if hands is not None:
                hands.close()
        else:
            detector = getattr(self, "detector", None)
            if detector is not None:
                detector.close()
