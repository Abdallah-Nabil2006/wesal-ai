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
NUM_HAND_LANDMARKS = 21
EXPECTED_FEATURE_DIM = NUM_HAND_LANDMARKS * 3  # 63
WORD_FEATURE_DIM = EXPECTED_FEATURE_DIM + 2  # 65
MIN_SCALE_EPS = 1e-6
MIDDLE_MCP_INDEX = 9  # قاعدة الإصبع الأوسط (محور الكف الأساسي)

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
        min_detection_confidence: float = 0.7,
        align_rotation: bool = False
    ):
        self._closed = False
        self.static_mode = static_mode
        self.align_rotation = align_rotation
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

    @staticmethod
    def _validate_landmarks(landmarks) -> np.ndarray | None:
        """
        Validate that landmarks contains exactly 21 points, each with finite
        numeric (x, y, z) attributes, and return a (21, 3) float32 array.
        """
        if landmarks is None:
            return None

        try:
            landmarks_list = list(landmarks)
        except TypeError:
            return None

        if len(landmarks_list) != NUM_HAND_LANDMARKS:
            return None

        rows = []
        for lm in landmarks_list:
            if not (hasattr(lm, "x") and hasattr(lm, "y") and hasattr(lm, "z")):
                return None
            try:
                x = float(lm.x)
                y = float(lm.y)
                z = float(lm.z)
            except (TypeError, ValueError):
                return None
            rows.append((x, y, z))

        coords = np.asarray(rows, dtype=np.float32)

        if coords.shape != (NUM_HAND_LANDMARKS, 3) or not np.all(np.isfinite(coords)):
            return None

        return coords


    @staticmethod
    def _align_2d_rotation(centered: np.ndarray) -> np.ndarray:
        """
        Rotate (x, y) around the wrist (origin) so the palm axis (0 -> 9)
        points upright along -y, preserving the z depth coordinate.
        """
        vx = float(centered[MIDDLE_MCP_INDEX, 0])
        vy = float(centered[MIDDLE_MCP_INDEX, 1])
        xy_norm = float(np.hypot(vx, vy))

        if xy_norm < MIN_SCALE_EPS:
            return centered

        # الزاوية المطلوبة لتوجيه محور الكف لأعلى (-y في إحداثيات الصورة)
        angle = (-np.pi / 2.0) - float(np.arctan2(vy, vx))
        cos_a = float(np.cos(angle))
        sin_a = float(np.sin(angle))

        rotated = centered.copy()
        x = centered[:, 0]
        y = centered[:, 1]
        rotated[:, 0] = x * cos_a - y * sin_a
        rotated[:, 1] = x * sin_a + y * cos_a
        return rotated

    @classmethod
    def normalize_landmarks(
        cls,
        landmarks,
        align_rotation: bool = False,
    ) -> np.ndarray | None:
        """
        Validate 21 landmarks, center around wrist (Landmark 0),
        optionally align 2D palm rotation, and scale by a single
        3D Euclidean geometric scale into a finite (63,) float32 vector.
        """
        coords = cls._validate_landmarks(landmarks)
        if coords is None:
            return None

        # 1. توسيط النقاط حول الرسغ (Landmark 0 يصبح [0, 0, 0])
        centered = coords - coords[0]

        # 2. تطبيع الدوران في المستوى (اختياري حسب حساسية الحروف للميل)
        if align_rotation:
            centered = cls._align_2d_rotation(centered)

        # 3. التطبيع بمقياس هندسي واحد (أكبر مسافة إقليدية من الرسغ)
        distances = np.linalg.norm(centered, axis=1)
        scale = float(np.max(distances))

        if not np.isfinite(scale) or scale < MIN_SCALE_EPS:
            return None

        normalized = (centered / scale).astype(np.float32, copy=False)
        vector = normalized.reshape(EXPECTED_FEATURE_DIM)

        # تحقق نهائي من الشكل وصلاحية كل القيم
        if vector.shape != (EXPECTED_FEATURE_DIM,) or not np.all(np.isfinite(vector)):
            return None

        return vector

    def extract_normalized(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        Extract 21 hand landmarks from a BGR frame and return a normalized
        63-element float32 vector, or None if no valid hand is detected.
        """
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.use_legacy:
            results = self.hands.process(rgb)
            if not results.multi_hand_landmarks:
                return None
            landmarks = results.multi_hand_landmarks[0].landmark
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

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

        return self.normalize_landmarks(landmarks, align_rotation=self.align_rotation)
    
    def _detect_raw_landmarks(self, frame_bgr: np.ndarray):
        """Internal helper to run MediaPipe detection and return raw 21 landmarks or None."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.use_legacy:
            results = self.hands.process(rgb)
            if not results.multi_hand_landmarks:
                return None
            return results.multi_hand_landmarks[0].landmark

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.static_mode:
            results = self.detector.detect(mp_image)
        else:
            now_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
            self._last_timestamp_ms = timestamp_ms
            results = self.detector.detect_for_video(mp_image, timestamp_ms)

        if not results.hand_landmarks:
            return None
        return results.hand_landmarks[0]

    def extract_word_frame(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        Extract a 65-element float32 vector for dynamic word recognition:
        - [0:63]: identical normalized hand shape vector from normalize_landmarks()
        - [63:65]: relative wrist coordinates (wrist_x, wrist_y) clamped to [0.0, 1.0]
        Returns None if no valid single hand is detected.
        """
        landmarks = self._detect_raw_landmarks(frame_bgr)
        if landmarks is None:
            return None

        shape_vec = self.normalize_landmarks(landmarks, align_rotation=self.align_rotation)
        if shape_vec is None:
            return None

        landmarks_list = list(landmarks)
        wrist = landmarks_list[0]
        wrist_x = float(np.clip(float(wrist.x), 0.0, 1.0))
        wrist_y = float(np.clip(float(wrist.y), 0.0, 1.0))

        if not (np.isfinite(wrist_x) and np.isfinite(wrist_y)):
            return None

        word_vec = np.empty((WORD_FEATURE_DIM,), dtype=np.float32)
        word_vec[:EXPECTED_FEATURE_DIM] = shape_vec
        word_vec[EXPECTED_FEATURE_DIM] = wrist_x
        word_vec[EXPECTED_FEATURE_DIM + 1] = wrist_y
        return word_vec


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
