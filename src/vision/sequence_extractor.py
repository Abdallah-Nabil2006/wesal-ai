import cv2
import mediapipe as mp
import numpy as np


class SequenceExtractor:
    def __init__(self, min_detection_confidence: float = 0.7):
        self.mp_hands = mp.solutions.hands

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def extract(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Extract normalized landmarks for both hands from a BGR frame.

        Returns:
            np.ndarray: A float32 vector of shape (126,).
            The first 63 values represent the left hand.
            The last 63 values represent the right hand.
            Missing hands are represented by zeros.
        """
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr must be a NumPy array.")

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have 3 color channels.")

        features = np.zeros(126, dtype=np.float32)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:
            return features

        if not results.multi_handedness:
            return features

        assigned_hands = set()

        for landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness,
        ):
            label = handedness.classification[0].label.lower()

            if label == "left":
                hand_index = 0
            elif label == "right":
                hand_index = 1
            else:
                continue

            if hand_index in assigned_hands:
                continue

            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmarks.landmark],
                dtype=np.float32,
            )

            if coords.shape != (21, 3):
                continue

            if not np.isfinite(coords).all():
                continue

            # Normalize coordinates relative to the wrist.
            coords -= coords[0]

            # Use the wrist-to-middle-finger-MCP distance as palm scale.
            palm_size = np.linalg.norm(coords[9])

            if not np.isfinite(palm_size) or palm_size <= 1e-6:
                continue

            coords /= palm_size

            if not np.isfinite(coords).all():
                continue

            start = hand_index * 63
            end = start + 63

            features[start:end] = coords.flatten()
            assigned_hands.add(hand_index)

        return features

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.hands.close()
