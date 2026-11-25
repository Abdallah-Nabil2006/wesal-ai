import os
import cv2

from src.vision.hand_extractor import HandExtractor
from src.models.static_classifier import StaticSignClassifier
from src.nlp.deduplicator import Deduplicator


# Convert folder names to Arabic letters
FOLDER_TO_ARABIC = {
    "alef": "أ", "baa": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "haa": "ح", "khaa": "خ", "dal": "د", "thal": "ذ", "raa": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "sad": "ص", "dad": "ض",
    "tah": "ط", "zah": "ظ", "ain": "ع", "ghain": "غ", "faa": "ف",
    "qaf": "ق", "kaf": "ك", "lam": "ل", "meem": "م", "noon": "ن",
    "heh": "هـ", "waw": "و", "yaa": "ي",
}

ARABIC_TO_FOLDER = {
    value: key for key, value in FOLDER_TO_ARABIC.items()
}


def run_realtime():

    model_path = os.path.join("saved_models", "letters_model.pkl")

    if not os.path.exists(model_path):
        print("[Error] Model file not found!")
        print("Run python 2_train_model.py first.")
        return

    # Load trained model
    clf = StaticSignClassifier()
    clf.model = StaticSignClassifier.load(model_path)

    # Initialize hand extractor
    try:
        extractor = HandExtractor(static_mode=False)
    except RuntimeError as error:
        print(f"[Error] {error}")
        return

    with extractor:
        # Initialize Deduplicator
        dedup = Deduplicator(
            stability_threshold=15,
            release_threshold=5,
            confidence_threshold=0.65
        )

        # Open webcam
        cap = cv2.VideoCapture(0)

        try:
            print("=== Wesal AI Started ===")
            print("C: Clear | Space: Add Space | Backspace: Delete | Q: Quit")

            last_printed_text = ""

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                features = extractor.extract_normalized(frame)

                display_text = "No Hand"
                color = (0, 0, 255)

                if features is not None:

                    pred_folder, conf = clf.predict_with_confidence(features)

                    arabic_char = FOLDER_TO_ARABIC.get(
                        pred_folder,
                        pred_folder
                    )

                    # Send prediction to Deduplicator
                    dedup.update(arabic_char, conf)

                    if conf >= 0.65:

                        display_text = f"{pred_folder.upper()} ({conf * 100:.0f}%)"
                        color = (0, 255, 0)

                    else:

                        display_text = f"Uncertain ({conf * 100:.0f}%)"
                        color = (0, 165, 255)

                else:

                    # Hand disappeared
                    dedup.update(None)

                # Get accumulated Arabic text
                current_text = dedup.get_text()

                # Print Arabic text only when it changes
                if current_text != last_printed_text:

                    print(f"\rالكلمة المتكونة: {current_text}       ", end="", flush=True)

                    last_printed_text = current_text

                # Convert Arabic sequence to folder names for OpenCV display
                english_seq = " ".join(
                    ARABIC_TO_FOLDER.get(ch, ch)
                    for ch in current_text
                )

                # Display live prediction
                cv2.putText(
                    frame,
                    f"Live: {display_text}",
                    (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    color,
                    3
                )

                # Display accumulated sequence
                cv2.putText(
                    frame,
                    f"Sequence: {english_seq}",
                    (15, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.imshow("Wesal AI - Real-Time Test", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):

                    dedup.clear()
                    last_printed_text = ""

                    print("\rتم مسح النص بالكامل!             ", end="", flush=True)

                elif key == ord(" "):

                    dedup.add_space()

                elif key == 8 or key == 127:

                    dedup.backspace()
        finally:
            cap.release()
            cv2.destroyAllWindows()

        print("\nFinal Text:", dedup.get_text())


if __name__ == "__main__":
    run_realtime()