import os
import cv2
from src.vision.hand_extractor import HandExtractor
from src.models.static_classifier import StaticSignClassifier

# تحويل اسم الفولدر لحرف عربي للعرض
FOLDER_TO_ARABIC = {
    "alef": "أ", "baa": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "haa": "ح", "khaa": "خ", "dal": "د", "thal": "ذ", "raa": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "sad": "ص", "dad": "ض",
    "tah": "ط", "zah": "ظ", "ain": "ع", "ghain": "غ", "faa": "ف",
    "qaf": "ق", "kaf": "ك", "lam": "ل", "meem": "م", "noon": "ن",
    "heh": "هـ", "waw": "و", "yaa": "ي",
}


def run_realtime():
    model_path = os.path.join("saved_models", "letters_model.pkl")
    if not os.path.exists(model_path):
        print("[خطأ] ملف الموديل مش موجود! شغل python 2_train_model.py الأول.")
        return

    # تحميل الموديل المتدرب
    clf = StaticSignClassifier()
    clf.model = StaticSignClassifier.load(model_path)

    extractor = HandExtractor(static_mode=False)
    cap = cv2.VideoCapture(0)

    # متغيرات لمنع تكرار الحرف (ب ب ب -> ب واحدة لما يثبت 15 فريم)
    sentence = []
    last_pred = None
    stable_frames = 0
    STABILITY_THRESHOLD = 15  # عدد الفريمات المطلوبة لتأكيد الحرف

    print("=== التشغيل المباشر شغال! اضغط [C] لمسح الكلام، أو [Q] للخروج ===")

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
            if conf >= 0.65:  # لو الموديل واثق فوق 65%
                display_text = f"{pred_folder.upper()} ({conf * 100:.0f}%)"
                color = (0, 255, 0)

                # منطق تثبيت الحرف ومنع التكرار
                if pred_folder == last_pred:
                    stable_frames += 1
                    if stable_frames == STABILITY_THRESHOLD:
                        arabic_char = FOLDER_TO_ARABIC.get(pred_folder, pred_folder)
                        if not sentence or sentence[-1] != arabic_char:
                            sentence.append(arabic_char)
                else:
                    last_pred = pred_folder
                    stable_frames = 1
            else:
                display_text = f"Uncertain ({conf * 100:.0f}%)"
                color = (0, 165, 255)
        else:
            last_pred = None
            stable_frames = 0

        # عرض التوقع اللحظي فوق
        cv2.putText(frame, f"Live: {display_text}", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

        # عرض الحروف المتجمعة تحت (بالإنجليزي في نافذة OpenCV لأن OpenCV مبيكتبش عربي مباشر)
        # ونطبع العربي في الـ Terminal في نفس الوقت
        english_seq = " - ".join([k for ch in sentence for k, v in FOLDER_TO_ARABIC.items() if v == ch])
        cv2.putText(frame, f"Sequence: {english_seq}", (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        if sentence:
            print(f"\rالكلمة المتكونة: {''.join(sentence)}   ", end="", flush=True)

        cv2.imshow("Wesal AI - Real-Time Test (Q: Quit | C: Clear)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence.clear()
            print("\rتم المسح!                        ", end="", flush=True)

    cap.release()
    cv2.destroyAllWindows()
    print()


if __name__ == "__main__":
    run_realtime()