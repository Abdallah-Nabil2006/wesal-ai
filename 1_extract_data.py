import os
import tkinter as tk
from tkinter import filedialog
import cv2
import pandas as pd
from src.vision.hand_extractor import HandExtractor


# قاموس يربط الحرف العربي باسم الفولدر الإنجليزي الموحد
ARABIC_TO_FOLDER = {
    "أ": "alef",
    "ا": "alef",  # لو حد كتب ألف من غير همزة السكريبت يقبلها برضه
    "ب": "baa",
    "ت": "taa",
    "ث": "thaa",
    "ج": "jeem",
    "ح": "haa",
    "خ": "khaa",
    "د": "dal",
    "ذ": "thal",
    "ر": "raa",
    "ز": "zay",
    "س": "seen",
    "ش": "sheen",
    "ص": "sad",
    "ض": "dad",
    "ط": "tah",
    "ظ": "zah",
    "ع": "ain",
    "غ": "ghain",
    "ف": "faa",
    "ق": "qaf",
    "ك": "kaf",
    "ل": "lam",
    "م": "meem",
    "ن": "noon",
    "ه": "heh",
    "هـ": "heh",
    "و": "waw",
    "ي": "yaa",
    "ى": "yaa",
}


def pick_video_file() -> str:
    """يفتح نافذة ويندوز لاختيار ملف الفيديو بسهولة."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title="اختر فيديو الحرف",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")],
    )
    root.destroy()
    return file_path


def extract_to_csv(person_name: str, folder_name: str, arabic_char: str, video_source: str | int):
    try:
        extractor = HandExtractor(static_mode=False)
    except RuntimeError as error:
        print(f"[خطأ] {error}")
        return

    with extractor:
        cap = cv2.VideoCapture(video_source)
        rows = []

        try:
            if not cap.isOpened():
                print(f"[خطأ] تعذر فتح الفيديو أو الكاميرا: {video_source}")
                return

            print(f"\nجاري استخراج قراءات حرف ({arabic_char} -> {folder_name}) لـ ({person_name})...")

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if video_source == 0:
                    frame = cv2.flip(frame, 1)

                features = extractor.extract_normalized(frame)
                if features is not None:
                    rows.append(features)

                cv2.putText(
                    frame,
                    f"{person_name} | {folder_name} | Frames: {len(rows)}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Wesal AI - Data Extractor (Press Q to stop)", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    if not rows:
        print("[تحذير] لم يتم اكتشاف أي يد في الفيديو! تأكد من الإضاءة ووضوح اليد.")
        return

    output_dir = os.path.join("data", "letters", folder_name)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{person_name}.csv")

    columns = [f"f{i}" for i in range(63)]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_path, index=False)

    print(f"[تم بنجاح] تم حفظ {len(df)} عينة في: {output_path}\n")


if __name__ == "__main__":
    print("=== أداة استخراج بيانات الحروف - Wesal AI ===")
    name = input("Enter your name in English (e.g., abdallah, mohamed, khaled): ").strip().lower()
    if not name:
        print("[خطأ] يجب كتابة الاسم!")
        exit(1)

    char_input = input("2. اكتب الحرف بالعربي (مثال: أ / ب / ق / ع): ").strip()
    if char_input not in ARABIC_TO_FOLDER:
        print(f"[خطأ] الحرف '{char_input}' غير موجود في القائمة! تأكد من كتابة حرف عربي صحيح.")
        exit(1)

    target_folder = ARABIC_TO_FOLDER[char_input]

    mode = input("3. اضغط [1] لاختيار فيديو من الجهاز، أو [Enter] للتصوير بكاميرا اللابتوب: ").strip()
    if mode == "1":
        video_path = pick_video_file()
        if not video_path:
            print("[إلغاء] لم يتم اختيار أي ملف.")
            exit(0)
        extract_to_csv(name, target_folder, char_input, video_path)
    else:
        extract_to_csv(name, target_folder, char_input, 0)