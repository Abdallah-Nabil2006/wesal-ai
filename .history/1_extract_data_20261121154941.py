import os
import tkinter as tk
from tkinter import filedialog
import cv2
import pandas as pd
from src.vision.hand_extractor import HandExtractor

# قاموس ثابت للـ 28 حرف الأبجدي لمنع أخطاء الكتابة بين أعضاء الفريق
LETTERS_MAP = {
    "1": "alef",    # أ
    "2": "baa",     # ب
    "3": "taa",     # ت
    "4": "thaa",    # ث
    "5": "jeem",    # ج
    "6": "haa",     # ح
    "7": "khaa",    # خ
    "8": "dal",     # د
    "9": "thal",    # ذ
    "10": "raa",    # ر
    "11": "zay",    # ز
    "12": "seen",   # س
    "13": "sheen",  # ش
    "14": "sad",    # ص
    "15": "dad",    # ض
    "16": "tah",    # ط
    "17": "zah",    # ظ
    "18": "ain",    # ع
    "19": "ghain",  # غ
    "20": "faa",    # ف
    "21": "qaf",    # ق
    "22": "kaf",    # ك
    "23": "lam",    # ل
    "24": "meem",   # م
    "25": "noon",   # ن
    "26": "heh",    # هـ
    "27": "waw",    # و
    "28": "yaa",    # ي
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


def extract_to_csv(person_name: str, letter: str, video_source: str | int):
    extractor = HandExtractor(static_mode=False)
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"[خطأ] تعذر فتح الفيديو أو الكاميرا: {video_source}")
        return

    rows = []
    print(f"\nجاري استخراج قراءات حرف ({letter}) لـ ({person_name})...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # عكس الصورة أفقياً إذا كان المصدر كاميرا اللابتوب المباشرة
        if video_source == 0:
            frame = cv2.flip(frame, 1)

        features = extractor.extract_normalized(frame)
        if features is not None:
            rows.append(features)

        cv2.putText(
            frame,
            f"{person_name} | {letter} | Frames: {len(rows)}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Wesal AI - Data Extractor (Press Q to stop)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if not rows:
        print("[تحذير] لم يتم اكتشاف أي يد في الفيديو! تأكد من الإضاءة ووضوح اليد.")
        return

    output_dir = os.path.join("data", "letters", letter)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{person_name}.csv")

    columns = [f"f{i}" for i in range(63)]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_path, index=False)

    print(f"[تم بنجاح] تم حفظ {len(df)} عينة في: {output_path}\n")


if __name__ == "__main__":
    print("=== أداة استخراج بيانات الحروف الـ 28 - Wesal AI ===")
    name = input("1. اكتب اسمك بالإنجليزي (مثال: abdallah / mohamed / khaled): ").strip().lower()
    if not name:
        print("[خطأ] يجب كتابة الاسم!")
        exit(1)

    print("\n2. اختر الحرف من القائمة:")
    for num, label in LETTERS_MAP.items():
        print(f"   [{num}] {label}")

    choice = input("\nاكتب رقم الحرف (1-28): ").strip()
    if choice not in LETTERS_MAP:
        print("[خطأ] رقم غير صحيح! اختر رقماً من 1 إلى 28.")
        exit(1)

    selected_letter = LETTERS_MAP[choice]

    mode = input("\n3. اضغط [1] لاختيار فيديو من الجهاز، أو [Enter] للتصوير بكاميرا اللابتوب: ").strip()
    if mode == "1":
        video_path = pick_video_file()
        if not video_path:
            print("[إلغاء] لم يتم اختيار أي ملف.")
            exit(0)
        extract_to_csv(name, selected_letter, video_path)
    else:
        extract_to_csv(name, selected_letter, 0)