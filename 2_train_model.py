import glob
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.models.static_classifier import StaticSignClassifier


def load_dataset(data_dir: str = os.path.join("data", "letters")):
    X_list, y_list = [], []

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"الفولدر غير موجود: {data_dir}")

    for letter_folder in sorted(os.listdir(data_dir)):
        folder_path = os.path.join(data_dir, letter_folder)
        if not os.path.isdir(folder_path):
            continue

        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            if df.empty:
                continue
            X_list.append(df.values)
            y_list.extend([letter_folder] * len(df))

    if not X_list:
        raise ValueError("لا توجد بيانات CSV كافية للتدريب داخل data/letters!")

    X = np.vstack(X_list)
    y = np.array(y_list)
    return X, y


if __name__ == "__main__":
    print("جاري تجميع بيانات الحروف من data/letters/ ...")
    X, y = load_dataset()
    unique_classes = sorted(set(y))
    print(f"تم تحميل {len(X)} عينة موزعة على {len(unique_classes)} حروف: {unique_classes}")

    if len(unique_classes) < 2:
        print("[تنبيه] لازم يكون عندك حرفين على الأقل عشان تدرب الموديل!")
        exit(1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    best_model = None
    best_acc = -1.0
    best_name = ""
    results_summary = {}

    for m_type in ["rf", "svm"]:
        clf = StaticSignClassifier(model_type=m_type, random_state=42)
        clf.train(X_train, y_train, copies=1)
        acc = clf.evaluate(X_test, y_test)
        results_summary[m_type] = round(float(acc), 4)
        if acc > best_acc:
            best_acc = acc
            best_model = clf
            best_name = m_type

    os.makedirs("saved_models", exist_ok=True)
    save_path = os.path.join("saved_models", "letters_model.pkl")
    best_model.save(save_path)

    summary_path = os.path.join("saved_models", "letters_model_summary.json")
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "best_model": best_name.upper(),
        "best_accuracy": round(float(best_acc), 4),
        "comparison_accuracy": results_summary,
        "num_classes": len(unique_classes),
        "classes": [str(c) for c in unique_classes],
        "total_samples": int(len(X)),
        "model_file": save_path,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(f"[تم الحفظ] الموديل الأفضل ({best_name.upper()}) بدقة {best_acc * 100:.2f}% في: {save_path}")
    print(f"[سجل الطراز] تم حفظ ملخص التدريب في: {summary_path}")