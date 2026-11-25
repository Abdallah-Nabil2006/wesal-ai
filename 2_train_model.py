import glob
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data.validator import DatasetValidator
from src.models.static_classifier import StaticSignClassifier


def load_dataset(data_dir: str = os.path.join("data", "letters"), validate: bool = True):
    if validate:
        validator = DatasetValidator()
        report = validator.validate_directory(data_dir)
        print(report.format_report())
        if not report.passed:
            raise ValueError("فشل فحص جودة البيانات! يرجى مراجعة الأخطاء أعلاه قبل التدريب.")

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

    import numpy as np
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

    for m_type in ["svm", "rf"]:
        clf = StaticSignClassifier(model_type=m_type)
        clf.train(X_train, y_train)
        acc = clf.evaluate(X_test, y_test)
        if acc > best_acc:
            best_acc = acc
            best_model = clf
            best_name = m_type

    os.makedirs("saved_models", exist_ok=True)
    save_path = os.path.join("saved_models", "letters_model.pkl")
    best_model.save(save_path)
    print(f"[تم الحفظ] الموديل الأفضل ({best_name.upper()}) بدقة {best_acc * 100:.2f}% في: {save_path}")
