import glob
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.models.static_classifier import StaticSignClassifier


def load_dataset(data_dir=os.path.join("data", "letters")):
    X_list, y_list, groups_list = [], [], []

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Folder not found: {data_dir}")

    for letter_folder in sorted(os.listdir(data_dir)):
        folder_path = os.path.join(data_dir, letter_folder)

        if not os.path.isdir(folder_path):
            continue

        csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))

        for csv_file in csv_files:
            df = pd.read_csv(csv_file)

            if df.empty:
                continue

            if df.shape[1] != 63:
                raise ValueError(
                    f"Expected 63 features in {csv_file}, got {df.shape[1]}"
                )

            X_list.append(df.values)
            y_list.extend([letter_folder] * len(df))
            groups_list.extend([os.path.abspath(csv_file)] * len(df))

    if not X_list:
        raise ValueError("No CSV data found in data/letters!")

    return (
        np.vstack(X_list),
        np.array(y_list),
        np.array(groups_list),
    )


def split_by_recording(X, y, groups, test_size=0.2, random_state=42):
    train_groups = []
    test_groups = []

    for class_name in np.unique(y):
        class_groups = np.unique(groups[y == class_name])

        if len(class_groups) < 2:
            raise ValueError(
                f"Class {class_name} has fewer than 2 recordings."
            )

        class_train, class_test = train_test_split(
            class_groups,
            test_size=test_size,
            random_state=random_state,
        )

        train_groups.extend(class_train)
        test_groups.extend(class_test)

    train_mask = np.isin(groups, train_groups)
    test_mask = np.isin(groups, test_groups)

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    assert set(groups[train_mask]).isdisjoint(set(groups[test_mask]))
    assert set(y_train) == set(y_test)

    return X_train, X_test, y_train, y_test, train_groups, test_groups


if __name__ == "__main__":
    print("Loading Wesal dataset...")

    X, y, groups = load_dataset()

    unique_classes = sorted(np.unique(y))

    print(f"Samples: {len(X)}")
    print(f"Classes: {len(unique_classes)}")
    print(f"Recordings: {len(np.unique(groups))}")

    if len(unique_classes) < 2:
        raise ValueError("At least two classes are required.")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups,
    ) = split_by_recording(X, y, groups)

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Training recordings: {len(train_groups)}")
    print(f"Testing recordings: {len(test_groups)}")

    results_summary = {}
    best_model = None
    best_acc = -1.0
    best_name = ""

    for model_type in ["rf", "svm"]:
        for experiment, copies in [("baseline", 0), ("augmented", 1)]:
            print(f"\n{'=' * 50}")
            print(f"{model_type.upper()} - {experiment.upper()}")
            print(f"{'=' * 50}")

            clf = StaticSignClassifier(
                model_type=model_type,
                random_state=42,
            )

            clf.train(X_train, y_train, copies=copies)
            acc = clf.evaluate(X_test, y_test)

            result_name = f"{model_type}_{experiment}"
            results_summary[result_name] = round(float(acc), 4)

            if acc > best_acc:
                best_acc = acc
                best_model = clf
                best_name = result_name

    os.makedirs("saved_models", exist_ok=True)

    save_path = os.path.join("saved_models", "letters_model.pkl")
    best_model.save(save_path)

    summary_path = os.path.join(
        "saved_models",
        "letters_model_summary.json",
    )

    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "best_model": best_name.upper(),
        "best_accuracy": round(float(best_acc), 4),
        "comparison_accuracy": results_summary,
        "num_classes": len(unique_classes),
        "classes": [str(c) for c in unique_classes],
        "total_samples": int(len(X)),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "training_recordings": len(train_groups),
        "testing_recordings": len(test_groups),
        "split_method": "recording_level",
        "model_file": save_path,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(f"\nBest experiment: {best_name}")
    print(f"Best accuracy: {best_acc * 100:.2f}%")
    print(f"Model saved to: {save_path}")
    print(f"Summary saved to: {summary_path}")
