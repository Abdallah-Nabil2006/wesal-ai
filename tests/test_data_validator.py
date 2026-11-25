"""
test_data_validator.py
======================
اختبارات وحدة (Unit Tests) لفاحص جودة البيانات (DatasetValidator) في مشروع Wesal AI.
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.validator import DatasetValidator, EXPECTED_COLUMNS


def _make_valid_df(rows: int = 20, seed: int = 42) -> pd.DataFrame:
    """توليد DataFrame مطابق لصيغة مخرجات HandExtractor (63 عموداً، الرسغ عند الصفر)."""
    rng = np.random.default_rng(seed)
    data = rng.uniform(-0.8, 0.8, size=(rows, 63))
    data[:, :3] = 0.0  # تمركز الرسغ حول (0, 0, 0)
    data[:, 3] = 1.0   # ضمان أن القيم في [-1, 1]
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


def _create_letter_csv(base_dir: str, letter: str, filename: str, df: pd.DataFrame) -> str:
    folder = os.path.join(base_dir, letter)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    df.to_csv(path, index=False)
    return path


class TestDatasetValidatorValid:

    def test_valid_dataset_passes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_letter_csv(tmpdir, "alef", "user1.csv", _make_valid_df(40, seed=1))
            _create_letter_csv(tmpdir, "baa", "user1.csv", _make_valid_df(40, seed=2))

            validator = DatasetValidator()
            report = validator.validate_directory(tmpdir)

            assert report.passed is True
            assert report.total_files == 2
            assert report.valid_files == 2
            assert report.failed_files == 0
            assert report.total_samples == 80
            assert len(report.errors) == 0
            text = report.format_report()
            assert "ناجح (PASSED)" in text
            assert "alef" in text
            assert "baa" in text

    def test_does_not_modify_original_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _create_letter_csv(tmpdir, "alef", "user1.csv", _make_valid_df(35))
            _create_letter_csv(tmpdir, "baa", "user1.csv", _make_valid_df(35, seed=9))
            with open(path, "rb") as f:
                before = f.read()

            DatasetValidator().validate_directory(tmpdir)

            with open(path, "rb") as f:
                after = f.read()
            assert before == after


class TestDatasetValidatorErrors:

    def test_missing_directory_fails(self):
        report = DatasetValidator().validate_directory("non_existent_dir_xyz")
        assert report.passed is False
        assert any(e.code == "MISSING_DATA_DIR" for e in report.errors)

    def test_empty_csv_file_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = os.path.join(tmpdir, "alef")
            os.makedirs(folder)
            empty_path = os.path.join(folder, "empty.csv")
            with open(empty_path, "w", encoding="utf-8"):
                pass
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is False
            assert any(e.code == "EMPTY_FILE" for e in report.errors)

    def test_invalid_schema_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_df = pd.DataFrame({"a": [0.1, 0.2], "b": [0.3, 0.4]})
            _create_letter_csv(tmpdir, "alef", "bad.csv", bad_df)
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is False
            assert any(e.code == "INVALID_SCHEMA" for e in report.errors)

    def test_nan_values_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = _make_valid_df(35)
            df.iloc[5, 10] = np.nan
            _create_letter_csv(tmpdir, "alef", "nan.csv", df)
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is False
            assert any(e.code == "NAN_VALUES" for e in report.errors)

    def test_out_of_range_values_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = _make_valid_df(35)
            df.iloc[0, 5] = 2.5
            _create_letter_csv(tmpdir, "alef", "range.csv", df)
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is False
            assert any(e.code == "OUT_OF_RANGE" for e in report.errors)

    def test_non_numeric_values_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = _make_valid_df(35)
            df["f10"] = "text"
            _create_letter_csv(tmpdir, "alef", "str.csv", df)
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is False
            assert any(e.code == "NON_NUMERIC_VALUES" for e in report.errors)

    def test_single_class_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_letter_csv(tmpdir, "alef", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is False
            assert any(e.code == "INSUFFICIENT_CLASSES" for e in report.errors)


class TestDatasetValidatorWarnings:

    def test_wrist_not_centered_warning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = _make_valid_df(35)
            df["f0"] = 0.5  # انحراف في نقطة الرسغ
            _create_letter_csv(tmpdir, "alef", "u.csv", df)
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(35))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is True  # تحذير لا يوقف التدريب في الوضع العادي
            assert any(w.code == "WRIST_NOT_CENTERED" for w in report.warnings)

            strict_report = DatasetValidator(strict=True).validate_directory(tmpdir)
            assert strict_report.passed is False

    def test_class_imbalance_warning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_letter_csv(tmpdir, "alef", "u.csv", _make_valid_df(200, seed=1))
            _create_letter_csv(tmpdir, "baa", "u.csv", _make_valid_df(20, seed=2))

            report = DatasetValidator().validate_directory(tmpdir)
            assert report.passed is True
            assert any(w.code == "CLASS_IMBALANCE" for w in report.warnings)
