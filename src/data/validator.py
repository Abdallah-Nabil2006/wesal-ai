"""
validator.py
============
فحص آلي وموثق لمدخلات Data Pipeline (ملفات CSV داخل data/letters/) قبل التدريب.

يتحقق هذا الموديل (بوضع القراءة فقط دون تعديل البيانات الأصلية) من:
1. وجود مجلد البيانات ومجلدات الحروف وملفات CSV.
2. سلامة بنية كل ملف CSV: الأعمدة المتوقعة (f0..f62)، وعدم خلوه من الصفوف.
3. صحة القيم الرقمية: عدم وجود NaN أو Inf، والتأكد من التطبيع [-1.0, 1.0].
4. التحقق من تمركز نقطة الرسغ (f0, f1, f2 ≈ 0.0) وجودة العينات (الصفوف الصفرية أو المكررة).
5. توازن الفئات (Class Balance) والحد الأدنى لعدد الحروف والعينات قبل التدريب.
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

EXPECTED_NUM_FEATURES = 63
EXPECTED_COLUMNS = [f"f{i}" for i in range(EXPECTED_NUM_FEATURES)]


@dataclass
class ValidationIssue:
    """يمثل مشكلة أو تحذيراً مكتشفاً أثناء فحص البيانات."""

    file_path: str
    letter: str
    severity: str  # "error" | "warning"
    code: str
    message: str
    details: Optional[Dict[str, Any]] = None


@dataclass
class FileValidationResult:
    """نتيجة فحص ملف CSV واحد."""

    file_path: str
    letter: str
    num_rows: int
    num_cols: int
    passed: bool
    issues: List[ValidationIssue] = field(default_factory=list)


@dataclass
class ValidationReport:
    """التقرير الشامل لجودة مجموعة البيانات."""

    data_dir: str
    passed: bool
    total_files: int
    valid_files: int
    failed_files: int
    total_samples: int
    letters_summary: Dict[str, Dict[str, int]] = field(default_factory=dict)
    issues: List[ValidationIssue] = field(default_factory=list)
    file_results: List[FileValidationResult] = field(default_factory=list)

    @property
    def errors(self) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def format_report(self) -> str:
        """تنسيق تقرير جودة مقروء باللغة العربية للمستخدم."""
        status_text = "ناجح (PASSED)" if self.passed else "فاشل (FAILED)"
        lines = [
            "=" * 60,
            f"تقرير فحص جودة بيانات Wesal AI — الحالة: {status_text}",
            "=" * 60,
            f"مجلد البيانات     : {self.data_dir}",
            f"إجمالي الملفات     : {self.total_files}",
            f"ملفات سليمة        : {self.valid_files}",
            f"ملفات بها أخطاء    : {self.failed_files}",
            f"إجمالي العينات     : {self.total_samples}",
            f"عدد الحروف (الفئات): {len(self.letters_summary)}",
            f"الأخطاء (Errors)   : {len(self.errors)}",
            f"التحذيرات (Warnings): {len(self.warnings)}",
        ]

        if self.letters_summary:
            lines.append("-" * 60)
            lines.append("توزيع العينات لكل حرف:")
            for letter in sorted(self.letters_summary):
                info = self.letters_summary[letter]
                lines.append(
                    f"  - {letter:<8}: {info['samples']:>6} عينة ({info['files']} ملف)"
                )

        if self.errors:
            lines.append("-" * 60)
            lines.append("الأخطاء الحرجة (تمنع التدريب):")
            for err in self.errors:
                lines.append(f"  [خطأ] ({err.code}) {err.file_path}: {err.message}")

        if self.warnings:
            lines.append("-" * 60)
            lines.append("التحذيرات (يُنصح بمراجعتها):")
            for warn in self.warnings:
                lines.append(f"  [تحذير] ({warn.code}) {warn.file_path}: {warn.message}")

        lines.append("=" * 60)
        return "\n".join(lines)


class DatasetValidator:
    """
    فاحص جودة مدخلات Data Pipeline لمشروع Wesal AI.

    لا يقوم هذا الفاحص بتعديل أي ملفات أصلية على القرص.
    """

    def __init__(
        self,
        expected_columns: Optional[List[str]] = None,
        min_classes: int = 2,
        min_samples_per_file: int = 10,
        min_samples_per_class: int = 30,
        imbalance_ratio_threshold: float = 5.0,
        duplicate_ratio_threshold: float = 0.5,
        range_tolerance: float = 1e-4,
        wrist_tolerance: float = 1e-3,
        strict: bool = False,
    ) -> None:
        self.expected_columns = expected_columns or EXPECTED_COLUMNS
        self.min_classes = min_classes
        self.min_samples_per_file = min_samples_per_file
        self.min_samples_per_class = min_samples_per_class
        self.imbalance_ratio_threshold = imbalance_ratio_threshold
        self.duplicate_ratio_threshold = duplicate_ratio_threshold
        self.range_tolerance = range_tolerance
        self.wrist_tolerance = wrist_tolerance
        self.strict = strict

    def validate_file(self, csv_path: str, letter: str) -> FileValidationResult:
        """فحص ملف CSV واحد وإرجاع نتيجته دون تعديل الملف."""
        issues: List[ValidationIssue] = []

        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="EMPTY_FILE",
                    message="الملف فارغ تماماً ولا يحتوي على أعمدة أو بيانات.",
                )
            )
            return FileValidationResult(csv_path, letter, 0, 0, False, issues)
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="READ_ERROR",
                    message=f"تعذر قراءة ملف CSV: {exc}",
                )
            )
            return FileValidationResult(csv_path, letter, 0, 0, False, issues)

        num_rows, num_cols = df.shape

        # 1. التحقق من الأعمدة (العدد والترتيب والأسماء)
        if list(df.columns) != self.expected_columns:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="INVALID_SCHEMA",
                    message=(
                        f"الأعمدة غير مطابقة للصيغة المتوقعة ({len(self.expected_columns)} عموداً: f0..f62). "
                        f"الموجود: {num_cols} عموداً."
                    ),
                    details={"actual_columns": list(df.columns)[:10]},
                )
            )

        # 2. التحقق من عدم خلو البيانات من الصفوف
        if num_rows == 0:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="NO_ROWS",
                    message="الملف يحتوي على ترويسة الأعمدة فقط دون أي عينات.",
                )
            )
            return FileValidationResult(csv_path, letter, num_rows, num_cols, False, issues)

        # 3. التحقق من أن جميع القيم رقمية
        non_numeric_cols = [
            col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])
        ]
        if non_numeric_cols:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="NON_NUMERIC_VALUES",
                    message=f"توجد أعمدة تحتوي على قيم غير رقمية: {non_numeric_cols[:5]}",
                    details={"columns": non_numeric_cols},
                )
            )
            return FileValidationResult(csv_path, letter, num_rows, num_cols, False, issues)

        values = df.to_numpy(dtype=np.float64, copy=False)

        # 4. التحقق من NaN
        nan_count = int(np.isnan(values).sum())
        if nan_count > 0:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="NAN_VALUES",
                    message=f"يحتوي الملف على {nan_count} قيمة مفقودة (NaN).",
                    details={"nan_count": nan_count},
                )
            )

        # 5. التحقق من Inf / -Inf
        inf_count = int(np.isinf(values).sum())
        if inf_count > 0:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="error",
                    code="INF_VALUES",
                    message=f"يحتوي الملف على {inf_count} قيمة لا نهائية (Inf).",
                    details={"inf_count": inf_count},
                )
            )

        # 6. التحقق من مدى التطبيع [-1.0, 1.0] للقيم المنتهية
        finite_mask = np.isfinite(values)
        if finite_mask.any():
            finite_vals = values[finite_mask]
            min_val = float(finite_vals.min())
            max_val = float(finite_vals.max())
            limit = 1.0 + self.range_tolerance
            if min_val < -limit or max_val > limit:
                issues.append(
                    ValidationIssue(
                        file_path=csv_path,
                        letter=letter,
                        severity="error",
                        code="OUT_OF_RANGE",
                        message=(
                            f"القيم خارج النطاق المطبّع [-1, 1] "
                            f"(أقل قيمة={min_val:.4f}، أكبر قيمة={max_val:.4f})."
                        ),
                        details={"min": min_val, "max": max_val},
                    )
                )

        # 7. فحوصات جودة غير قاتلة (Warnings)
        if num_rows < self.min_samples_per_file:
            issues.append(
                ValidationIssue(
                    file_path=csv_path,
                    letter=letter,
                    severity="warning",
                    code="LOW_SAMPLE_COUNT",
                    message=(
                        f"عدد العينات قليل ({num_rows} عينة، "
                        f"الموصى به >= {self.min_samples_per_file})."
                    ),
                )
            )

        if num_cols >= 3 and finite_mask.all():
            # التحقق من أن الرسغ (النقطة 0) متمركز حول الصفر
            wrist_max = float(np.max(np.abs(values[:, :3])))
            if wrist_max > self.wrist_tolerance:
                issues.append(
                    ValidationIssue(
                        file_path=csv_path,
                        letter=letter,
                        severity="warning",
                        code="WRIST_NOT_CENTERED",
                        message=(
                            f"إحداثيات الرسغ (f0..f2) غير متمركزة حول الصفر "
                            f"(أقصى انحراف={wrist_max:.4f})."
                        ),
                    )
                )

            # التحقق من الصفوف الصفرية بالكامل
            zero_rows = int(np.sum(np.all(values == 0.0, axis=1)))
            if zero_rows > 0:
                issues.append(
                    ValidationIssue(
                        file_path=csv_path,
                        letter=letter,
                        severity="warning",
                        code="ZERO_ROWS",
                        message=f"يحتوي الملف على {zero_rows} صفاً صفرياً بالكامل.",
                    )
                )

            # التحقق من نسبة التكرار العالية
            dup_count = int(df.duplicated().sum())
            if num_rows > 1 and (dup_count / num_rows) > self.duplicate_ratio_threshold:
                issues.append(
                    ValidationIssue(
                        file_path=csv_path,
                        letter=letter,
                        severity="warning",
                        code="HIGH_DUPLICATES",
                        message=(
                            f"نسبة الصفوف المكررة مرتفعة ({dup_count}/{num_rows} = "
                            f"{dup_count / num_rows * 100:.1f}%)."
                        ),
                    )
                )

        has_errors = any(
            i.severity == "error" or (self.strict and i.severity == "warning")
            for i in issues
        )
        return FileValidationResult(
            file_path=csv_path,
            letter=letter,
            num_rows=num_rows,
            num_cols=num_cols,
            passed=not has_errors,
            issues=issues,
        )

    def validate_directory(
        self, data_dir: str = os.path.join("data", "letters")
    ) -> ValidationReport:
        """فحص مجلد البيانات بالكامل وإصدار تقرير الجودة."""
        issues: List[ValidationIssue] = []
        file_results: List[FileValidationResult] = []
        letters_summary: Dict[str, Dict[str, int]] = {}

        if not os.path.exists(data_dir):
            issues.append(
                ValidationIssue(
                    file_path=data_dir,
                    letter="*",
                    severity="error",
                    code="MISSING_DATA_DIR",
                    message=f"مجلد البيانات غير موجود: {data_dir}",
                )
            )
            return ValidationReport(
                data_dir=data_dir,
                passed=False,
                total_files=0,
                valid_files=0,
                failed_files=0,
                total_samples=0,
                issues=issues,
            )

        for entry in sorted(os.listdir(data_dir)):
            folder_path = os.path.join(data_dir, entry)
            if not os.path.isdir(folder_path):
                continue

            csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
            if not csv_files:
                continue

            letter_samples = 0
            letter_files = 0

            for csv_file in csv_files:
                res = self.validate_file(csv_file, letter=entry)
                file_results.append(res)
                issues.extend(res.issues)
                letter_files += 1
                if res.passed:
                    letter_samples += res.num_rows

            letters_summary[entry] = {
                "files": letter_files,
                "samples": letter_samples,
            }

        total_files = len(file_results)
        valid_files = sum(1 for r in file_results if r.passed)
        failed_files = total_files - valid_files
        total_samples = sum(r.num_rows for r in file_results if r.passed)

        if total_files == 0:
            issues.append(
                ValidationIssue(
                    file_path=data_dir,
                    letter="*",
                    severity="error",
                    code="NO_CSV_FILES",
                    message=f"لم يتم العثور على أي ملفات CSV داخل: {data_dir}",
                )
            )

        active_classes = [
            letter for letter, info in letters_summary.items() if info["samples"] > 0
        ]
        if len(active_classes) < self.min_classes:
            issues.append(
                ValidationIssue(
                    file_path=data_dir,
                    letter="*",
                    severity="error",
                    code="INSUFFICIENT_CLASSES",
                    message=(
                        f"عدد الحروف الصالحة ({len(active_classes)}) أقل من الحد الأدنى "
                        f"المطلوب للتدريب ({self.min_classes})."
                    ),
                )
            )

        # فحص توازن الفئات (تحذير)
        if len(active_classes) >= 2:
            counts = [letters_summary[c]["samples"] for c in active_classes]
            min_c, max_c = min(counts), max(counts)
            if min_c > 0 and (max_c / min_c) > self.imbalance_ratio_threshold:
                issues.append(
                    ValidationIssue(
                        file_path=data_dir,
                        letter="*",
                        severity="warning",
                        code="CLASS_IMBALANCE",
                        message=(
                            f"يوجد عدم توازن ملحوظ بين الفئات: أكبر فئة ({max_c} عينة) "
                            f"مقابل أصغر فئة ({min_c} عينة)."
                        ),
                    )
                )
            for c in active_classes:
                if letters_summary[c]["samples"] < self.min_samples_per_class:
                    issues.append(
                        ValidationIssue(
                            file_path=os.path.join(data_dir, c),
                            letter=c,
                            severity="warning",
                            code="LOW_CLASS_SAMPLES",
                            message=(
                                f"عدد عينات الحرف '{c}' قليل ({letters_summary[c]['samples']} عينة، "
                                f"الموصى به >= {self.min_samples_per_class})."
                            ),
                        )
                    )

        has_errors = any(
            i.severity == "error" or (self.strict and i.severity == "warning")
            for i in issues
        )

        return ValidationReport(
            data_dir=data_dir,
            passed=not has_errors,
            total_files=total_files,
            valid_files=valid_files,
            failed_files=failed_files,
            total_samples=total_samples,
            letters_summary=letters_summary,
            issues=issues,
            file_results=file_results,
        )


def main() -> int:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "letters")
    validator = DatasetValidator()
    report = validator.validate_directory(data_dir)
    print(report.format_report())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
