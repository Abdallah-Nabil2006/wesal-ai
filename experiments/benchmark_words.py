"""
experiments/benchmark_words.py
==============================
Words - Step 4: تجربة ومقارنة المسارات الثلاثة واختيار الموديل الفائز.

الهدف: benchmark قابل لإعادة التشغيل بيقارن 3 مسارات على **نفس** التقسيمة
Subject-Disjoint اللي بتطلع من ``src.data.word_dataset``، ويولّد تقرير JSON
و Markdown، ويحسم موديل واحد فائز لـ Step 5.

المسارات:

- Track A - Temporal Windows (بداية/وسط/نهاية + إحصائيات زمنية + سرعة وإزاحة)
  مع XGBoost و RandomForest.
- Track B - MiniROCKET من aeon مع RidgeClassifierCV.
- Track C - DTW + k-NN (k = 1, 3, 5) مع نافذة Sakoe-Chiba.

التشغيل:

    python experiments/benchmark_words.py
    python experiments/benchmark_words.py --quick
    python experiments/benchmark_words.py --synthetic --quick   # فحص سريع بدون بيانات

التقارير بتتكتب في ``experiments/reports/`` (مخرجات مولّدة، مش ملفات مصدر).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.word_dataset import (  # noqa: E402
    RANDOM_STATE,
    TEST_SIZE,
    WordDatasetSplit,
    load_word_dataset,
    subject_disjoint_split,
)
from src.models.words.base import (  # noqa: E402
    PRIMARY_METRIC,
    TIE_BREAKERS,
    TrackResult,
    evaluate_model,
    select_winner,
    winner_reason,
)
from src.models.words.dtw_knn import K_VALUES, SAKOE_CHIBA_WINDOW, build_track_c_models  # noqa: E402
from src.models.words.minirocket import build_track_b_models  # noqa: E402
from src.models.words.temporal_xgb import build_track_a_models  # noqa: E402
from src.vision.sequence_preprocessor import (  # noqa: E402
    DEFAULT_PROCESSED_ROOT,
    EXPECTED_FEATURE_DIM,
    TARGET_SEQUENCE_LENGTH,
)

#: مكان التقارير المولّدة (JSON + Markdown).
DEFAULT_OUTPUT_DIR = ROOT_DIR / "experiments" / "reports"

#: قاعدة اختيار الفائز، بتتكتب في التقرير عشان النتيجة تفضل مفهومة بعدين.
SELECTION_RULE = (
    "الفائز = أعلى Macro F1-score على Test؛ عند التعادل: أعلى Accuracy، "
    "وبعدها أقل زمن استدلال لكل عينة. المسارات اللي فشلت مستبعدة."
)


# =====================================
# 1. Models
# =====================================

def build_all_models(
    random_state: int = RANDOM_STATE,
    quick: bool = False,
) -> list[tuple[str, str, object, dict[str, Any]]]:
    """كل موديلات المسارات الثلاثة، بترتيب Track A ثم B ثم C."""
    return [
        *build_track_a_models(random_state=random_state, quick=quick),
        *build_track_b_models(random_state=random_state, quick=quick),
        *build_track_c_models(quick=quick),
    ]


# =====================================
# 2. Data
# =====================================

def make_synthetic_dataset(
    n_words: int = 5,
    n_subjects: int = 8,
    reps_per_subject: int = 3,
    seed: int = 0,
    noise: float = 0.6,
    sequence_length: int = TARGET_SEQUENCE_LENGTH,
    feature_dim: int = EXPECTED_FEATURE_DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    بيانات صناعية بنفس شكل البيانات الحقيقية، لفحص تشغيل الـ benchmark
    بدون مجلد ``data/words/processed`` (اللي مش محفوظ في الريبو).

    كل كلمة ليها نمط دوري بتردد مختلف، وكل شخص بيزوّد إزاحة خاصة بيه،
    فالبيانات فيها إشارة حقيقية قابلة للتعلم + اختلاف بين الأشخاص. مستوى
    الضوضاء ``noise`` متعمّد إنه عالي نسبياً عشان المسارات تتفرّق في النتائج
    بدل ما كلها تطلع 100% على بيانات سهلة.
    """
    rng = np.random.default_rng(seed)
    time_axis = np.linspace(0.0, 1.0, sequence_length, dtype=np.float32)

    sequences: list[np.ndarray] = []
    labels: list[str] = []
    subjects: list[str] = []

    for word_index in range(n_words):
        frequency = word_index + 1
        base = np.sin(2 * np.pi * frequency * time_axis)[:, None]
        word_pattern = np.tile(base, (1, feature_dim))

        for subject_index in range(n_subjects):
            subject_offset = (subject_index - n_subjects / 2) * 0.1
            for _ in range(reps_per_subject):
                jitter = rng.normal(0.0, noise, size=(sequence_length, feature_dim))
                sequences.append(
                    (word_pattern + subject_offset + jitter).astype(np.float32)
                )
                labels.append(f"word_{word_index + 1}")
                subjects.append(f"subject_{subject_index + 1}")

    return (
        np.stack(sequences, axis=0),
        np.asarray(labels),
        np.asarray(subjects),
    )


def load_benchmark_split(
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    synthetic: bool = False,
    synthetic_seed: int = 0,
) -> tuple[WordDatasetSplit, str]:
    """
    يحمّل التقسيمة اللي كل المسارات هتشتغل عليها.

    بيرجّع ``(split, data_source)``، و``data_source`` بتتكتب في التقرير عشان
    يبان إذا كانت النتائج من بيانات حقيقية ولا فحص صناعي.
    """
    if synthetic:
        X, y, subjects = make_synthetic_dataset(seed=synthetic_seed)
        return (
            subject_disjoint_split(X, y, subjects, test_size=test_size, random_state=random_state),
            "synthetic",
        )

    X, y, subjects = load_word_dataset(processed_root=processed_root)
    return (
        subject_disjoint_split(X, y, subjects, test_size=test_size, random_state=random_state),
        "processed",
    )


# =====================================
# 3. Benchmark
# =====================================

def run_benchmark(
    split: WordDatasetSplit,
    random_state: int = RANDOM_STATE,
    quick: bool = False,
    verbose: bool = True,
) -> list[TrackResult]:
    """
    يشغّل كل المسارات على نفس التقسيمة ويرجّع نتائجها.

    المسارات بتتقيّم بنفس الترتيب وبإعدادات ثابتة، وأي مسار بيفشل بيترجع
    ``failed`` بنص الخطأ وبيظهر في التقرير.
    """
    results: list[TrackResult] = []

    for track, name, model, params in build_all_models(random_state=random_state, quick=quick):
        if verbose:
            print(f"  - [{track}] {name} ...", flush=True)

        result = evaluate_model(
            track=track,
            name=name,
            model=model,
            X_train=split.X_train,
            y_train=split.y_train,
            X_test=split.X_test,
            y_test=split.y_test,
            params=params,
        )
        results.append(result)

        if verbose:
            if result.status == "ok":
                print(
                    f"      acc={result.accuracy:.4f}  macro_f1={result.macro_f1:.4f}  "
                    f"infer={result.inference_ms_per_sample:.4f} ms/sample"
                )
            else:
                print(f"      FAILED: {result.error}")

    return results


# =====================================
# 4. Reports
# =====================================

def _library_versions() -> dict[str, str]:
    """إصدارات المكتبات المؤثرة على النتائج (للتكرار)."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for module_name, import_name in (
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("aeon", "aeon"),
    ):
        try:
            module = __import__(import_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:  # noqa: BLE001 - إصدار مكتبة مش موجود مش سبب لفشل التقرير
            versions[module_name] = "not installed"
    return versions


def build_report(
    results: Sequence[TrackResult],
    split: WordDatasetSplit,
    config: dict[str, Any],
) -> dict[str, Any]:
    """يبني تقرير الـ benchmark كـ dict جاهز للتحويل لـ JSON."""
    winner = select_winner(results)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project": "wesal-ai",
        "step": "Words - Step 4 (Words Benchmark)",
        "issue": 65,
        "config": config,
        "split": split.summary(),
        "selection_rule": SELECTION_RULE,
        "primary_metric": PRIMARY_METRIC,
        "tie_breakers": list(TIE_BREAKERS),
        "results": [result.to_dict() for result in results],
        "winner": None
        if winner is None
        else {
            **winner.to_dict(),
            "reason": winner_reason(winner, results),
        },
        "failures": [
            {"track": r.track, "name": r.name, "error": r.error}
            for r in results
            if r.status != "ok"
        ],
    }


def _fmt_metric(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    """تقرير Markdown مقروء: الإعدادات، التقسيمة، جدول النتائج، الفائز، والفشل."""
    config = report["config"]
    split = report["split"]
    lines: list[str] = []

    lines.append("# Words Benchmark - Step 4")
    lines.append("")
    lines.append(f"- تاريخ التوليد: {report['generated_at']}")
    lines.append(f"- مصدر البيانات: `{config.get('data_source')}`")
    lines.append(f"- مجلد البيانات: `{config.get('processed_root')}`")
    lines.append(f"- test_size: {config.get('test_size')} · random_state: {config.get('random_state')}")
    lines.append(f"- الوضع السريع (quick): {config.get('quick')}")
    lines.append("")
    lines.append("## إعدادات التجربة")
    lines.append("")
    lines.append("| الإعداد | القيمة |")
    lines.append("| --- | --- |")
    for key, value in config.get("versions", {}).items():
        lines.append(f"| {key} | {value} |")
    lines.append("")
    lines.append("## التقسيمة Subject-Disjoint")
    lines.append("")
    lines.append("| Train samples | Test samples | Train subjects | Test subjects | Classes |")
    lines.append("| --- | --- | --- | --- | --- |")
    lines.append(
        f"| {split['train_samples']} | {split['test_samples']} | "
        f"{split['train_subjects']} | {split['test_subjects']} | {split['classes']} |"
    )
    lines.append("")
    lines.append("## النتائج")
    lines.append("")
    lines.append("| المسار | الموديل | الحالة | Accuracy | Macro F1 | Inference (ms/sample) | Train (s) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in report["results"]:
        lines.append(
            f"| {row['track']} | {row['name']} | {row['status']} | "
            f"{_fmt_metric(row['accuracy'])} | {_fmt_metric(row['macro_f1'])} | "
            f"{_fmt_metric(row['inference_ms_per_sample'])} | {_fmt_metric(row['train_time_s'], 2)} |"
        )
    lines.append("")
    lines.append(f"**قاعدة الاختيار:** {report['selection_rule']}")
    lines.append("")

    winner = report.get("winner")
    lines.append("## الموديل الفائز")
    lines.append("")
    if winner is None:
        lines.append("مفيش مسار نجح، فمفيش موديل فائز - راجع قسم الفشل.")
    else:
        lines.append(f"**{winner['track']} - {winner['name']}**")
        lines.append("")
        lines.append(
            f"- Macro F1: {_fmt_metric(winner['macro_f1'])} · "
            f"Accuracy: {_fmt_metric(winner['accuracy'])} · "
            f"Inference: {_fmt_metric(winner['inference_ms_per_sample'])} ms/sample"
        )
        lines.append(f"- الإعدادات: `{json.dumps(winner['params'], ensure_ascii=False)}`")
        lines.append(f"- المبرر: {winner['reason']}")
    lines.append("")

    if report["failures"]:
        lines.append("## مسارات فشلت")
        lines.append("")
        for failure in report["failures"]:
            lines.append(f"- **{failure['track']} - {failure['name']}**: `{failure['error']}`")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        "التقرير ده مخرَج مولّد من `experiments/benchmark_words.py`، "
        "أي تعديل يدوي عليه هيتكتب فوقه في التشغيل الجاي."
    )
    lines.append("")

    return "\n".join(lines)


def write_reports(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    timestamp: str | None = None,
) -> tuple[Path, Path]:
    """يكتب تقرير JSON و Markdown في ``output_dir`` ويرجّع مساريهم."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_path / f"words_benchmark_{stamp}.json"
    markdown_path = output_path / f"words_benchmark_{stamp}.md"

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    return json_path, markdown_path


# =====================================
# 5. CLI
# =====================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Words Step 4 - مقارنة مسارات الكلمات واختيار الموديل الفائز.",
    )
    parser.add_argument(
        "--processed-root",
        default=str(DEFAULT_PROCESSED_ROOT),
        help="مجلد البيانات المعالجة (افتراضي: data/words/processed).",
    )
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="نسبة أشخاص الاختبار.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="بذرة التقسيمة والموديلات.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="مجلد التقارير المولّدة.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="إعدادات سريعة (نماذج أصغر) لفحص التشغيل بدل النتائج النهائية.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="يستخدم بيانات صناعية بدل data/words/processed (فحص تشغيل بس).",
    )
    parser.add_argument("--synthetic-seed", type=int, default=0, help="بذرة البيانات الصناعية.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    print("Words Benchmark - Step 4")
    print(f"  data: {args.processed_root} (synthetic={args.synthetic})")
    print(f"  test_size={args.test_size} random_state={args.random_state} quick={args.quick}")

    try:
        split, data_source = load_benchmark_split(
            processed_root=args.processed_root,
            test_size=args.test_size,
            random_state=args.random_state,
            synthetic=args.synthetic,
            synthetic_seed=args.synthetic_seed,
        )
    except (FileNotFoundError, ValueError) as err:
        print(f"\n[خطأ] تعذّر تحميل بيانات الكلمات: {err}", file=sys.stderr)
        print(
            "شغّل خطوات المعالجة (Step 2) الأول، أو استخدم --synthetic لفحص التشغيل.",
            file=sys.stderr,
        )
        return 2

    stats = split.summary()
    print(
        f"  split: train={stats['train_samples']} samples / {stats['train_subjects']} subjects, "
        f"test={stats['test_samples']} samples / {stats['test_subjects']} subjects, "
        f"classes={stats['classes']}"
    )

    print("\nتشغيل المسارات:")
    results = run_benchmark(
        split,
        random_state=args.random_state,
        quick=args.quick,
    )

    config = {
        "processed_root": str(args.processed_root),
        "data_source": data_source,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "quick": args.quick,
        "synthetic_seed": args.synthetic_seed if args.synthetic else None,
        "track_c": {"k_values": list(K_VALUES), "sakoe_chiba_window": SAKOE_CHIBA_WINDOW},
        "versions": _library_versions(),
    }

    report = build_report(results, split, config)
    json_path, markdown_path = write_reports(report, output_dir=args.output_dir)

    winner = report["winner"]
    print("\n" + "=" * 78)
    if winner is None:
        print("[WINNER] لا يوجد: كل المسارات فشلت - راجع التقرير.")
    else:
        print(
            f"[WINNER] {winner['track']} - {winner['name']} | "
            f"Macro F1: {winner['macro_f1']:.4f} | Accuracy: {winner['accuracy']:.4f} | "
            f"Inference: {winner['inference_ms_per_sample']:.4f} ms/sample"
        )
        print(f"  السبب: {winner['reason']}")
    print(f"  التقرير: {json_path}")
    print(f"  التقرير: {markdown_path}")
    print("=" * 78)

    return 0 if winner is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
