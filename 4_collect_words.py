"""
4_collect_words.py
==================
أداة جمع بيانات الكلمات المتحركة (Word Data Collector) لمشروع Wesal AI.

تستخدم HandExtractor الموجود لاستخراج متسلسلات الإطارات الخام وحفظ كل تكرار
كملف NumPy مستقل بشكل (T, 63) تحت:
    data/words/raw/<word>/<subject>_<rep>.npy

الهدف الموصى به: 8 إلى 10 تسجيلات مستقلة لكل شخص ولكل كلمة، مع:
- وقفة قصيرة قبل الحركة وبعدها (Pre/Post-motion pause).
- تنويع بسيط في الزاوية والمسافة والسرعة عبر التكرارات.
- التحقق الصارم من سلامة التسجيل وعدم حفظ أي ملف فارغ أو تالف.

طرق التشغيل:
1. التفاعلي (من الكاميرا أو اختيار فيديو):
   python 4_collect_words.py
2. تسجيل مباشر من الكاميرا عبر سطر الأوامر:
   python 4_collect_words.py --person mohamed --word صدر --reps 10
3. استخراج من ملف فيديو أو مجلد فيديوهات:
   python 4_collect_words.py --person mohamed --word صدر --video path/to/video_or_dir --no-preview
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import time
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np

from src.vision.hand_extractor import EXPECTED_FEATURE_DIM, HandExtractor

RAW_WORDS_DIR = Path("data/words/raw")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

DEFAULT_TARGET_REPS = 10
MIN_RECOMMENDED_REPS = 8
MIN_TOTAL_FRAMES = 10
MIN_VALID_FRAMES = 8
MIN_VALID_RATIO = 0.40
PRE_PAUSE_SECONDS = 0.5
POST_PAUSE_SECONDS = 0.5
MAX_NORMALIZED_ABS = 1.05
ZERO_ATOL = 1e-6

WORD_TO_FOLDER: dict[str, str] = {
    "السلام عليكم": "alsalam_alaykom",
    "وداعاً": "wadaan",
    "وداعا": "wadaan",
    "وداع": "wadaan",
    "ودعا": "wadaan",
    "صدر": "sadr",
    "دماغ": "demagh",
    "رأس": "demagh",
    "راس": "demagh",
    "ذراع": "zeraa",
    "تعبان": "taaban",
    "قدم": "qadam",
    "رجل": "qadam",
    "وجع": "alam",
    "ألم": "alam",
    "الم": "alam",
    "بطن": "batn",
    "ظهر": "zahr",
    "دكتور": "doktor",
    "دواء": "dawaa",
    "دوا": "dawaa",
    "مساعدة": "mosaada",
    "نعم": "naam",
    "لا": "laa",
    "شكراً": "shokran",
    "شكرا": "shokran",
}

FOLDER_TO_WORD: dict[str, str] = {
    "alsalam_alaykom": "السلام عليكم",
    "wadaan": "وداعاً",
    "sadr": "صدر",
    "demagh": "دماغ",
    "zeraa": "ذراع",
    "taaban": "تعبان",
    "qadam": "قدم",
    "alam": "وجع",
    "batn": "بطن",
    "zahr": "ظهر",
    "doktor": "دكتور",
    "dawaa": "دواء",
    "mosaada": "مساعدة",
    "naam": "نعم",
    "laa": "لا",
    "shokran": "شكراً",
}

# إرشادات التنويع عبر التكرارات (عربي للطرفية + إنجليزي لشاشة OpenCV)
REP_VARIATION_TIPS: list[tuple[str, str]] = [
    ("زاوية أمامية وسرعة طبيعية", "Normal angle & natural speed"),
    ("زاوية أمامية وسرعة طبيعية", "Normal angle & natural speed"),
    ("إمالة بسيطة لليمين مع مسافة طبيعية", "Slight tilt right, normal distance"),
    ("إمالة بسيطة لليسار مع مسافة طبيعية", "Slight tilt left, normal distance"),
    ("اقتراب بسيط من الكاميرا", "Slightly closer to camera"),
    ("ابتعاد بسيط عن الكاميرا", "Slightly farther from camera"),
    ("تنفيذ الحركة أبطأ قليلاً وبوضوح", "Slightly slower, clear motion"),
    ("تنفيذ الحركة أسرع قليلاً وبوضوح", "Slightly faster, clear motion"),
    ("تغيير بسيط في ارتفاع اليد", "Slight height variation"),
    ("سرعة طبيعية مع تأكيد وقفة البداية والنهاية", "Natural speed, steady start/end pause"),
]


@dataclass
class SavedRecording:
    """بيانات التسجيل الخام المحفوظ لكلمة واحدة."""

    word: str
    subject: str
    rep: int
    file_path: Path
    shape: tuple[int, int]
    valid_frames: int


def sanitize_identifier(value: str, field_name: str = "identifier") -> str:
    """تنظيف معرّف الشخص أو اسم الكلمة لمنع الرموز غير الصالحة أو تداخل المسارات."""
    raw = value.strip()
    if "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"قيمة '{field_name}' غير صالحة: '{value}'.")
    cleaned = re.sub(r"[\s\-]+", "_", raw.lower())
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned).strip("_")
    if not cleaned:
        raise ValueError(
            f"قيمة '{field_name}' غير صالحة: '{value}'. استخدم حروفاً إنجليزية وأرقاماً فقط."
        )
    return cleaned


def resolve_word_folder(word_input: str, allow_custom: bool = True) -> str:
    """تحويل الرقم (1..N) أو الكلمة العربية أو الإنجليزية إلى اسم فولدر موحّد."""
    text = word_input.strip()
    if not text:
        raise ValueError("يجب إدخال اسم الكلمة أو رقمها من القائمة.")

    if text.isdigit():
        menu_keys = list(FOLDER_TO_WORD.keys())
        idx = int(text) - 1
        if 0 <= idx < len(menu_keys):
            return menu_keys[idx]
        raise ValueError(f"الرقم '{text}' خارج نطاق القائمة (1 إلى {len(menu_keys)}).")

    if text in WORD_TO_FOLDER:
        return WORD_TO_FOLDER[text]

    lower_text = text.lower()
    if lower_text in FOLDER_TO_WORD:
        return lower_text

    if allow_custom and re.fullmatch(r"[A-Za-z0-9_\-\s]+", text):
        return sanitize_identifier(text, field_name="word")

    raise ValueError(
        f"الكلمة '{word_input}' غير موجودة في WORD_TO_FOLDER. "
        "اختر رقم الكلمة من القائمة أو اكتب اسماً إنجليزياً صالحاً (مثل: sadr)."
    )


def get_variation_tip(rep_number: int) -> tuple[str, str]:
    """إرجاع نصيحة الزاوية والسرعة للتكرار الحالي (1-indexed)."""
    idx = (max(1, rep_number) - 1) % len(REP_VARIATION_TIPS)
    return REP_VARIATION_TIPS[idx]


def next_rep_number(word_dir: Path, subject: str) -> int:
    """إيجاد رقم التكرار التالي (<subject>_<rep>.npy) دون الكتابة فوق ملفات سابقة."""
    clean_subject = sanitize_identifier(subject, field_name="subject")
    if not word_dir.exists():
        return 1

    pattern = re.compile(rf"^{re.escape(clean_subject)}_(\d+)$")
    max_rep = 0
    for npy_file in word_dir.glob(f"{clean_subject}_*.npy"):
        match = pattern.match(npy_file.stem)
        if match:
            max_rep = max(max_rep, int(match.group(1)))
    return max_rep + 1


def count_existing_reps(
    word: str,
    subject: str,
    raw_root: Path | str = RAW_WORDS_DIR,
) -> int:
    """حساب عدد التكرارات المحفوظة حالياً لشخص وكلمة معينة."""
    word_folder = resolve_word_folder(word)
    clean_subject = sanitize_identifier(subject, field_name="subject")
    word_dir = Path(raw_root) / word_folder
    if not word_dir.is_dir():
        return 0

    pattern = re.compile(rf"^{re.escape(clean_subject)}_(\d+)$")
    return sum(1 for p in word_dir.glob(f"{clean_subject}_*.npy") if pattern.match(p.stem))


def validate_sequence(
    frames: list[np.ndarray | None] | np.ndarray,
    feature_dim: int = EXPECTED_FEATURE_DIM,
    min_total_frames: int = MIN_TOTAL_FRAMES,
    min_valid_frames: int = MIN_VALID_FRAMES,
    min_valid_ratio: float = MIN_VALID_RATIO,
) -> tuple[np.ndarray, int]:
    """التحقق من سلامة متسلسلة الإطارات والحفاظ على الترتيب وثبات F=63.

    الإطارات التي لم تُكتشف فيها اليد (None) تُحفظ كصف صفري للحفاظ على الترتيب
    الزمني وثبات عدد الأعمدة F، مع رفض التسجيل إذا كان فارغاً أو تالفاً أو نسبة
    الاكتشاف فيه أقل من الحد الأدنى.
    """
    if frames is None:
        raise ValueError("التسجيل فارغ (None).")

    if isinstance(frames, np.ndarray):
        if frames.ndim != 2 or frames.shape[1] != feature_dim:
            raise ValueError(
                f"شكل المصفوفة غير صالح: {frames.shape}؛ المتوقع (T, {feature_dim})."
            )
        arr = frames.astype(np.float32, copy=True)
    else:
        frame_list = list(frames)
        if not frame_list:
            raise ValueError("التسجيل فارغ (0 إطار).")

        rows: list[np.ndarray] = []
        for idx, item in enumerate(frame_list):
            if item is None:
                rows.append(np.zeros(feature_dim, dtype=np.float32))
                continue
            vec = np.asarray(item, dtype=np.float32)
            if vec.ndim != 1 or vec.shape[0] != feature_dim:
                raise ValueError(
                    f"الإطار {idx} له شكل غير متطابق {vec.shape}؛ المتوقع ({feature_dim},)."
                )
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"الإطار {idx} يحتوي قيماً غير صالحة (NaN/Inf).")
            rows.append(vec)

        arr = np.vstack(rows).astype(np.float32, copy=False)

    if arr.shape[0] < min_total_frames:
        raise ValueError(
            f"التسجيل قصير جداً ({arr.shape[0]} إطار)؛ الحد الأدنى {min_total_frames} إطارات."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError("التسجيل يحتوي قيماً غير منتهية (NaN أو Inf).")

    valid_mask = ~np.all(np.isclose(arr, 0.0, atol=ZERO_ATOL), axis=1)
    valid_count = int(np.sum(valid_mask))
    if valid_count < min_valid_frames:
        raise ValueError(
            f"عدد الإطارات التي ظهرت فيها اليد قليل جداً ({valid_count}/{arr.shape[0]})؛ "
            f"المطلوب على الأقل {min_valid_frames} إطارات واضحة."
        )

    valid_ratio = valid_count / float(arr.shape[0])
    if valid_ratio < min_valid_ratio:
        raise ValueError(
            f"نسبة ظهور اليد منخفضة جداً ({valid_ratio:.0%})؛ أعد المحاولة بوضوح أفضل."
        )

    if float(np.max(np.abs(arr[valid_mask]))) > MAX_NORMALIZED_ABS:
        raise ValueError("قيم الإحداثيات خارج النطاق الطبيعي المتوقع ([-1, 1]).")

    return arr, valid_count


def save_recording(
    frames: list[np.ndarray | None] | np.ndarray,
    word: str,
    subject: str,
    raw_root: Path | str = RAW_WORDS_DIR,
    rep: int | None = None,
) -> SavedRecording:
    """التحقق من التسجيل وحفظه تحت data/words/raw/<word>/<subject>_<rep>.npy."""
    word_folder = resolve_word_folder(word)
    clean_subject = sanitize_identifier(subject, field_name="subject")

    arr, valid_count = validate_sequence(frames)

    word_dir = Path(raw_root) / word_folder
    word_dir.mkdir(parents=True, exist_ok=True)

    rep_num = rep if rep is not None else next_rep_number(word_dir, clean_subject)
    if rep_num < 1:
        raise ValueError("رقم التكرار يجب أن يكون >= 1.")

    out_path = word_dir / f"{clean_subject}_{rep_num:02d}.npy"
    np.save(out_path, arr)

    return SavedRecording(
        word=word_folder,
        subject=clean_subject,
        rep=rep_num,
        file_path=out_path,
        shape=(int(arr.shape[0]), int(arr.shape[1])),
        valid_frames=valid_count,
    )


def print_collection_instructions(word_folder: str, subject: str, target_reps: int) -> None:
    """عرض تعليمات واضحة قبل بدء التسجيل."""
    arabic_word = FOLDER_TO_WORD.get(word_folder, word_folder)
    print("\n" + "=" * 66)
    print(f"  Wesal AI — تسجيل كلمة: {arabic_word} ({word_folder}) | الشخص: {subject}")
    print("=" * 66)
    print(f"• الهدف: جمع {MIN_RECOMMENDED_REPS}–{target_reps} تسجيلات مستقلة لكل كلمة.")
    print("• حافظ على إضاءة واضحة وظهور اليد بالكامل داخل الكادر.")
    print(
        f"• وقفة قصيرة: ابدأ بوقفة ثابتة ({PRE_PAUSE_SECONDS:.1f}ث) قبل الحركة، "
        f"نفّذ الإشارة، ثم اثبت ({POST_PAUSE_SECONDS:.1f}ث) بعد الحركة."
    )
    print("• نوّع قليلاً بين التكرارات في زاوية اليد والمسافة والسرعة كما سيظهر على الشاشة.")
    print("• مفاتيح التحكم:")
    print("    [Space] أو [R] : بدء التكرار / إنهاء الحركة (مع وقفة البداية والنهاية تلقائياً)")
    print("    [D]            : حذف آخر تكرار محفوظ (إذا أخطأت في أدائه)")
    print("    [Q]            : إنهاء والخروج")
    print("=" * 66 + "\n")


def _draw_hud(
    frame: np.ndarray,
    word_folder: str,
    subject: str,
    current_rep: int,
    target_reps: int,
    phase: str,
    captured_count: int,
    valid_count: int,
    tip_en: str,
) -> None:
    """رسم تعليمات وحالة التسجيل بوضوح على إطار المعاينة."""
    phase_colors = {
        "READY": (0, 220, 0),
        "PRE_PAUSE": (0, 200, 255),
        "RECORDING": (0, 0, 255),
        "POST_PAUSE": (0, 165, 255),
    }
    phase_labels = {
        "READY": "READY - Press [SPACE] to start rep",
        "PRE_PAUSE": "HOLD STILL (pre-motion pause)...",
        "RECORDING": "PERFORM SIGN NOW - Press [SPACE] to finish",
        "POST_PAUSE": "HOLD STILL (post-motion pause)...",
    }
    color = phase_colors.get(phase, (255, 255, 255))

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 105), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"Word: {word_folder} | Subject: {subject} | Rep: {min(current_rep, target_reps)}/{target_reps}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        phase_labels.get(phase, phase) + f" | Frames: {captured_count} (Valid: {valid_count})",
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"Tip: {tip_en} | [D] Undo last  [Q] Quit",
        (12, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 220, 255),
        1,
    )


def record_from_camera(
    word: str,
    subject: str,
    target_reps: int = DEFAULT_TARGET_REPS,
    camera_index: int = 0,
    raw_root: Path | str = RAW_WORDS_DIR,
    pre_pause_sec: float = PRE_PAUSE_SECONDS,
    post_pause_sec: float = POST_PAUSE_SECONDS,
) -> list[SavedRecording]:
    """تسجيل 8–10 تكرارات مستقلة من الكاميرا مع وقفة قبل/بعد الحركة وتعليمات واضحة."""
    word_folder = resolve_word_folder(word)
    clean_subject = sanitize_identifier(subject, field_name="subject")
    if target_reps < 1:
        raise ValueError("target_reps must be >= 1.")

    print_collection_instructions(word_folder, clean_subject, target_reps)

    saved_list: list[SavedRecording] = []
    existing_count = count_existing_reps(word_folder, clean_subject, raw_root=raw_root)
    if existing_count > 0:
        print(f"[INFO] يوجد {existing_count} تسجيل سابق لهذا الشخص والكلمة؛ سيتم استكمال الترقيم.")

    with HandExtractor(static_mode=False) as extractor:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"تعذر فتح الكاميرا رقم {camera_index}.")

        phase = "READY"
        phase_started_at = 0.0
        buffer: list[np.ndarray | None] = []
        valid_in_buffer = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                features = extractor.extract_normalized(frame)

                now = time.monotonic()
                if phase == "PRE_PAUSE":
                    buffer.append(features)
                    if features is not None:
                        valid_in_buffer += 1
                    if now - phase_started_at >= pre_pause_sec:
                        phase = "RECORDING"
                        phase_started_at = now
                elif phase == "RECORDING":
                    buffer.append(features)
                    if features is not None:
                        valid_in_buffer += 1
                elif phase == "POST_PAUSE":
                    buffer.append(features)
                    if features is not None:
                        valid_in_buffer += 1
                    if now - phase_started_at >= post_pause_sec:
                        try:
                            rec = save_recording(
                                frames=buffer,
                                word=word_folder,
                                subject=clean_subject,
                                raw_root=raw_root,
                            )
                            saved_list.append(rec)
                            tip_ar, _ = get_variation_tip(len(saved_list) + 1)
                            print(
                                f"[SAVED {len(saved_list)}/{target_reps}] {rec.file_path} | "
                                f"shape={rec.shape} | valid={rec.valid_frames}/{rec.shape[0]}"
                            )
                            if len(saved_list) < target_reps:
                                print(f"  -> التكرار التالي: {tip_ar}")
                            else:
                                print(
                                    f"\n[ممتاز] تم جمع {len(saved_list)} تسجيلات بنجاح! "
                                    "اضغط [Q] للخروج أو [Space] لإضافة تكرارات إضافية."
                                )
                        except ValueError as err:
                            print(f"[مرفوض] لم يُحفظ التسجيل: {err}")

                        phase = "READY"
                        buffer = []
                        valid_in_buffer = 0

                next_rep_idx = len(saved_list) + 1
                _, tip_en = get_variation_tip(next_rep_idx)
                _draw_hud(
                    frame=frame,
                    word_folder=word_folder,
                    subject=clean_subject,
                    current_rep=next_rep_idx,
                    target_reps=target_reps,
                    phase=phase,
                    captured_count=len(buffer),
                    valid_count=valid_in_buffer,
                    tip_en=tip_en,
                )
                cv2.imshow("Wesal AI - Word Data Collector", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in (ord(" "), ord("r"), ord("R")):
                    if phase == "READY":
                        buffer = []
                        valid_in_buffer = 0
                        phase = "PRE_PAUSE"
                        phase_started_at = now
                    elif phase == "RECORDING":
                        phase = "POST_PAUSE"
                        phase_started_at = now
                elif key in (ord("d"), ord("D")) and phase == "READY" and saved_list:
                    last_rec = saved_list.pop()
                    if last_rec.file_path.exists():
                        last_rec.file_path.unlink()
                    print(f"[UNDO] تم حذف آخر تسجيل: {last_rec.file_path}")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    if len(saved_list) < MIN_RECOMMENDED_REPS:
        print(
            f"[تنبيه] تم حفظ {len(saved_list)} تسجيلات فقط في هذه الجلسة "
            f"(الموصى به {MIN_RECOMMENDED_REPS}–{target_reps} تسجيلات لكل كلمة)."
        )
    return saved_list


def extract_sequence_from_video(
    video_path: Path | str,
    extractor: HandExtractor | None = None,
    show_preview: bool = True,
) -> list[np.ndarray | None]:
    """استخراج متسلسلة الإطارات الخام من ملف فيديو بترتيبها الزمني."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"ملف الفيديو غير موجود: {path}")

    owns_extractor = extractor is None
    active_extractor = extractor if extractor is not None else HandExtractor(static_mode=False)
    frames: list[np.ndarray | None] = []
    cap = cv2.VideoCapture(str(path))

    try:
        if not cap.isOpened():
            raise RuntimeError(f"تعذر فتح ملف الفيديو: {path}")

        valid_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            features = active_extractor.extract_normalized(frame)
            frames.append(features)
            if features is not None:
                valid_count += 1

            if show_preview:
                cv2.putText(
                    frame,
                    f"{path.name} | Frames: {len(frames)} | Valid: {valid_count}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Wesal AI - Word Video Collector (Press Q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if show_preview:
            cv2.destroyAllWindows()
        if owns_extractor:
            active_extractor.close()

    return frames


def process_video_file(
    video_path: Path | str,
    word: str,
    subject: str,
    raw_root: Path | str = RAW_WORDS_DIR,
    extractor: HandExtractor | None = None,
    show_preview: bool = True,
) -> SavedRecording:
    """استخراج والتحقق وحفظ ملف فيديو واحد كمتسلسلة خام .npy."""
    frames = extract_sequence_from_video(
        video_path=video_path,
        extractor=extractor,
        show_preview=show_preview,
    )
    return save_recording(
        frames=frames,
        word=word,
        subject=subject,
        raw_root=raw_root,
    )


def pick_video_files() -> list[str]:
    """فتح نافذة لاختيار ملف فيديو واحد أو أكثر."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    paths = filedialog.askopenfilenames(
        title="اختر فيديو أو أكثر للكلمة",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All Files", "*.*")],
    )
    root.destroy()
    return list(paths)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wesal AI — أداة جمع بيانات الكلمات المتحركة (Word Data Collector)"
    )
    parser.add_argument("-p", "--person", help="معرّف الشخص بالإنجليزية (مثال: mohamed)")
    parser.add_argument("-w", "--word", help="الكلمة بالعربي أو اسمها بالإنجليزية (مثال: صدر / sadr)")
    parser.add_argument(
        "-r",
        "--reps",
        type=int,
        default=DEFAULT_TARGET_REPS,
        help=f"عدد التكرارات المستهدف من الكاميرا (الافتراضي {DEFAULT_TARGET_REPS})",
    )
    parser.add_argument("-v", "--video", help="مسار ملف فيديو أو مجلد فيديوهات للاستخراج")
    parser.add_argument("--no-preview", action="store_true", help="تعطيل نافذة المعاينة للفيديو")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.person or args.word or args.video:
        if not args.person or not args.word:
            parser.error("يجب تمرير --person و --word عند التشغيل من سطر الأوامر.")

        if args.video:
            target = Path(args.video)
            show_preview = not args.no_preview
            if target.is_dir():
                videos = sorted(
                    p for p in target.iterdir()
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
                )
                if not videos:
                    raise ValueError(f"لا توجد ملفات فيديو صالحة في: {target}")
                for vf in videos:
                    try:
                        rec = process_video_file(
                            vf, word=args.word, subject=args.person, show_preview=show_preview
                        )
                        print(f"[SAVED] {vf.name} -> {rec.file_path} (shape={rec.shape})")
                    except Exception as err:
                        print(f"[SKIP] {vf.name}: {err}")
            else:
                rec = process_video_file(
                    target, word=args.word, subject=args.person, show_preview=show_preview
                )
                print(f"[SAVED] {rec.file_path} (shape={rec.shape}, valid={rec.valid_frames})")
            return

        record_from_camera(word=args.word, subject=args.person, target_reps=args.reps)
        return

    print("=== أداة جمع بيانات الكلمات المتحركة - Wesal AI ===")
    print("الكلمات المتاحة (اختر بالرقم أو الاسم الإنجليزي أو العربي):")
    for idx, (folder_key, arabic_label) in enumerate(FOLDER_TO_WORD.items(), start=1):
        print(f"  [{idx:>2}] {folder_key:<16} — {arabic_label}")
    subject_input = input("\n1. أدخل معرّف الشخص بالإنجليزية (مثال: mohamed): ").strip()
    word_input = input("2. أدخل رقم الكلمة (1-16) أو اسمها بالإنجليزي/العربي: ").strip()

    try:
        clean_subject = sanitize_identifier(subject_input, field_name="subject")
        word_folder = resolve_word_folder(word_input)
    except ValueError as err:
        print(f"[خطأ] {err}")
        raise SystemExit(1) from err

    mode = input("3. اضغط [Enter] للتسجيل من الكاميرا (8-10 تكرارات)، أو [1] لاختيار فيديوهات: ").strip()
    if mode == "1":
        files = pick_video_files()
        if not files:
            print("[إلغاء] لم يتم اختيار أي ملف.")
            return
        for vf in files:
            try:
                rec = process_video_file(vf, word=word_folder, subject=clean_subject)
                print(f"[SAVED] {Path(vf).name} -> {rec.file_path} (shape={rec.shape})")
            except Exception as err:
                print(f"[SKIP] {Path(vf).name}: {err}")
    else:
        record_from_camera(word=word_folder, subject=clean_subject, target_reps=DEFAULT_TARGET_REPS)


if __name__ == "__main__":
    main()
