"""
src/config.py
=============
مصدر الحقيقة الموحد (Single Source of Truth) للمسارات المطلقة، أبعاد الميزات،
وخرائط الحروف والكلمات الرسمية في مشروع Wesal AI.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# المسارات المطلقة للمشروع والملفات المشتركة
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

SAVED_MODELS_DIR: Path = PROJECT_ROOT / "saved_models"
LETTERS_MODEL_PATH: Path = SAVED_MODELS_DIR / "letters_model.pkl"
WORDS_MODEL_PATH: Path = SAVED_MODELS_DIR / "words_model.pkl"
HAND_LANDMARKER_PATH: Path = SAVED_MODELS_DIR / "hand_landmarker.task"

FONT_DIR: Path = PROJECT_ROOT / "assets" / "fonts"

DATA_DIR: Path = PROJECT_ROOT / "data"
LETTERS_DATA_DIR: Path = DATA_DIR / "letters"
WORDS_RAW_DIR: Path = DATA_DIR / "words" / "raw"
WORDS_PROCESSED_DIR: Path = DATA_DIR / "words" / "processed"
# مراجع DTW الذهبية لبوابة الجودة (تُبنى تدريجياً أثناء جمع البيانات)
WORDS_REFERENCES_DIR: Path = DATA_DIR / "words" / "references"

# ---------------------------------------------------------------------------
# أبعاد الميزات والتسلسلات الزمنية
# ---------------------------------------------------------------------------

NUM_HAND_LANDMARKS: int = 21
LETTER_FEATURE_DIM: int = NUM_HAND_LANDMARKS * 3  # 63
WORD_SEQ_LEN: int = 30
WORD_FEATURE_DIM: int = 65  # 63 لشكل اليد المطبّع + (wrist_x, wrist_y)

# ---------------------------------------------------------------------------
# خرائط الحروف العربية (28 حرفاً)
# ---------------------------------------------------------------------------

FOLDER_TO_ARABIC: dict[str, str] = {
    "alef": "ا",
    "baa": "ب",
    "taa": "ت",
    "thaa": "ث",
    "jeem": "ج",
    "haa": "ح",
    "khaa": "خ",
    "dal": "د",
    "thal": "ذ",
    "raa": "ر",
    "zay": "ز",
    "seen": "س",
    "sheen": "ش",
    "sad": "ص",
    "dad": "ض",
    "tah": "ط",
    "zah": "ظ",
    "ain": "ع",
    "ghain": "غ",
    "faa": "ف",
    "qaf": "ق",
    "kaf": "ك",
    "lam": "ل",
    "meem": "م",
    "noon": "ن",
    "heh": "ه",
    "waw": "و",
    "yaa": "ي",
}

ARABIC_TO_FOLDER: dict[str, str] = {
    arabic: folder for folder, arabic in FOLDER_TO_ARABIC.items()
}

# بدائل إملائية شائعة لقبول إدخال المستخدم في أدوات جمع بيانات الحروف
ARABIC_INPUT_ALIASES: dict[str, str] = {
    "أ": "alef",
    "إ": "alef",
    "آ": "alef",
    "هـ": "heh",
    "ى": "yaa",
}

# ---------------------------------------------------------------------------
# خريطة الكلمات الرسمية (11 كلمة) — معتمدة من 3_run_app.py كمرجع للعرض
# ---------------------------------------------------------------------------

WORD_TO_ARABIC: dict[str, str] = {
    "fever": "حمى",
    "good_evening": "مساء الخير",
    "good_morning": "صباح الخير",
    "goodbye": "مع السلامة",
    "headache": "صداع",
    "my_name": "اسمي",
    "no": "لا",
    "ok": "نعم",
    "pain": "ألم",
    "salam": "السلام عليكم",
    "thank_you": "شكراً",
}

# ---------------------------------------------------------------------------
# فئات "مفيش إشارة" — لو نموذج الكلمات اتدرب عليها، بنكتم الإخراج بدل نص
# ---------------------------------------------------------------------------

IDLE_LABELS: frozenset[str] = frozenset({"idle", "no_sign"})
