"""
Arabic Spell Corrector for Egyptian Sign Language (Wesal AI).
Lightweight offline corrector for fingerspelled names + sign-grammar resolution.
"""

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# أسماء الله الحسنى (تُستخدم مفردة أو بعد "عبد" مثل: عبد الفتاح، عبد العزيز، عبد القادر...)
ASMAA_ALLAH = [
    "الله", "الرحمن", "الرحيم", "الملك", "القدوس", "السلام", "المومن", "المهيمن",
    "العزيز", "الجبار", "المتكبر", "الخالق", "الباري", "المصور", "الغفار", "القهار",
    "الوهاب", "الرزاق", "الفتاح", "العليم", "القابض", "الباسط", "الخافض", "الرافع",
    "المعز", "المذل", "السميع", "البصير", "الحكم", "العدل", "اللطيف", "الخبير",
    "الحليم", "العظيم", "الغفور", "الشكور", "العلي", "الكبير", "الحفيظ", "المقيت",
    "الحسيب", "الجليل", "الكريم", "الرقيب", "المجيب", "الواسع", "الحكيم", "الودود",
    "المجيد", "الباعث", "الشهيد", "الحق", "الوكيل", "القوي", "المتين", "الولي",
    "الحميد", "المحصي", "المبدي", "المعيد", "المحيي", "المميت", "الحي", "القيوم",
    "الواجد", "الماجد", "الواحد", "الاحد", "الصمد", "القادر", "المقتدر", "المقدم",
    "الموخر", "الاول", "الاخر", "الظاهر", "الباطن", "الوالي", "المتعالي", "البر",
    "التواب", "المنتقم", "العفو", "الرووف", "المقسط", "الجامع", "الغني", "المغني",
    "المانع", "الضار", "النافع", "النور", "الهادي", "البديع", "الباقي", "الوارث",
    "الرشيد", "الصبور", "الستار",
]

# الأسماء الشائعة + أسماء التيم
COMMON_NAMES = [
    "عبد", "محمد", "محمود", "احمد", "خالد", "عمرو", "عمر", "كريم", "طارق",
    "صلاح", "اسامه", "عثمان", "علي", "عمار", "ايهاب", "يوسف", "مصطفي",
    "ابراهيم", "اسماعيل", "حسن", "حسين", "سعيد", "سعد", "مازن", "زياد",
    "مروان", "ياسين", "ادهم", "رامي", "تامر", "وليد", "هشام", "شريف",
    "مصباح","مدحت","حسام", "اسلام", "بلال", "انس", "حمزه", "سيف", "فارس", "مؤمن",
    "ساره", "مريم", "فاطمه", "ايه", "نور", "سلمي", "هدي", "منى", "ياسمين",
]

DEFAULT_VOCAB = ASMAA_ALLAH + COMMON_NAMES

# الحروف المتشابهة فعلياً في وضع اليد بلغة الإشارة العربية (تكلفة استبدالها 0.4 بدل 1.0)
SIMILAR_SIGNS = {
    ("ج", "ح"), ("ح", "خ"), ("ج", "خ"),
    ("د", "ذ"),
    ("ر", "ز"),
    ("ص", "ض"),
    ("ط", "ظ"),
    ("ع", "غ"),
    ("ف", "ق"),
    ("س", "ك"),
}

# قواعد تصريف إشارة "اسم" حسب الضمير السابق لها
PRONOUN_NAME_RULES = {
    ("انا", "اسم"): ("انا", "اسمي"),
    ("انت", "اسم"): ("انت", "اسمك"),
    ("هو", "اسم"): ("هو", "اسمه"),
}


class ArabicSpellCorrector:
    """مصحح إملائي خفيف للأسماء المتهجّاة مع ضبط قواعد الضمائر."""

    def __init__(
        self,
        custom_words: Optional[Iterable[str]] = None,
        confidence_threshold: float = 0.65,
    ):
        self.threshold = confidence_threshold
        self.vocab: Dict[str, str] = {}     # {الاسم_المطبع: الاسم_الأصلي}
        self.phrases: Dict[str, str] = {}   # {العبارة_المطبعة: العبارة_الأصلية}

        self.add_words(DEFAULT_VOCAB)
        if custom_words:
            self.add_words(custom_words)

    @staticmethod
    def normalize(text: str) -> str:
        """توحيد الحروف العربية وإزالة التشكيل للمقارنة السريعة."""
        text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text.strip())
        replacements = {
            "أ": "ا", "إ": "ا", "آ": "ا", "ء": "ا",
            "ى": "ي", "ئ": "ي",
            "ؤ": "و",
            "ة": "ه",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def add_words(self, words: Iterable[str]) -> None:
        """إضافة أسماء جديدة للقاموس."""
        for item in words:
            for token in item.strip().split():
                norm = self.normalize(token)
                if norm and norm not in self.vocab:
                    self.vocab[norm] = token.strip()

    def add_phrase(self, phrase: str) -> None:
        """تسجيل عبارة أو اسم مركب كامل وكلماته."""
        clean = " ".join(phrase.strip().split())
        if clean:
            self.add_words(clean.split())
            norm_phrase = " ".join(self.normalize(w) for w in clean.split())
            self.phrases[norm_phrase] = clean

    def load_file(self, file_path: str) -> None:
        """توسيع القاموس من ملف نصي خارجي."""
        lines = Path(file_path).read_text(encoding="utf-8").splitlines()
        self.add_words([line for line in lines if line.strip() and not line.startswith("#")])

    @classmethod
    def apply_sign_grammar(cls, tokens: List[str]) -> List[str]:
        """تحويل تتابع (ضمير + اسم) إلى الصيغة العربية الصحيحة (اسمي / اسمك / اسمه)."""
        if len(tokens) < 2:
            return tokens

        resolved = list(tokens)
        for i in range(len(resolved) - 1):
            pair = (cls.normalize(resolved[i]), cls.normalize(resolved[i + 1]))
            if pair in PRONOUN_NAME_RULES:
                resolved[i], resolved[i + 1] = PRONOUN_NAME_RULES[pair]
        return resolved

    def _edit_distance(self, s1: str, s2: str) -> float:
        """حساب مسافة التحرير مع مراعاة تشابه إشارات الحروف."""
        if s1 == s2:
            return 0.0

        dp = [float(j) for j in range(len(s2) + 1)]
        for i, c1 in enumerate(s1, 1):
            new_dp = [float(i)]
            for j, c2 in enumerate(s2, 1):
                if c1 == c2:
                    cost = 0.0
                elif (c1, c2) in SIMILAR_SIGNS or (c2, c1) in SIMILAR_SIGNS:
                    cost = 0.4
                else:
                    cost = 1.0

                new_dp.append(min(new_dp[-1] + 1.0, dp[j] + 1.0, dp[j - 1] + cost))
            dp = new_dp
        return dp[-1]

    def suggest(self, word: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """اقتراح أقرب الأسماء من القاموس مع درجة الثقة."""
        norm = self.normalize(word)
        if not norm:
            return []
        if norm in self.vocab:
            return [(self.vocab[norm], 1.0)]

        max_dist = 1.0 if len(norm) <= 3 else 2.0
        results = []

        for v_norm, v_orig in self.vocab.items():
            if abs(len(norm) - len(v_norm)) > max_dist:
                continue

            dist = self._edit_distance(norm, v_norm)
            if dist <= max_dist:
                conf = round(1.0 - (dist / max(len(norm), len(v_norm))), 2)
                if conf >= self.threshold:
                    results.append((v_orig, conf))

        results.sort(key=lambda x: (-x[1], x[0]))
        return results[:top_k]

    def correct(self, text: str) -> Tuple[str, float, List[str]]:
        """
        تصحيح اسم متهجّى أو جملة مجمّعة وضبط تصريف الضمير مع كلمة (اسم).
        ترجع: (النص المصحح، متوسط الثقة، قائمة المرشحين لآخر كلمة)
        """
        clean = " ".join(text.strip().split())
        if not clean:
            return "", 0.0, []

        # 1. تطبيق قاعدة (أنا/أنت/هو + اسم -> اسمي/اسمك/اسمه)
        tokens = self.apply_sign_grammar(clean.split())

        # 2. لو عبارة كاملة معروفة، مررها فوراً
        norm_full = " ".join(self.normalize(w) for w in tokens)
        if norm_full in self.phrases:
            phrase = self.phrases[norm_full]
            return phrase, 1.0, [phrase]

        # 3. تصحيح الأسماء المتهجّاة (مع تجاهل كلمات الإشارة الثابتة)
        fixed_sign_words = {"انا", "انت", "هو", "اسمي", "اسمك", "اسمه", "اسم"}
        corrected_words = []
        confidences = []
        last_candidates = []

        for token in tokens:
            if self.normalize(token) in fixed_sign_words:
                corrected_words.append(token)
                confidences.append(1.0)
                last_candidates = [token]
                continue

            suggestions = self.suggest(token)
            if suggestions:
                best_word, conf = suggestions[0]
                corrected_words.append(best_word)
                confidences.append(conf)
                last_candidates = [w for w, _ in suggestions]
            else:
                corrected_words.append(token)
                confidences.append(0.0)
                last_candidates = [token]

        avg_conf = round(sum(confidences) / len(confidences), 2)
        return " ".join(corrected_words), avg_conf, last_candidates