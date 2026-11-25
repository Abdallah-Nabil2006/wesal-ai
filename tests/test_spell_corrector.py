"""
test_spell_corrector.py
=======================
اختبارات الوحدة والتكامل لمصحح الإملاء الخاص بلغة الإشارة العربية (Issue #12).
تغطي هذه الاختبارات:
- التطابق المباشر وتطبيع الحروف العربية والتشكيل
- تصحيح أخطاء تشابه شكل اليد في لغة الإشارة (Sign-Aware Edit Distance)
- تصريف الضمائر مع كلمة "اسم" (انا/انت/هو + اسم -> اسمي/اسمك/اسمه)
- حالات عدم اليقين ومنع الاستبدال الخاطئ للكلمات الغريبة أو الفارغة
- التكامل المباشر مع نموذج السياق (ContextSelector)
"""

import os
import sys

# السماح باستيراد الحزمة من الجذر عند التشغيل المباشر
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.nlp.context_model import ContextSelector
from src.nlp.spell_corrector import ArabicSpellCorrector


class TestArabicSpellCorrector:

    def setup_method(self):
        self.corrector = ArabicSpellCorrector(confidence_threshold=0.65)

    def test_exact_matches_and_normalization(self):
        """الكلمات الموجودة في القاموس (حتى مع همزات أو تشكيل) ترجع بثقة 1.0 دون تشويه."""
        for word in ["خالد", "أحمد", "مُحَمَّد", "إيهاب", "عمرو", "عمر"]:
            corrected, conf, candidates = self.corrector.correct(word)
            assert conf == 1.0
            assert len(candidates) >= 1

    def test_sign_similar_letter_corrections(self):
        """تصحيح الأخطاء الناتجة عن تشابه شكل اليد في لغة الإشارة العربية."""
        cases = [
            ("حالد", "خالد"),          # ح / خ
            ("سريم", "كريم"),          # س / ك
            ("غلي", "علي"),            # ع / غ
            ("الفتاخ", "الفتاح"),      # ح / خ
            ("العذيز", "العزيز"),      # د / ذ
        ]
        for noisy, expected in cases:
            corrected, conf, candidates = self.corrector.correct(noisy)
            assert corrected == expected
            assert conf >= 0.65
            assert expected in candidates

    def test_pronoun_name_grammar_resolution(self):
        """تحويل تتابع (ضمير + اسم) إلى الصيغة العربية الصحيحة."""
        assert self.corrector.correct("انا اسم حالد")[0] == "انا اسمي خالد"
        assert self.corrector.correct("انت اسم سريم")[0] == "انت اسمك كريم"
        assert self.corrector.correct("هو اسم غمار")[0] == "هو اسمه عمار"

    def test_uncertainty_and_no_false_replacement(self):
        """حالات عدم اليقين: عدم استبدال الكلمات الغريبة أو غير المؤكدة بنص خاطئ."""
        # 1. كلمات شائعة خارج القاموس وبعيدة عن الأسماء -> تبقى كما هي بثقة 0.0
        for word in ["بطاطس", "كمبيوتر", "جامعة", "تلفزيون", "مستشفى"]:
            corrected, conf, candidates = self.corrector.correct(word)
            assert corrected == word
            assert conf == 0.0
            assert candidates == [word]

        # 2. كلمة قصيرة (3 حروف) تختلف بحرفين -> لا تُستبدل
        assert self.corrector.correct("بدر") == ("بدر", 0.0, ["بدر"])

        # 3. تشديد حد الثقة يمنع التعديلات ذات الثقة الأقل
        strict = ArabicSpellCorrector(confidence_threshold=0.95)
        assert strict.correct("حالد") == ("حالد", 0.0, ["حالد"])

    def test_empty_and_whitespace_inputs(self):
        """التعامل الآمن مع النصوص الفارغة والمسافات المتكررة."""
        assert self.corrector.correct("") == ("", 0.0, [])
        assert self.corrector.correct("     ") == ("", 0.0, [])
        assert self.corrector.correct("   انا    اسم    خالد   ")[0] == "انا اسمي خالد"

    def test_integration_with_context_selector(self):
        """التوافق المباشر بين مرشحات ArabicSpellCorrector و ContextSelector."""
        selector = ContextSelector(n=2).fit([
            "انا اسمي عبد الفتاح",
            "انا اسمي خالد",
            "اهلا يا عبد الفتاح",
        ])

        corrected_text, _, last_candidates = self.corrector.correct("عبد الفتاخ")
        assert corrected_text == "عبد الفتاح"

        best_choice = selector.select_best(last_candidates, ["انا", "اسمي", "عبد"])
        assert best_choice == "الفتاح"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])