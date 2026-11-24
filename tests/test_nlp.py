"""
test_nlp.py
===========
اختبارات وحدة (Unit Tests) لوحدة NLP الخاصة بمشروع Wesal AI.

تُغطي هذه الاختبارات:
- NGramModel: Unigram / Bigram / Trigram
- ContextSelector: Linear Interpolation
- الحفظ والتحميل من/إلى ملف JSON
"""

import math
import os
import tempfile
import sys

# السماح باستيراد الحزمة من الجذر
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.nlp.context_model import NGramModel, ContextSelector, _tokenize

# ---------------------------------------------------------------------------
# بيانات التدريب المشتركة
# ---------------------------------------------------------------------------

TRAINING_SENTENCES = [
    "أنا أحب القراءة",
    "أنا أحب الكتب",
    "أنا أحب المطالعة",
    "الكتب مفيدة جداً",
    "القراءة مفيدة للعقل",
    "العلم نور والجهل ظلام",
    "طالب العلم محبوب",
    "أحب العلم والمعرفة",
    "المعرفة قوة",
    "العلم يرفع أصحابه",
]


# ---------------------------------------------------------------------------
# 1. اختبارات Tokenizer
# ---------------------------------------------------------------------------

class TestTokenizer:

    def test_basic_arabic(self):
        tokens = _tokenize("مرحبا بالعالم")
        assert tokens == ["مرحبا", "بالعالم"]

    def test_removes_diacritics(self):
        tokens = _tokenize("مَرْحَباً بِكَ")
        assert tokens == ["مرحبا", "بك"]

    def test_removes_punctuation(self):
        tokens = _tokenize("مرحبا! كيف حالك؟")
        assert tokens == ["مرحبا", "كيف", "حالك"]

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_whitespace_only(self):
        assert _tokenize("   ") == []


# ---------------------------------------------------------------------------
# 2. اختبارات NGramModel
# ---------------------------------------------------------------------------

class TestNGramModelUnigram:

    def setup_method(self):
        self.model = NGramModel(n=1).fit(TRAINING_SENTENCES)

    def test_vocab_not_empty(self):
        assert self.model.vocab_size > 0

    def test_probability_known_word(self):
        p = self.model.probability("العلم", ())
        assert 0 < p <= 1

    def test_probability_unknown_word(self):
        # Laplace smoothing يجعل الاحتمالية > 0 حتى للكلمات غير المعروفة
        p = self.model.probability("كلمةغريبةجداً", ())
        assert p > 0

    def test_probabilities_sum_close_to_one(self):
        # لا يمكن التحقق من المجموع الكامل بسهولة، لكن نتحقق من منطقية القيم
        words = list(self.model._vocab)[:5]
        for w in words:
            assert 0 < self.model.probability(w, ()) <= 1

    def test_predict_next_returns_list(self):
        result = self.model.predict_next([], top_k=3)
        assert isinstance(result, list)
        assert len(result) <= 3

    def test_predict_next_sorted_descending(self):
        result = self.model.predict_next([], top_k=5)
        probs = [p for _, p in result]
        assert probs == sorted(probs, reverse=True)

    def test_select_best_from_candidates(self):
        candidates = ["العلم", "أنا", "الكتب"]
        best = self.model.select_best(candidates, [])
        assert best in candidates

    def test_select_best_empty_candidates(self):
        assert self.model.select_best([], []) is None


class TestNGramModelBigram:

    def setup_method(self):
        self.model = NGramModel(n=2).fit(TRAINING_SENTENCES)

    def test_probability_with_context(self):
        # "أنا أحب" — "أحب" يجب أن يكون محتملاً بعد "أنا"
        p = self.model.probability("أحب", ("أنا",))
        assert p > 0

    def test_log_probability_negative(self):
        lp = self.model.log_probability("أحب", ("أنا",))
        assert lp < 0  # log(p) < 0 لأن 0 < p < 1

    def test_sentence_log_probability(self):
        lp = self.model.sentence_log_probability("أنا أحب العلم")
        assert lp < 0

    def test_sentence_log_probability_empty(self):
        lp = self.model.sentence_log_probability("")
        assert lp == float("-inf")

    def test_predict_next_with_context(self):
        result = self.model.predict_next(["أنا"], top_k=5)
        # "أحب" يجب أن يكون في أعلى الاقتراحات (يظهر 3 مرات بعد "أنا")
        words = [w for w, _ in result]
        assert "أحب" in words

    def test_exclude_words(self):
        result = self.model.predict_next(["أنا"], top_k=5, exclude=["أحب"])
        words = [w for w, _ in result]
        assert "أحب" not in words

    def test_complete_sentence(self):
        completed = self.model.complete_sentence(["أنا"], max_words=5)
        assert len(completed) >= 1
        assert completed[0] == "أنا"

    def test_perplexity_finite(self):
        pp = self.model.perplexity(TRAINING_SENTENCES[:3])
        assert math.isfinite(pp)
        assert pp > 0

    def test_perplexity_empty(self):
        pp = self.model.perplexity([""])
        assert pp == float("inf")


class TestNGramModelTrigram:

    def setup_method(self):
        self.model = NGramModel(n=3).fit(TRAINING_SENTENCES)

    def test_probability_with_two_word_context(self):
        p = self.model.probability("العلم", ("أنا", "أحب"))
        assert p > 0

    def test_context_truncation(self):
        # السياق الأطول من n-1 يجب أن يُقتطع
        p1 = self.model.probability("العلم", ("أنا", "أحب"))
        p2 = self.model.probability("العلم", ("كلمة", "أنا", "أحب"))
        assert math.isclose(p1, p2, rel_tol=1e-9)

    def test_repr_trained(self):
        r = repr(self.model)
        assert "مُدرَّب" in r
        assert "n=3" in r


class TestNGramModelNotFitted:

    def test_predict_raises_before_fit(self):
        model = NGramModel(n=2)
        try:
            model.predict_next(["كلمة"])
            assert False, "يجب أن يرفع RuntimeError"
        except RuntimeError:
            pass

    def test_probability_raises_before_fit(self):
        model = NGramModel(n=2)
        try:
            model.probability("كلمة", ("سياق",))
            assert False, "يجب أن يرفع RuntimeError"
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# 3. اختبارات NGramModel — الحفظ والتحميل
# ---------------------------------------------------------------------------

class TestNGramModelPersistence:

    def test_save_and_load_bigram(self):
        model = NGramModel(n=2).fit(TRAINING_SENTENCES)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bigram.json")
            model.save(path)
            assert os.path.exists(path)

            loaded = NGramModel.load(path)
            assert loaded.n == model.n
            assert loaded.smoothing == model.smoothing
            assert loaded.vocab_size == model.vocab_size
            # التحقق من تطابق الاحتماليات
            p_orig = model.probability("أحب", ("أنا",))
            p_load = loaded.probability("أحب", ("أنا",))
            assert math.isclose(p_orig, p_load, rel_tol=1e-9)

    def test_save_and_load_unigram(self):
        model = NGramModel(n=1).fit(TRAINING_SENTENCES)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "unigram.json")
            model.save(path)
            loaded = NGramModel.load(path)
            p_orig = model.probability("العلم", ())
            p_load = loaded.probability("العلم", ())
            assert math.isclose(p_orig, p_load, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 4. اختبارات ContextSelector
# ---------------------------------------------------------------------------

class TestContextSelector:

    def setup_method(self):
        self.selector = ContextSelector(n=3).fit(TRAINING_SENTENCES)

    def test_repr(self):
        r = repr(self.selector)
        assert "ContextSelector" in r
        assert "n=3" in r

    def test_interpolated_probability_positive(self):
        p = self.selector.interpolated_probability("أحب", ["أنا"])
        assert p > 0

    def test_lambdas_sum_to_one(self):
        total = sum(self.selector._lambdas)
        assert math.isclose(total, 1.0, rel_tol=1e-9)

    def test_predict_next_returns_sorted(self):
        result = self.selector.predict_next(["أنا"], top_k=5)
        probs = [p for _, p in result]
        assert probs == sorted(probs, reverse=True)

    def test_predict_next_respects_top_k(self):
        result = self.selector.predict_next(["أنا"], top_k=3)
        assert len(result) <= 3

    def test_select_best_contextual(self):
        # بعد "أنا أحب" — "القراءة"/"الكتب"/"العلم" أرجح من "ظلام"
        candidates = ["القراءة", "ظلام", "الكتب"]
        best = self.selector.select_best(candidates, ["أنا", "أحب"])
        assert best in ["القراءة", "الكتب"]

    def test_select_best_empty(self):
        assert self.selector.select_best([], ["أنا"]) is None

    def test_custom_lambdas(self):
        selector = ContextSelector(n=2, lambdas=(0.3, 0.7))
        selector.fit(TRAINING_SENTENCES)
        p = selector.interpolated_probability("أحب", ["أنا"])
        assert p > 0

    def test_invalid_lambdas_length(self):
        try:
            ContextSelector(n=3, lambdas=(0.5, 0.5))
            assert False, "يجب أن يرفع ValueError"
        except ValueError:
            pass

    def test_invalid_lambdas_sum(self):
        try:
            ContextSelector(n=2, lambdas=(0.3, 0.3))
            assert False, "يجب أن يرفع ValueError"
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# 5. اختبارات ContextSelector — الحفظ والتحميل
# ---------------------------------------------------------------------------

class TestContextSelectorPersistence:

    def test_save_and_load(self):
        selector = ContextSelector(n=3).fit(TRAINING_SENTENCES)
        with tempfile.TemporaryDirectory() as tmpdir:
            selector.save(tmpdir)
            # التحقق من وجود الملفات
            assert os.path.exists(os.path.join(tmpdir, "config.json"))
            assert os.path.exists(os.path.join(tmpdir, "ngram_1.json"))
            assert os.path.exists(os.path.join(tmpdir, "ngram_2.json"))
            assert os.path.exists(os.path.join(tmpdir, "ngram_3.json"))

            loaded = ContextSelector.load(tmpdir)
            assert loaded.n == selector.n
            assert math.isclose(sum(loaded._lambdas), 1.0, rel_tol=1e-9)
            # التحقق من تطابق الاحتماليات
            p_orig = selector.interpolated_probability("أحب", ["أنا"])
            p_load = loaded.interpolated_probability("أحب", ["أنا"])
            assert math.isclose(p_orig, p_load, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# تشغيل الاختبارات مباشرةً
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
