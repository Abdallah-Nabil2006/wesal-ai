"""
context_model.py
================
نموذج السياق باستخدام N-gram لاختيار الكلمات الأنسب سياقياً.

يدعم هذا الموديل:
- بناء نموذج N-gram (Unigram / Bigram / Trigram) من نصوص التدريب.
- حساب الاحتمالات مع Laplace smoothing لتجنب صفر الاحتمالية.
- اقتراح الكلمة التالية الأرجح بناءً على السياق السابق.
- تصحيح الجملة باختيار أعلى كلمة احتمالاً من قائمة مرشحة.
- حفظ وتحميل النموذج من/إلى ملف JSON.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Tokenizer helper
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """تقسيم النص العربي إلى كلمات بعد تنظيفه."""
    # إزالة التشكيل (Diacritics)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    # إزالة علامات الترقيم العربية والغربية، والاحتفاظ بالحروف والأرقام والمسافات
    text = re.sub(r"[^\u0621-\u063A\u0641-\u064A\u0660-\u0669\s]", " ", text)
    return text.split()


# ---------------------------------------------------------------------------
# NGramModel
# ---------------------------------------------------------------------------

class NGramModel:
    """
    نموذج N-gram لنصوص اللغة العربية.

    Parameters
    ----------
    n : int
        رتبة النموذج (1 = Unigram, 2 = Bigram, 3 = Trigram).
    smoothing : float
        قيمة Laplace smoothing (alpha). القيمة الافتراضية 1.0.

    Examples
    --------
    >>> model = NGramModel(n=2)
    >>> model.fit(["مرحبا كيف حالك", "مرحبا بك"])
    >>> model.predict_next(["مرحبا"], top_k=3)
    """

    # رمز بداية الجملة ونهايتها
    BOS = "<BOS>"
    EOS = "<EOS>"

    def __init__(self, n: int = 2, smoothing: float = 1.0) -> None:
        if n < 1:
            raise ValueError("يجب أن تكون رتبة N-gram أكبر من أو تساوي 1.")
        self.n = n
        self.smoothing = smoothing

        # _counts[(context_tuple)] -> Counter({next_word: count})
        self._counts: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        self._vocab: set = set()
        self._total_tokens: int = 0
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, sentences: Sequence[str]) -> "NGramModel":
        """
        تدريب النموذج على قائمة جمل.

        Parameters
        ----------
        sentences : list of str
            نصوص التدريب — كل عنصر جملة واحدة أو فقرة.

        Returns
        -------
        self
        """
        self._counts.clear()
        self._vocab.clear()
        self._total_tokens = 0

        for sentence in sentences:
            tokens = _tokenize(sentence)
            if not tokens:
                continue

            # إضافة رموز البداية والنهاية
            padded = [self.BOS] * (self.n - 1) + tokens + [self.EOS]
            self._vocab.update(tokens)
            self._total_tokens += len(tokens)

            for i in range(self.n - 1, len(padded)):
                context = tuple(padded[i - (self.n - 1): i])
                word = padded[i]
                self._counts[context][word] += 1

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Probability
    # ------------------------------------------------------------------

    def probability(self, word: str, context: Tuple[str, ...]) -> float:
        """
        احتمالية P(word | context) مع Laplace smoothing.

        Parameters
        ----------
        word : str
            الكلمة المراد حساب احتماليتها.
        context : tuple of str
            السياق السابق (بحجم n-1).
        """
        self._check_fitted()
        # اقتطاع السياق إلى الحجم الصحيح
        context = context[-(self.n - 1):] if self.n > 1 else ()
        counter = self._counts.get(context, Counter())
        count_w = counter.get(word, 0)
        total = sum(counter.values())
        vocab_size = len(self._vocab) + 2  # +2 لـ BOS, EOS

        # Laplace (Add-α) Smoothing
        return (count_w + self.smoothing) / (total + self.smoothing * vocab_size)

    def log_probability(self, word: str, context: Tuple[str, ...]) -> float:
        """Log-احتمالية (لتفادي underflow للجمل الطويلة)."""
        return math.log(self.probability(word, context))

    def sentence_log_probability(self, sentence: str) -> float:
        """إجمالي log-احتمالية جملة كاملة."""
        tokens = _tokenize(sentence)
        if not tokens:
            return float("-inf")
        padded = [self.BOS] * (self.n - 1) + tokens + [self.EOS]
        log_prob = 0.0
        for i in range(self.n - 1, len(padded)):
            context = tuple(padded[i - (self.n - 1): i])
            log_prob += self.log_probability(padded[i], context)
        return log_prob

    # ------------------------------------------------------------------
    # Prediction / Suggestion
    # ------------------------------------------------------------------

    def predict_next(
        self,
        context_words: List[str],
        top_k: int = 5,
        exclude: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        اقتراح أفضل ``top_k`` كلمات تالية بناءً على السياق.

        Parameters
        ----------
        context_words : list of str
            الكلمات السابقة (السياق).
        top_k : int
            عدد الاقتراحات المُرجَعة.
        exclude : list of str, optional
            كلمات يُستثنى اقتراحها.

        Returns
        -------
        list of (word, probability) sorted descending by probability.
        """
        self._check_fitted()
        exclude_set = set(exclude or []) | {self.BOS, self.EOS}
        context = tuple(context_words[-(self.n - 1):]) if self.n > 1 else ()

        candidates = self._vocab - exclude_set
        if not candidates:
            return []

        scored = [
            (word, self.probability(word, context))
            for word in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def select_best(
        self,
        candidates: List[str],
        context_words: List[str],
    ) -> Optional[str]:
        """
        اختيار الكلمة الأنسب سياقياً من قائمة مرشحين.

        Parameters
        ----------
        candidates : list of str
            قائمة الكلمات المرشحة (مثلاً من مصحح الإملاء).
        context_words : list of str
            الكلمات السابقة (السياق).

        Returns
        -------
        str or None — الكلمة ذات أعلى احتمالية في السياق.
        """
        self._check_fitted()
        if not candidates:
            return None
        context = tuple(context_words[-(self.n - 1):]) if self.n > 1 else ()
        return max(candidates, key=lambda w: self.probability(w, context))

    def complete_sentence(
        self,
        prefix_words: List[str],
        max_words: int = 10,
    ) -> List[str]:
        """
        إكمال جملة ابتداءً من كلمات أولية حتى ظهور EOS أو الحد الأقصى.

        Parameters
        ----------
        prefix_words : list of str
            الكلمات الأولى للجملة.
        max_words : int
            الحد الأقصى للكلمات المُضافة.

        Returns
        -------
        list of str — الجملة الكاملة.
        """
        self._check_fitted()
        words = list(prefix_words)
        for _ in range(max_words):
            suggestions = self.predict_next(words, top_k=1, exclude=[])
            if not suggestions:
                break
            next_word, _ = suggestions[0]
            if next_word == self.EOS:
                break
            words.append(next_word)
        return words

    # ------------------------------------------------------------------
    # Perplexity
    # ------------------------------------------------------------------

    def perplexity(self, sentences: Sequence[str]) -> float:
        """
        حساب Perplexity للنموذج على مجموعة جمل (للتقييم).

        قيمة أقل = نموذج أفضل.
        """
        self._check_fitted()
        log_prob_sum = 0.0
        token_count = 0
        for sentence in sentences:
            tokens = _tokenize(sentence)
            if not tokens:
                continue
            log_prob_sum += self.sentence_log_probability(sentence)
            token_count += len(tokens)
        if token_count == 0:
            return float("inf")
        return math.exp(-log_prob_sum / token_count)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """حفظ النموذج إلى ملف JSON."""
        data = {
            "n": self.n,
            "smoothing": self.smoothing,
            "vocab": list(self._vocab),
            "total_tokens": self._total_tokens,
            # تحويل المفاتيح (tuples) إلى strings مفصولة بفاصل خاص
            "counts": {
                "|||".join(ctx) if ctx else "__EMPTY__": dict(counter)
                for ctx, counter in self._counts.items()
            },
        }
        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str) -> "NGramModel":
        """تحميل النموذج من ملف JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(n=data["n"], smoothing=data["smoothing"])
        model._vocab = set(data["vocab"])
        model._total_tokens = data["total_tokens"]
        model._counts = defaultdict(Counter)
        for ctx_str, counter_dict in data["counts"].items():
            ctx = () if ctx_str == "__EMPTY__" else tuple(ctx_str.split("|||"))
            model._counts[ctx] = Counter(counter_dict)
        model._fitted = True
        return model

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "النموذج لم يُدرَّب بعد. استدعِ fit() أولاً."
            )

    @property
    def vocab_size(self) -> int:
        """حجم المفردات."""
        return len(self._vocab)

    def __repr__(self) -> str:
        status = "مُدرَّب" if self._fitted else "غير مُدرَّب"
        return (
            f"NGramModel(n={self.n}, smoothing={self.smoothing}, "
            f"vocab_size={self.vocab_size}, status={status})"
        )


# ---------------------------------------------------------------------------
# ContextSelector — واجهة عالية المستوى
# ---------------------------------------------------------------------------

class ContextSelector:
    """
    واجهة عالية المستوى لاختيار الكلمات الأنسب سياقياً.

    تجمع بين نماذج متعددة (Unigram + Bigram + Trigram) وتوحّد درجاتها
    عبر Linear Interpolation لتحسين الدقة على مجموعات بيانات صغيرة.

    Parameters
    ----------
    n : int
        الرتبة القصوى للنموذج (افتراضياً 3 = Trigram).
    smoothing : float
        قيمة Laplace smoothing.
    lambdas : tuple of float, optional
        أوزان الـ Interpolation لكل رتبة. يجب أن يكون مجموعها = 1.

    Examples
    --------
    >>> selector = ContextSelector(n=3)
    >>> selector.fit(["أنا أحب القراءة", "أنا أحب الكتب", "الكتب مفيدة"])
    >>> selector.predict_next(["أنا", "أحب"], top_k=3)
    >>> selector.select_best(["القراءة", "الأكل", "النوم"], ["أنا", "أحب"])
    """

    def __init__(
        self,
        n: int = 3,
        smoothing: float = 1.0,
        lambdas: Optional[Tuple[float, ...]] = None,
    ) -> None:
        self.n = n
        self.smoothing = smoothing
        self._models: List[NGramModel] = [
            NGramModel(k, smoothing) for k in range(1, n + 1)
        ]
        # أوزان افتراضية (تعطي وزناً أكبر للرتب الأعلى)
        if lambdas is not None:
            if len(lambdas) != n:
                raise ValueError(f"يجب أن يكون طول lambdas مساوياً لـ n={n}")
            if abs(sum(lambdas) - 1.0) > 1e-6:
                raise ValueError("يجب أن يكون مجموع lambdas = 1.0")
            self._lambdas: Tuple[float, ...] = lambdas
        else:
            # توزيع تلقائي: أوزان متصاعدة (الرتبة الأعلى تأخذ وزناً أكبر)
            raw = list(range(1, n + 1))
            total = sum(raw)
            self._lambdas = tuple(w / total for w in raw)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, sentences: Sequence[str]) -> "ContextSelector":
        """تدريب جميع النماذج الداخلية على نفس مجموعة الجمل."""
        for model in self._models:
            model.fit(sentences)
        return self

    # ------------------------------------------------------------------
    # Probability
    # ------------------------------------------------------------------

    def interpolated_probability(
        self, word: str, context_words: List[str]
    ) -> float:
        """
        احتمالية مُدمجة باستخدام Linear Interpolation عبر جميع الرتب.

        P_interp(w | ctx) = Σ λ_k · P_k(w | ctx_k)
        """
        prob = 0.0
        for lam, model in zip(self._lambdas, self._models):
            ctx = tuple(context_words[-(model.n - 1):]) if model.n > 1 else ()
            prob += lam * model.probability(word, ctx)
        return prob

    # ------------------------------------------------------------------
    # Prediction / Suggestion
    # ------------------------------------------------------------------

    def predict_next(
        self,
        context_words: List[str],
        top_k: int = 5,
        exclude: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        اقتراح أفضل ``top_k`` كلمات تالية باستخدام الاحتمالية المُدمجة.

        Parameters
        ----------
        context_words : list of str
            الكلمات السابقة (السياق).
        top_k : int
            عدد الاقتراحات المُرجَعة.
        exclude : list of str, optional
            كلمات يُستثنى اقتراحها.

        Returns
        -------
        list of (word, probability) sorted descending.
        """
        exclude_set = set(exclude or []) | {NGramModel.BOS, NGramModel.EOS}
        # جمع المفردات من جميع النماذج
        vocab: set = set()
        for model in self._models:
            vocab.update(model._vocab)
        candidates = vocab - exclude_set
        if not candidates:
            return []

        scored = [
            (word, self.interpolated_probability(word, context_words))
            for word in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def select_best(
        self,
        candidates: List[str],
        context_words: List[str],
    ) -> Optional[str]:
        """
        اختيار الكلمة الأنسب سياقياً من قائمة مرشحين.

        Parameters
        ----------
        candidates : list of str
            قائمة الكلمات المرشحة (مثلاً مخرجات مصحح الإملاء).
        context_words : list of str
            الكلمات السابقة (السياق).

        Returns
        -------
        str or None — الكلمة ذات أعلى احتمالية مُدمجة.
        """
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda w: self.interpolated_probability(w, context_words),
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, dir_path: str) -> None:
        """حفظ جميع النماذج الداخلية ومعلمات الـ Interpolation في مجلد."""
        p = Path(dir_path)
        p.mkdir(parents=True, exist_ok=True)
        for model in self._models:
            model.save(str(p / f"ngram_{model.n}.json"))
        config = {
            "n": self.n,
            "smoothing": self.smoothing,
            "lambdas": list(self._lambdas),
        }
        (p / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, dir_path: str) -> "ContextSelector":
        """تحميل جميع النماذج من مجلد محدد."""
        p = Path(dir_path)
        config = json.loads((p / "config.json").read_text(encoding="utf-8"))
        selector = cls(
            n=config["n"],
            smoothing=config["smoothing"],
            lambdas=tuple(config["lambdas"]),
        )
        selector._models = [
            NGramModel.load(str(p / f"ngram_{k}.json"))
            for k in range(1, config["n"] + 1)
        ]
        return selector

    def __repr__(self) -> str:
        return (
            f"ContextSelector(n={self.n}, smoothing={self.smoothing}, "
            f"lambdas={self._lambdas})"
        )
