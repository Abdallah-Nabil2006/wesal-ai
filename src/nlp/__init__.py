"""
src/nlp/__init__.py
===================
وحدة NLP الخاصة بمشروع Wesal AI.

تشمل:
- context_model  : نموذج N-gram لاختيار الكلمات الأنسب سياقياً.
- deduplicator   : إزالة الحروف المتكررة والكشف عن حدود الكلمات.
- spell_corrector : تصحيح الإملاء باستخدام القواميس ومسافة التحرير.
"""

from .context_model import NGramModel, ContextSelector

__all__ = ["NGramModel", "ContextSelector"]
