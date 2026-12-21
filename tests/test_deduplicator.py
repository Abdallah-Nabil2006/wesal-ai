"""اختبارات وحدة (Unit Tests) لسلوك Deduplicator الأساسي."""

from src.nlp.deduplicator import Deduplicator


def test_repeated_frames_confirm_letter_once():
    dedup = Deduplicator(stability_threshold=3, release_threshold=2)

    for _ in range(10):
        dedup.update("ب")

    assert dedup.get_text() == "ب"


def test_release_hand_allows_repeating_the_same_letter():
    dedup = Deduplicator(stability_threshold=3, release_threshold=2)

    for _ in range(5):
        dedup.update("ب")
    assert dedup.get_text() == "ب"

    dedup.update(None)
    dedup.update(None)

    for _ in range(3):
        dedup.update("ب")

    assert dedup.get_text() == "بب"


def test_add_space_separates_words_and_ignores_leading_or_duplicate_spaces():
    dedup = Deduplicator(stability_threshold=3, release_threshold=2)

    # لا تُضاف مسافة في بداية النص الفارغ
    assert dedup.add_space() == ""

    for _ in range(3):
        dedup.update("ب")
    assert dedup.add_space() == "ب "
    # لا تُضاف مسافة مزدوجة متتالية
    assert dedup.add_space() == "ب "

    # بعد المسافة يمكن البدء بنفس الحرف أو بحرف جديد مباشرة دون انتظار تحرير إضافي
    for _ in range(3):
        dedup.update("ا")

    assert dedup.get_text() == "ب ا"


def test_backspace_and_clear_reset_text_and_internal_state():
    dedup = Deduplicator(stability_threshold=2, release_threshold=2)

    assert dedup.backspace() == ""

    dedup.update("س")
    dedup.update("س")
    dedup.update("ل")
    dedup.update("ل")
    assert dedup.get_text() == "سل"

    assert dedup.backspace() == "س"
    assert dedup.clear() == ""
    assert dedup.get_text() == ""

    # بعد المسح يمكن إضافة نفس الحرف الأخير مباشرة
    dedup.update("ل")
    dedup.update("ل")
    assert dedup.get_text() == "ل"


def test_switching_candidate_before_threshold_resets_streak():
    dedup = Deduplicator(stability_threshold=3, release_threshold=2)

    dedup.update("ب")
    dedup.update("ب")
    dedup.update("ت")
    dedup.update("ب")
    dedup.update("ب")
    assert dedup.get_text() == ""

    dedup.update("ب")
    assert dedup.get_text() == "ب"
