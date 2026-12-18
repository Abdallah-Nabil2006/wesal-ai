import pytest

from src.nlp.deduplicator import Deduplicator


def test_letter_is_added_after_configured_consecutive_frames():
    dedup = Deduplicator(stability_threshold=3)

    assert dedup.update("ا", 0.9) == ""
    assert dedup.update("ا", 0.9) == ""
    assert dedup.update("ا", 0.9) == "ا"


def test_same_letter_waits_for_repeat_delay_after_release():
    dedup = Deduplicator(
        stability_threshold=1, release_threshold=1, repeat_delay=1.0
    )

    assert dedup.update("ا", 0.9, timestamp=0.0) == "ا"
    assert dedup.update(None, timestamp=0.25) == "ا"
    assert dedup.update("ا", 0.9, timestamp=1.0) == "ا"
    assert dedup.update("ا", 0.9, timestamp=1.25) == "اا"


def test_different_adjacent_letters_are_not_dropped():
    dedup = Deduplicator(stability_threshold=1)

    assert dedup.update("ب") == "ب"
    assert dedup.update("ا") == "با"
    assert dedup.update("ب") == "باب"


def test_single_low_confidence_frame_does_not_release_letter():
    dedup = Deduplicator(
        stability_threshold=1, release_threshold=2, repeat_delay=0.0
    )

    assert dedup.update("ا") == "ا"
    assert dedup.update("ا", confidence=0.5) == "ا"
    assert dedup.update("ا") == "ا"
    assert dedup.update(None) == "ا"
    assert dedup.update(None) == "ا"
    assert dedup.update("ا") == "اا"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence_threshold": -0.01},
        {"confidence_threshold": 1.01},
        {"stability_threshold": 0},
        {"release_threshold": 0},
        {"repeat_delay": -0.01},
    ],
)
def test_invalid_configuration_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        Deduplicator(**kwargs)


def test_default_repeat_delay_preserves_immediate_repeat_after_release():
    dedup = Deduplicator(stability_threshold=1, release_threshold=1)

    assert dedup.repeat_delay == 0.0
    assert dedup.update("ا") == "ا"
    assert dedup.update("ا") == "ا"
    assert dedup.update(None) == "ا"
    assert dedup.update("ا") == "اا"


def test_set_text_resets_tracking_and_preserves_sentence():
    dedup = Deduplicator(stability_threshold=1, release_threshold=1)

    assert dedup.update("ا") == "ا"
    assert dedup.set_text("اسمي") == "اسمي"
    assert dedup.get_text() == "اسمي"
    assert dedup.add_space() == "اسمي "
    assert dedup.update("ا") == "اسمي ا"
