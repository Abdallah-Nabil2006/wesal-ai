from stability import LetterStabilizer


def test_commits_after_configured_consecutive_frames():
    stabilizer = LetterStabilizer(stable_frames=3)

    assert stabilizer.update("ا", 0.9) is None
    assert stabilizer.update("ا", 0.9) is None
    assert stabilizer.update("ا", 0.9) == "ا"


def test_low_confidence_resets_stability_streak():
    stabilizer = LetterStabilizer(stable_frames=3)

    assert stabilizer.update("ا", 0.9) is None
    assert stabilizer.update("ا", 0.64) is None
    assert stabilizer.update("ا", 0.9) is None
    assert stabilizer.update("ا", 0.9) is None
    assert stabilizer.update("ا", 0.9) == "ا"


def test_repeat_is_blocked_until_delay_after_a_release():
    stabilizer = LetterStabilizer(stable_frames=1, repeat_delay=1.0)

    assert stabilizer.update("ا", 0.9, timestamp=0.0) == "ا"
    assert stabilizer.update("ا", 0.9, timestamp=0.1) is None
    stabilizer.reset()
    assert stabilizer.update("ا", 0.9, timestamp=0.5) is None
    stabilizer.reset()
    assert stabilizer.update("ا", 0.9, timestamp=1.0) == "ا"
