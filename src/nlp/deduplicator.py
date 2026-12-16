import time


class Deduplicator:
    def __init__(
        self,
        stability_threshold=15,
        release_threshold=5,
        confidence_threshold=0.65,
        repeat_delay: float = 0.0,
    ):
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if stability_threshold < 1:
            raise ValueError("stability_threshold must be at least 1")
        if release_threshold < 1:
            raise ValueError("release_threshold must be at least 1")
        if repeat_delay < 0:
            raise ValueError("repeat_delay must not be negative")

        self.stability_threshold = stability_threshold
        self.release_threshold = release_threshold
        self.confidence_threshold = confidence_threshold
        self.repeat_delay = repeat_delay

        self.text = ""

        self.candidate_char = None
        self.candidate_frames = 0

        self.last_added_char = None
        self.release_frames = 0
        self._released = False
        self._release_timestamp = None

    def update(
        self,
        predicted_char,
        confidence=1.0,
        timestamp: float | None = None,
    ):
        now = time.monotonic() if timestamp is None else timestamp

        # A low-confidence or missing frame contributes to the release streak.
        if predicted_char is None or confidence < self.confidence_threshold:
            self.candidate_char = None
            self.candidate_frames = 0
            self.release_frames += 1
            if self.release_frames >= self.release_threshold and not self._released:
                self._released = True
                self._release_timestamp = now
            return self.text

        self.release_frames = 0

        # Count stable consecutive predictions
        if predicted_char == self.candidate_char:
            self.candidate_frames += 1
        else:
            self.candidate_char = predicted_char
            self.candidate_frames = 1

        # Add the character after confirmation
        if self.candidate_frames >= self.stability_threshold:
            if predicted_char != self.last_added_char:
                self.text += predicted_char
                self.last_added_char = predicted_char
                self._released = False
                self._release_timestamp = None
            elif (
                self._released
                and now - self._release_timestamp >= self.repeat_delay
            ):
                self.text += predicted_char
                self._released = False
                self._release_timestamp = None

        return self.text

    def add_word(self, word: str):
        """يضيف كلمة كاملة للجملة كوحدة واحدة (مسار الكلمات أو التتابع)."""
        word = (word or "").strip()
        if not word:
            return self.text

        if self.text and not self.text.endswith(" "):
            self.text += " "
        self.text += word + " "

        self.last_added_char = None
        self.candidate_char = None
        self.candidate_frames = 0
        self.release_frames = 0
        self._released = False
        self._release_timestamp = None

        return self.text

    def add_space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

        self.last_added_char = None
        self.candidate_char = None
        self.candidate_frames = 0
        self.release_frames = 0
        self._released = False
        self._release_timestamp = None

        return self.text

    def backspace(self):
        self.text = self.text[:-1]
        return self.text

    def clear(self):
        self.text = ""

        self.candidate_char = None
        self.candidate_frames = 0

        self.last_added_char = None
        self.release_frames = 0
        self._released = False
        self._release_timestamp = None

        return self.text

    def get_text(self):
        return self.text