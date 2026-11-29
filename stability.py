import time


class LetterStabilizer:
    def __init__(
        self,
        confidence_threshold=0.65,
        stable_frames=5,
        repeat_delay=0.5,
    ):
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if stable_frames < 1:
            raise ValueError("stable_frames must be at least 1")
        if repeat_delay < 0:
            raise ValueError("repeat_delay must not be negative")

        self.confidence_threshold = confidence_threshold
        self.stable_frames = stable_frames
        self.repeat_delay = repeat_delay
        self._candidate = None
        self._candidate_frames = 0
        self._last_committed = None
        self._last_commit_time = None
        self._repeat_armed = True

    def update(self, letter, confidence, timestamp=None):
        """Return a committed letter, or None when the prediction is not ready."""
        now = time.monotonic() if timestamp is None else timestamp
        if letter is None or confidence < self.confidence_threshold:
            self.reset()
            return None

        if letter == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate = letter
            self._candidate_frames = 1

        if self._candidate_frames < self.stable_frames:
            return None

        if letter == self._last_committed:
            if not self._repeat_armed:
                return None
            if now - self._last_commit_time < self.repeat_delay:
                return None

        self._last_committed = letter
        self._last_commit_time = now
        self._repeat_armed = False
        return letter

    def reset(self):
        """Clear the current streak and allow a deliberate repeated letter."""
        self._candidate = None
        self._candidate_frames = 0
        self._repeat_armed = True
