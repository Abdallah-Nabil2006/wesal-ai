class Deduplicator:
    def __init__(
        self,
        stability_threshold=15,
        release_threshold=5,
        confidence_threshold=0.65
    ):
        self.stability_threshold = stability_threshold
        self.release_threshold = release_threshold
        self.confidence_threshold = confidence_threshold

        self.text = ""

        self.candidate_char = None
        self.candidate_frames = 0

        self.last_added_char = None
        self.release_frames = 0

    def update(self, predicted_char, confidence=1.0):

        # Detect when the hand disappears
        if predicted_char is None:
            self.candidate_char = None
            self.candidate_frames = 0

            self.release_frames += 1

            if self.release_frames >= self.release_threshold:
                self.last_added_char = None

            return self.text

        self.release_frames = 0

        # Ignore uncertain predictions
        if confidence < self.confidence_threshold:
            self.candidate_char = None
            self.candidate_frames = 0
            return self.text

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

        return self.text

    def add_space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

        self.last_added_char = None
        self.candidate_char = None
        self.candidate_frames = 0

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

        return self.text

    def get_text(self):
        return self.text