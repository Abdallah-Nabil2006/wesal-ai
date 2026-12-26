"""
src/data/quality_gate.py
========================
بوابة جودة بيانات الكلمات (Data Quality Gate) — المرحلة الخامسة.

Fast sanity checks plus a pure-NumPy multivariate DTW comparison against the
golden references of each word, so a bad recording is caught while collecting
instead of after training.

Public API: ``QualityGate.evaluate`` returns a ``QualityVerdict`` with status
``ACCEPT`` / ``REVIEW`` / ``REJECT``, a 0-100 similarity score, the DTW
distance and the reasons behind the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.config import WORD_FEATURE_DIM, WORDS_REFERENCES_DIR
from src.vision.sequence_preprocessor import (
    MIN_SEQUENCE_LENGTH,
    MOTION_THRESHOLD,
    calculate_frame_motion,
    process_sequence,
)

# =====================================
# Statuses and tunables
# =====================================

ACCEPT = "ACCEPT"
REVIEW = "REVIEW"
REJECT = "REJECT"
STATUSES = (ACCEPT, REVIEW, REJECT)

#: Share of recorded frames that must contain a hand.
MIN_HAND_PRESENCE_RATIO = 0.85

#: Last two features are absolute wrist coordinates, the first 63 are hand shape.
WRIST_FEATURES = 2
SHAPE_FEATURES = WORD_FEATURE_DIM - WRIST_FEATURES

#: Sakoe-Chiba band width as a share of the longer sequence (30 frames -> 6).
DEFAULT_BAND_RATIO = 0.2

#: How many of the closest references are averaged into one distance.
NEAREST_REFERENCES = 2

#: Cap on between-word pairs used for calibration (keeps it fast).
MAX_IMPOSTOR_PAIRS = 60

#: Safe thresholds for a word that has only one reference (measured on data/words).
DEFAULT_ACCEPT_DISTANCE = 0.55
DEFAULT_REJECT_DISTANCE = 0.95

#: A calibrated accept line never goes to zero, even for identical references.
MIN_ACCEPT_DISTANCE = 0.05
ACCEPT_PERCENTILE = 75
IMPOSTOR_PERCENTILE = 10
ACCEPT_MARGIN = 1.1
IMPOSTOR_MARGIN = 0.95
REVIEW_RATIO = 1.35

#: References that disagree more than this are too noisy to widen the gate.
MAX_CALIBRATED_ACCEPT = 1.0
MAX_CALIBRATED_REJECT = 1.6

#: An ACCEPT must also stay clearly below the reject line, whatever the references say.
MAX_ACCEPT_TO_REJECT_RATIO = 0.6


# =====================================
# 1. Verdict and thresholds
# =====================================


@dataclass(frozen=True)
class QualityVerdict:
    """Outcome of one quality-gate pass over a single recorded repetition."""

    status: str
    score: float
    dtw_distance: float | None
    hand_presence_ratio: float
    reasons: list[str] = field(default_factory=list)
    reference_count: int = 0

    @property
    def accepted(self) -> bool:
        return self.status == ACCEPT

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "score": round(float(self.score), 2),
            "dtw_distance": None
            if self.dtw_distance is None
            else round(float(self.dtw_distance), 4),
            "hand_presence_ratio": round(float(self.hand_presence_ratio), 3),
            "reference_count": int(self.reference_count),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class DistanceThresholds:
    """Accept / reject lines on the DTW distance axis."""

    accept: float
    reject: float
    genuine_samples: int = 0
    impostor_samples: int = 0

    @property
    def calibrated(self) -> bool:
        return self.genuine_samples > 0

    def status_for(self, distance: float) -> str:
        if not np.isfinite(distance) or distance >= self.reject:
            return REJECT
        if distance <= self.accept:
            return ACCEPT
        return REVIEW


DEFAULT_THRESHOLDS = DistanceThresholds(
    accept=DEFAULT_ACCEPT_DISTANCE,
    reject=DEFAULT_REJECT_DISTANCE,
)


# =====================================
# 2. Feature split for DTW
# =====================================


def prepare_dtw_features(sequence: np.ndarray) -> np.ndarray:
    """Hand shape stays absolute; the wrist pair becomes frame-to-frame motion.

    The first 63 values are already centred on the wrist, so they describe the
    hand shape only. The last two are absolute screen coordinates, so the same
    sign given a little further left would look like a different word. Replacing
    them with deltas keeps the gate blind to where the hand sits on screen.
    """
    arr = np.asarray(sequence, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != WORD_FEATURE_DIM:
        raise ValueError(
            f"Expected a (T, {WORD_FEATURE_DIM}) sequence, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sequence contains NaN or Inf.")

    shape = arr[:, :SHAPE_FEATURES]
    wrist = arr[:, SHAPE_FEATURES:]
    deltas = np.diff(wrist, axis=0, prepend=wrist[:1])
    return np.concatenate([shape, deltas], axis=1)


# =====================================
# 3. Pure-NumPy DTW with a Sakoe-Chiba band
# =====================================


def sakoe_chiba_band(
    length_a: int, length_b: int, ratio: float = DEFAULT_BAND_RATIO
) -> int:
    """Half-width of the band for two sequences of length ``length_a``/``length_b``."""
    if length_a <= 0 or length_b <= 0:
        raise ValueError("Sequence lengths must be positive.")
    return max(abs(length_a - length_b), int(round(ratio * max(length_a, length_b))))


def dtw_distance(
    features_a: np.ndarray,
    features_b: np.ndarray,
    band: int | None = None,
) -> float:
    """Normalized multivariate DTW over already-prepared feature matrices.

    The local cost matrix is built with broadcasting (NumPy); only the dynamic
    programming sweep is a Python loop, and it stays inside the band, so a pair
    of 30-frame words costs a few hundred cells.
    """
    a = np.asarray(features_a, dtype=np.float64)
    b = np.asarray(features_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("DTW expects two 2-D arrays with the same feature width.")
    if a.shape[0] == 0 or b.shape[0] == 0:
        raise ValueError("DTW expects non-empty sequences.")

    n, m = a.shape[0], b.shape[0]
    width = sakoe_chiba_band(n, m) if band is None else max(int(band), abs(n - m))

    diff = a[:, None, :] - b[None, :, :]
    local = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))

    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        low = max(1, i - width)
        high = min(m, i + width)
        for j in range(low, high + 1):
            cost[i, j] = local[i - 1, j - 1] + min(
                cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
            )

    total = float(cost[n, m])
    if not np.isfinite(total):
        return float("inf")
    return total / (n + m)


def sequence_dtw_distance(
    sequence_a: np.ndarray,
    sequence_b: np.ndarray,
    band: int | None = None,
) -> float:
    """DTW between two raw (T, 65) sequences, using the split features above."""
    return dtw_distance(
        prepare_dtw_features(sequence_a),
        prepare_dtw_features(sequence_b),
        band=band,
    )


def distance_to_score(distance: float, reject_threshold: float) -> float:
    """Map a DTW distance to 0-100 (100 = identical, 0 = at/over the reject line)."""
    if not np.isfinite(distance) or reject_threshold <= 0:
        return 0.0
    return float(np.clip(100.0 * (1.0 - distance / reject_threshold), 0.0, 100.0))


# =====================================
# 4. Automatic threshold calibration
# =====================================


def calibrate_thresholds(
    genuine,
    impostor=(),
    review_ratio: float = REVIEW_RATIO,
) -> DistanceThresholds:
    """Split the accept/review/reject lines from genuine and impostor distances.

    ``genuine`` holds distances between repetitions of the same word, ``impostor``
    the distances to other words. A single reference yields no genuine pair, so
    the safe defaults are returned untouched.
    """
    genuine_arr = np.asarray(list(genuine), dtype=float)
    genuine_arr = genuine_arr[np.isfinite(genuine_arr)]
    if genuine_arr.size == 0:
        return DEFAULT_THRESHOLDS

    accept_raw = min(
        max(
            float(np.percentile(genuine_arr, ACCEPT_PERCENTILE)) * ACCEPT_MARGIN,
            MIN_ACCEPT_DISTANCE,
        ),
        MAX_CALIBRATED_ACCEPT,
    )

    impostor_arr = np.asarray(list(impostor), dtype=float)
    impostor_arr = impostor_arr[np.isfinite(impostor_arr)]
    if impostor_arr.size:
        reject = max(
            float(np.percentile(impostor_arr, IMPOSTOR_PERCENTILE)) * IMPOSTOR_MARGIN,
            accept_raw * review_ratio,
        )
    else:
        reject = accept_raw * review_ratio
    reject = min(reject, MAX_CALIBRATED_REJECT)
    reject = max(reject, accept_raw * review_ratio)

    accept = min(accept_raw, reject * MAX_ACCEPT_TO_REJECT_RATIO)
    accept = max(accept, MIN_ACCEPT_DISTANCE)

    return DistanceThresholds(
        accept=float(accept),
        reject=float(reject),
        genuine_samples=int(genuine_arr.size),
        impostor_samples=int(impostor_arr.size),
    )


# =====================================
# 5. Golden reference bank
# =====================================


def references_root(references_dir: str | Path | None = None) -> Path:
    return Path(references_dir) if references_dir is not None else WORDS_REFERENCES_DIR


def _next_reference_index(word_dir: Path, subject_id: str) -> int:
    index = 1
    while (word_dir / f"{subject_id}_{index:02d}.npy").exists():
        index += 1
    return index


def save_reference(
    sequence: np.ndarray,
    word: str,
    subject_id: str,
    references_dir: str | Path | None = None,
    motion_threshold: float = MOTION_THRESHOLD,
) -> Path:
    """Process a raw repetition and store it as a golden reference for ``word``."""
    word = str(word).strip()
    subject_id = str(subject_id).strip()
    if not word or not subject_id:
        raise ValueError("Both word and subject_id are required.")

    processed = process_sequence(sequence, motion_threshold=motion_threshold)
    word_dir = references_root(references_dir) / word
    word_dir.mkdir(parents=True, exist_ok=True)
    path = word_dir / f"{subject_id}_{_next_reference_index(word_dir, subject_id):02d}.npy"
    np.save(path, processed.astype(np.float32, copy=False))
    return path


def load_word_references(
    word: str, references_dir: str | Path | None = None
) -> list[np.ndarray]:
    word_dir = references_root(references_dir) / str(word)
    if not word_dir.is_dir():
        return []

    references: list[np.ndarray] = []
    for path in sorted(word_dir.glob("*.npy")):
        try:
            arr = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            continue
        if (
            arr.ndim == 2
            and arr.shape[1] == WORD_FEATURE_DIM
            and np.all(np.isfinite(arr))
        ):
            references.append(arr.astype(np.float32, copy=False))
    return references


def load_reference_bank(
    references_dir: str | Path | None = None,
) -> dict[str, list[np.ndarray]]:
    root = references_root(references_dir)
    if not root.is_dir():
        return {}

    bank: dict[str, list[np.ndarray]] = {}
    for word_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        references = load_word_references(word_dir.name, references_dir=root)
        if references:
            bank[word_dir.name] = references
    return bank


def reference_pairs(
    bank: dict[str, list[np.ndarray]],
    word: str,
    max_impostor_pairs: int = MAX_IMPOSTOR_PAIRS,
) -> tuple[list[float], list[float]]:
    """Genuine (same word) and impostor (other words) DTW distances for ``word``."""
    references = bank.get(word, [])
    genuine: list[float] = []
    for i in range(len(references)):
        for j in range(i + 1, len(references)):
            genuine.append(sequence_dtw_distance(references[i], references[j]))

    impostor: list[float] = []
    for other_word in sorted(bank):
        if other_word == word:
            continue
        for reference in references:
            for other_reference in bank[other_word]:
                if len(impostor) >= max_impostor_pairs:
                    return genuine, impostor
                impostor.append(sequence_dtw_distance(reference, other_reference))
    return genuine, impostor


def calibrate_word_thresholds(
    bank: dict[str, list[np.ndarray]],
    word: str,
    max_impostor_pairs: int = MAX_IMPOSTOR_PAIRS,
) -> DistanceThresholds:
    if not bank.get(word):
        return DEFAULT_THRESHOLDS
    genuine, impostor = reference_pairs(bank, word, max_impostor_pairs)
    return calibrate_thresholds(genuine, impostor)


# =====================================
# 6. The gate itself
# =====================================


class QualityGate:
    """Fast checks plus DTW against the golden references of one word."""

    def __init__(
        self,
        references_dir: str | Path | None = None,
        *,
        min_hand_presence: float = MIN_HAND_PRESENCE_RATIO,
        min_frames: int = MIN_SEQUENCE_LENGTH,
        motion_threshold: float = MOTION_THRESHOLD,
        band: int | None = None,
        nearest_references: int = NEAREST_REFERENCES,
        bank: dict[str, list[np.ndarray]] | None = None,
    ):
        self.references_dir = references_root(references_dir)
        self.min_hand_presence = float(min_hand_presence)
        self.min_frames = int(min_frames)
        self.motion_threshold = float(motion_threshold)
        self.band = band
        self.nearest_references = max(1, int(nearest_references))
        self._bank = bank
        self._thresholds: dict[str, DistanceThresholds] = {}

    @property
    def bank(self) -> dict[str, list[np.ndarray]]:
        if self._bank is None:
            self._bank = load_reference_bank(self.references_dir)
        return self._bank

    def reload(self) -> None:
        """Forget the cached bank and thresholds (after adding a reference)."""
        self._bank = None
        self._thresholds.clear()

    def reference_count(self, word: str) -> int:
        return len(self.bank.get(word, ()))

    def thresholds_for(self, word: str) -> DistanceThresholds:
        if word not in self._thresholds:
            self._thresholds[word] = calibrate_word_thresholds(self.bank, word)
        return self._thresholds[word]

    def evaluate(
        self,
        word: str,
        sequence: np.ndarray | None,
        total_frames: int | None = None,
    ) -> QualityVerdict:
        """Judge one recorded repetition of ``word``.

        ``total_frames`` is how many frames the recording lasted, including the
        ones with no hand, so the hand-presence ratio can be measured.
        """
        passed, ratio, reasons = self._fast_checks(sequence, total_frames)
        reference_count = self.reference_count(word)
        if not passed:
            return QualityVerdict(
                status=REJECT,
                score=0.0,
                dtw_distance=None,
                hand_presence_ratio=ratio,
                reasons=reasons,
                reference_count=reference_count,
            )

        references = self.bank.get(word, [])
        if not references:
            return QualityVerdict(
                status=ACCEPT,
                score=100.0,
                dtw_distance=None,
                hand_presence_ratio=ratio,
                reasons=["no golden references for this word yet: fast checks only"],
                reference_count=0,
            )

        try:
            processed = process_sequence(sequence, motion_threshold=self.motion_threshold)
        except ValueError as err:
            return QualityVerdict(
                status=REJECT,
                score=0.0,
                dtw_distance=None,
                hand_presence_ratio=ratio,
                reasons=[f"could not preprocess the sequence: {err}"],
                reference_count=reference_count,
            )

        distances = sorted(
            sequence_dtw_distance(processed, reference, band=self.band)
            for reference in references
        )
        nearest = distances[: self.nearest_references]
        distance = float(np.mean(nearest))

        thresholds = self.thresholds_for(word)
        return QualityVerdict(
            status=thresholds.status_for(distance),
            score=distance_to_score(distance, thresholds.reject),
            dtw_distance=distance,
            hand_presence_ratio=ratio,
            reasons=[
                f"dtw {distance:.3f} against accept {thresholds.accept:.3f} "
                f"and reject {thresholds.reject:.3f}",
                f"{reference_count} golden reference(s), nearest {len(nearest)} averaged",
            ],
            reference_count=reference_count,
        )

    # ------------------------------------------------------------------
    # Fast sanity checks
    # ------------------------------------------------------------------

    def _fast_checks(
        self, sequence: np.ndarray | None, total_frames: int | None
    ) -> tuple[bool, float, list[str]]:
        if sequence is None:
            return False, 0.0, ["no frames were captured"]

        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != WORD_FEATURE_DIM:
            return False, 0.0, [
                f"expected a (T, {WORD_FEATURE_DIM}) sequence, got {np.shape(sequence)}"
            ]

        frames = int(arr.shape[0])
        ratio = 1.0
        if total_frames is not None:
            total = max(int(total_frames), frames)
            ratio = frames / total if total > 0 else 0.0

        reasons: list[str] = []
        if frames < self.min_frames:
            reasons.append(f"too short: {frames} frames < {self.min_frames}")
        if ratio < self.min_hand_presence:
            reasons.append(
                f"hand visible in {ratio:.0%} of frames, needs {self.min_hand_presence:.0%}"
            )
        if not np.all(np.isfinite(arr)):
            reasons.append("sequence contains NaN or Inf")
        elif frames >= 2:
            motion = float(np.mean(calculate_frame_motion(arr)))
            if motion <= self.motion_threshold:
                reasons.append(f"almost no motion: {motion:.4f} <= {self.motion_threshold}")

        return (not reasons), ratio, reasons


__all__ = [
    "ACCEPT",
    "REJECT",
    "REVIEW",
    "STATUSES",
    "DEFAULT_THRESHOLDS",
    "DistanceThresholds",
    "QualityGate",
    "QualityVerdict",
    "calibrate_thresholds",
    "calibrate_word_thresholds",
    "distance_to_score",
    "dtw_distance",
    "load_reference_bank",
    "load_word_references",
    "prepare_dtw_features",
    "reference_pairs",
    "references_root",
    "save_reference",
    "sakoe_chiba_band",
    "sequence_dtw_distance",
]
