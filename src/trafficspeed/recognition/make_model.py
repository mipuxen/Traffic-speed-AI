"""Make/model classifier interface with UNKNOWN rejection and track aggregation.

No trained model ships yet: a legally usable dataset with modern Korean
vehicles is required first. Until then every vehicle is UNKNOWN, which is the
honest answer. Detector class labels (car, bus, ...) never imply a make.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

UNKNOWN = "unknown"


@dataclass(frozen=True)
class Label:
    """Hierarchical label; finer levels may stay unknown when evidence is weak."""

    make: str = UNKNOWN
    model: str = UNKNOWN
    years: str = UNKNOWN  # supported range such as "2020-2023", never an exact trim

    def key(self) -> str:
        return f"{self.make}/{self.model}/{self.years}"


@dataclass(frozen=True)
class Prediction:
    top_k: tuple[tuple[Label, float], ...]  # calibrated probabilities, descending

    @property
    def best(self) -> tuple[Label, float]:
        return self.top_k[0] if self.top_k else (Label(), 0.0)


class MakeModelClassifier(Protocol):
    def predict(self, crop_bgr: np.ndarray, viewpoint: str | None = None) -> Prediction: ...


class UnknownClassifier:
    """Placeholder until a model trained on legal data exists."""

    def predict(self, crop_bgr: np.ndarray, viewpoint: str | None = None) -> Prediction:
        return Prediction(())


@dataclass
class TrackLabelAggregator:
    """Average class probabilities over a track's frames (temporary, in memory)."""

    min_probability: float = 0.6
    min_frames: int = 3
    _sums: dict[int, dict[str, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))
    _labels: dict[str, Label] = field(default_factory=dict)
    _frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, track_id: int, prediction: Prediction) -> None:
        self._frames[track_id] += 1
        for label, p in prediction.top_k:
            self._labels[label.key()] = label
            self._sums[track_id][label.key()] += p

    def result(self, track_id: int, k: int = 3) -> Prediction:
        n = self._frames.get(track_id, 0)
        if n < self.min_frames:
            return Prediction(())
        ranked = sorted(self._sums[track_id].items(), key=lambda kv: kv[1], reverse=True)[:k]
        top = tuple((self._labels[key], total / n) for key, total in ranked)
        if not top or top[0][1] < self.min_probability:
            return Prediction(((Label(), 1.0 - (top[0][1] if top else 0.0)),) + top)
        return Prediction(top)

    def forget(self, track_id: int) -> None:
        self._sums.pop(track_id, None)
        self._frames.pop(track_id, None)
