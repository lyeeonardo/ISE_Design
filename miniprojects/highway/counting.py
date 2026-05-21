from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CountEvent:
    timestamp_sec: float
    track_id: int
    label: int
    center_x: float
    center_y: float
    line_x: float
    direction: str
    score: float | None = None


class DirectionalLineCounter:
    def __init__(
        self,
        line_x: float,
        direction: str = "ltr",
        allowed_labels: Iterable[int] | None = None,
    ):
        if direction not in {"ltr", "rtl"}:
            raise ValueError("direction must be 'ltr' or 'rtl'")
        self.line_x = float(line_x)
        self.direction = direction
        self.allowed_labels = set(allowed_labels) if allowed_labels is not None else None
        self.last_centers: dict[int, tuple[float, float]] = {}
        self.counted_track_ids: set[int] = set()
        self.counts_by_label: dict[int, int] = {}

    @property
    def total_count(self) -> int:
        return len(self.counted_track_ids)

    def update(
        self,
        track_id: int,
        center: tuple[float, float],
        label: int,
        timestamp_sec: float,
        score: float | None = None,
    ) -> CountEvent | None:
        if track_id < 0:
            return None

        center_x, center_y = center
        previous = self.last_centers.get(track_id)
        self.last_centers[track_id] = (float(center_x), float(center_y))

        if previous is None or track_id in self.counted_track_ids:
            return None
        if self.allowed_labels is not None and label not in self.allowed_labels:
            return None

        prev_x, _prev_y = previous
        if self.direction == "ltr":
            crossed = prev_x < self.line_x <= center_x
        else:
            crossed = prev_x > self.line_x >= center_x

        if not crossed:
            return None

        self.counted_track_ids.add(track_id)
        self.counts_by_label[label] = self.counts_by_label.get(label, 0) + 1
        return CountEvent(
            timestamp_sec=float(timestamp_sec),
            track_id=track_id,
            label=label,
            center_x=float(center_x),
            center_y=float(center_y),
            line_x=self.line_x,
            direction=self.direction,
            score=score,
        )


class TrackClassVotes:
    def __init__(self):
        self.votes: dict[int, defaultdict[int, float]] = {}

    def update(self, track_id: int, label: int, score: float = 1.0):
        if track_id < 0:
            return
        if track_id not in self.votes:
            self.votes[track_id] = defaultdict(float)
        self.votes[track_id][label] += max(float(score), 0.0)

    def best_label(self, track_id: int, fallback_label: int) -> int:
        track_votes = self.votes.get(track_id)
        if not track_votes:
            return fallback_label
        return max(track_votes.items(), key=lambda item: (item[1], -item[0]))[0]
