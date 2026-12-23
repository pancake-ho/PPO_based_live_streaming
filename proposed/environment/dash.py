"""Fixed-rate DASH ladders, with representation IDs preserved from the CSV."""

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from proposed.config.scenario import CHUNKS, DATA, DATASETS, RATES


@dataclass(frozen=True)
class Video:
    name: str
    chunks: int
    duration: float
    rates: dict[int, float]


def load_video(name: str) -> Video:
    if name == "synthetic":
        return Video(name, CHUNKS, 2.0, dict(RATES))
    path = DATA / DATASETS[name] if name in DATASETS else Path(name)
    chunks = {}
    duration = None
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            chunk, rep = int(row["chunk_idx"]), int(row["rep_idx"])
            rate = int(row["bitrate_kbps"]) / 1000
            seconds = float(row["duration_sec"])
            if duration is None:
                duration = seconds
            ladder = chunks.setdefault(chunk, {})
            if (
                chunk < 1
                or rep < 0
                or rep in ladder
                or rate <= 0
                or not isfinite(rate)
                or seconds != duration
                or not isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError(f"Invalid or variable-duration DASH row in {path}")
            ladder[rep] = rate
    if (
        not chunks
        or set(chunks) != set(range(1, len(chunks) + 1))
        or any(ladder != chunks[1] for ladder in chunks.values())
    ):
        raise ValueError(
            f"Expected contiguous chunks with a fixed bitrate ladder in {path}"
        )
    return Video(name, len(chunks), duration, chunks[1])


def nearest_rep(level: int, rates: dict[int, float]) -> int:
    """Choose the closest rate in kbps. Break ties by lower rate and then ID."""
    target = round(RATES[level] * 1000)
    return min(rates, key=lambda k: (abs(round(rates[k] * 1000) - target), rates[k], k))
