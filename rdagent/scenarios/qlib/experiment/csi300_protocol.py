"""Shared dates and resource settings for the CSI300 course experiment."""

from bisect import bisect_left, bisect_right
from pathlib import Path

SEED = 42
THREADS = 20
GROUPS = ("baseline", "factor", "model", "joint")


def segment_dates(provider_uri: Path, *, final: bool = False) -> dict[str, str]:
    """Use only signal dates whose t+2 close is still within the same segment."""
    calendar = (provider_uri / "calendars/day.txt").read_text(encoding="utf-8-sig").splitlines()
    intervals = {
        "train": ("2008-01-01", "2014-12-31"),
        "valid": ("2015-01-01", "2015-12-31"),
        "test": ("2017-01-01", "2020-08-01") if final else ("2016-01-01", "2016-12-31"),
    }
    dates = {}
    for name, (start, end) in intervals.items():
        first = bisect_left(calendar, start)
        last = bisect_right(calendar, end) - 3
        if last < first:
            raise ValueError(f"Insufficient trading days for {name} ({start} to {end})")
        dates[f"{name}_start"] = calendar[first]
        dates[f"{name}_end"] = calendar[last]
    return dates
