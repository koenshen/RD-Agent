"""Export point-in-time CSI300 prices from a local Qlib daily binary provider."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from rdagent.scenarios.qlib.experiment.csi300_locks import data_write_lock

FIELDS = ("$open", "$close", "$high", "$low", "$volume", "$factor")
RESEARCH_END = pd.Timestamp("2016-12-31")
FINAL_END = pd.Timestamp("2020-08-01")
FULL_DIR = "factor_implementation_source_data"
DEBUG_DIR = "factor_implementation_source_data_debug"
FINAL_DIR = "factor_implementation_source_data_final"


def _read_field(path: Path, positions: np.ndarray) -> np.ndarray:
    """Qlib day.bin starts with a float32 calendar offset, then one float32 per trading day."""
    result = np.full(len(positions), np.nan, dtype=np.float32)
    if not path.exists():
        return result
    size = path.stat().st_size
    if size < 4 or size % 4:
        raise ValueError(f"Invalid Qlib binary size in {path}")
    with path.open("rb") as stream:
        offset = np.fromfile(stream, dtype="<f4", count=1)[0]
        if not np.isfinite(offset) or offset < 0 or offset != int(offset):
            raise ValueError(f"Invalid Qlib calendar offset in {path}")
        start = int(offset)
        available = (positions >= start) & (positions < start + size // 4 - 1)
        selected = positions[available]
        if selected.size:
            first, last = int(selected[0]), int(selected[-1])
            stream.seek(4 * (1 + first - start))
            block = np.fromfile(stream, dtype="<f4", count=last - first + 1)
            if len(block) != last - first + 1:
                raise ValueError(f"Truncated Qlib binary in {path}")
            result[available] = block[selected - first]
    return result


def _load_panel(provider: Path, cutoff: pd.Timestamp) -> pd.DataFrame:
    calendar = pd.DatetimeIndex(
        pd.to_datetime((provider / "calendars" / "day.txt").read_text().splitlines(), errors="raise")
    )
    if calendar.empty or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("The Qlib trading calendar must contain unique dates in increasing order")
    # Both cutoffs follow a known Shanghai trading Friday.
    last_trading_day = pd.offsets.BDay().rollback(cutoff)
    if last_trading_day not in calendar:
        raise ValueError(f"The Qlib calendar must include {last_trading_day.date()} for this export")
    spans = pd.read_csv(
        provider / "instruments" / "csi300.txt",
        sep=r"\s+",
        header=None,
        names=["instrument", "start", "end"],
        dtype=str,
        keep_default_na=False,
    )
    for col in ("start", "end"):
        spans[col] = pd.to_datetime(spans[col], errors="raise")
    if (spans["start"] > spans["end"]).any():
        raise ValueError("CSI300 membership has a reversed date interval")

    frames = []
    for symbol, intervals in spans.groupby("instrument", sort=True):
        member = np.zeros(len(calendar), dtype=bool)
        for row in intervals.itertuples():
            lo = calendar.searchsorted(max(row.start, pd.Timestamp("2007-01-01")))
            hi = calendar.searchsorted(min(row.end, cutoff), side="right")
            member[lo:hi] = True
        positions = np.flatnonzero(member)
        if not len(positions):
            continue
        directory = provider / "features" / symbol.lower()
        frame = pd.DataFrame(
            {field: _read_field(directory / f"{field[1:]}.day.bin", positions) for field in FIELDS},
            index=pd.MultiIndex.from_product([calendar[positions], [symbol]], names=["datetime", "instrument"]),
        )
        frames.append(frame)
    if not frames:
        raise ValueError(f"No CSI300 constituents found through {cutoff.date()}")
    panel = pd.concat(frames).sort_index()
    if panel.isin([np.inf, -np.inf]).any().any():
        raise ValueError("Infinite values found in CSI300 price/volume inputs")
    if last_trading_day not in panel.index.get_level_values("datetime"):
        raise ValueError(f"No CSI300 members on {last_trading_day.date()}")
    if not panel.loc[last_trading_day].notna().all(axis=1).any():
        raise ValueError(f"No complete price/volume observation on {last_trading_day.date()}")
    return panel


def _describe(panel: pd.DataFrame) -> dict:
    dates = panel.index.get_level_values("datetime")
    observed = panel.notna()
    valid = observed.all(axis=1)
    empty = ~observed.any(axis=1)
    no_quotes = empty.groupby(level="instrument").all()
    years = range(dates.min().year, dates.max().year + 1)
    yearly = valid.groupby(dates.year).sum().reindex(years, fill_value=0)
    return {
        "first_date": dates.min().date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "rows": len(panel),
        "instruments": panel.index.get_level_values("instrument").nunique(),
        "trading_days": dates.nunique(),
        "warmup_trading_days_before_2008": dates[valid & (dates < "2008-01-01")].nunique(),
        "fields": list(FIELDS),
        "missing_by_field": {k: int(v) for k, v in panel.isna().sum().items()},
        "all_fields_missing_rows": int(empty.sum()),
        "partially_missing_rows": int((~empty & ~valid).sum()),
        "instruments_without_observations": no_quotes[no_quotes].index.tolist(),
        "valid_sample_definition": "One historical constituent-day with all six price/volume fields finite.",
        "valid_samples_by_year": {str(k): int(v) for k, v in yearly.items()},
    }


def _panel_sha256(panel: pd.DataFrame) -> str:
    """Hash canonical date, ticker and float encodings independent of pandas' HDF format."""
    digest = hashlib.sha256(b"csi300-panel-v1\0")
    digest.update(len(panel).to_bytes(8, "little"))
    dates = panel.index.get_level_values("datetime").to_numpy(dtype="<M8[ns]")
    digest.update(dates.tobytes())
    codes, tickers = pd.factorize(panel.index.get_level_values("instrument"), sort=True)
    for ticker in tickers:
        digest.update(ticker.encode("utf-8") + b"\0")
    digest.update(codes.astype("<u4").tobytes())
    for field in FIELDS:
        values = panel[field].to_numpy(dtype="<f4", copy=True)
        values[np.isnan(values)] = np.nan  # Different NaN payloads have the same data meaning.
        digest.update(field.encode() + b"\0")
        digest.update(values.tobytes())
    return digest.hexdigest()


def _save_panel(folder: Path, panel: pd.DataFrame, label: str) -> dict:
    if panel.empty:
        raise ValueError(f"Empty {label} CSI300 panel")
    summary = _describe(panel)
    folder.mkdir()
    panel.to_hdf(folder / "daily_pv.h5", key="data", mode="w", format="fixed", complevel=4, complib="zlib")
    (folder / "README.md").write_text(
        f"# CSI300 {label} data\n\n"
        f"Daily historical constituents from {summary['first_date']} through {summary['last_date']}. "
        "Each row belongs to the index on that date. Missing source observations are NaN. "
        "Read with pandas.read_hdf('daily_pv.h5', key='data'). "
        "The index is (datetime, instrument). $open, $close, $high and $low are adjusted prices, "
        "$volume is trading volume and $factor is the price adjustment factor.\n",
        encoding="utf-8",
    )
    return summary


def _publish(stage: Path, root: Path, files: list[Path]) -> None:
    """Keep the previous export if file replacement fails, preserving unrelated files."""
    replaced = []
    backup = stage / "backup"
    backup.mkdir()
    for name in files:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            old = backup / name
            old.parent.mkdir(parents=True, exist_ok=True)
            os.link(dest, old)
    try:
        for name in files:
            os.replace(stage / name, root / name)
            replaced.append(name)
    except BaseException:
        for name in reversed(replaced):
            if (backup / name).exists():
                os.replace(backup / name, root / name)
            else:
                (root / name).unlink()
        raise


def _prepare(output_root: Path, provider_uri: Path, *, final: bool) -> dict:
    root = Path(output_root).expanduser().resolve()
    provider = Path(provider_uri).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    cutoff = FINAL_END if final else RESEARCH_END
    with data_write_lock(root), TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        panel = _load_panel(provider, cutoff)
        folder = FINAL_DIR if final else FULL_DIR
        datasets = {folder: _save_panel(stage / folder, panel, "final evaluation" if final else "research")}
        if not final:
            # Partial-year labels on a MultiIndex may resolve to only the first day of 2014.
            dates = panel.index.get_level_values("datetime")
            debug = panel[(dates >= pd.Timestamp("2013-01-01")) & (dates < pd.Timestamp("2015-01-01"))]
            # Span the sorted symbol list so smaller exchange codes do not dominate the sample.
            symbols = debug.index.get_level_values("instrument")
            candidates = symbols.unique().sort_values()
            selected = np.linspace(0, len(candidates) - 1, min(100, len(candidates)), dtype=int)
            debug = debug[symbols.isin(candidates[selected])]
            datasets[DEBUG_DIR] = _save_panel(stage / DEBUG_DIR, debug, "training debug")
        summary = {"provider": str(provider), "cutoff": cutoff.date().isoformat(), "datasets": datasets}
        summary["panel_sha256"] = _panel_sha256(panel)
        summary["research_panel_sha256"] = _panel_sha256(panel.loc[:RESEARCH_END]) if final else summary["panel_sha256"]
        manifest = Path("final_data_summary.json" if final else "data_summary.json")
        (stage / manifest).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        files = [Path(d) / f for d in datasets for f in ("daily_pv.h5", "README.md")]
        _publish(stage, root, [*files, manifest])
        return summary


def prepare_data(output_root: Path, provider_uri: Path) -> dict:
    """Export the research and training-debug datasets. Never reads prices beyond 2016."""
    return _prepare(output_root, provider_uri, final=False)


def prepare_final_data(output_root: Path, provider_uri: Path) -> dict:
    """Export a separate evaluation panel through 2020-08-01 after freezing the strategy."""
    return _prepare(output_root, provider_uri, final=True)
