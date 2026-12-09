from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rdagent.scenarios.qlib.experiment import csi300_data as csi


@pytest.fixture
def provider(tmp_path: Path) -> Path:
    root = tmp_path / "provider"
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    days = ["2007-12-28", "2008-01-02", "2013-01-04", "2014-12-31", "2016-12-30", "2017-01-03", "2020-07-31"]
    (root / "calendars/day.txt").write_text("\n".join(days))
    (root / "instruments/csi300.txt").write_text(
        "SH600001\t2007-12-28\t2013-01-04\n"
        "SH600001\t2016-12-30\t2020-07-31\n"
        "SZ000001\t2013-01-04\t2020-07-31\n"
    )
    for symbol, offset in [("sh600001", 0), ("sz000001", 2)]:
        folder = root / "features" / symbol
        folder.mkdir(parents=True)
        for field in csi.FIELDS:
            values = [offset, *range(10 + offset, 10 + len(days))]
            np.array(values, dtype="<f4").tofile(folder / f"{field[1:]}.day.bin")
    return root


def test_membership_boundaries_and_research_prefix(provider):
    research = csi._load_panel(provider, csi.RESEARCH_END)
    final = csi._load_panel(provider, csi.FINAL_END)
    pd.testing.assert_frame_equal(research, final.loc[:csi.RESEARCH_END])
    assert list(research.columns) == list(csi.FIELDS)
    assert research.index.names == ["datetime", "instrument"]
    assert list(research.loc["2014-12-31"].index) == ["SZ000001"]
    assert research.loc[(pd.Timestamp("2016-12-30"), "SZ000001"), "$open"] == 14
    assert csi._describe(research)["warmup_trading_days_before_2008"] == 1
    assert csi._describe(research)["valid_samples_by_year"]["2014"] == 1


def test_missing_fields_remain_missing(provider):
    (provider / "features/sz000001/volume.day.bin").unlink()
    summary = csi._describe(csi._load_panel(provider, csi.RESEARCH_END))
    assert summary["missing_by_field"]["$volume"] == 3
    assert summary["valid_samples_by_year"]["2014"] == 0


def test_debug_includes_both_ends_of_last_year(tmp_path):
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    days = ["2013-01-04", "2014-01-02", "2014-06-30", "2014-12-31", "2015-01-05", "2016-12-30"]
    (provider / "calendars/day.txt").write_text("\n".join(days))
    (provider / "instruments/csi300.txt").write_text("SH600001\t2013-01-04\t2016-12-30\n")
    folder = provider / "features/sh600001"
    folder.mkdir(parents=True)
    for field in csi.FIELDS:
        np.arange(len(days) + 1, dtype="<f4").tofile(folder / f"{field[1:]}.day.bin")
    output = tmp_path / "export"
    csi.prepare_data(output, provider)
    debug = pd.read_hdf(output / csi.DEBUG_DIR / "daily_pv.h5", key="data")
    assert debug.index.get_level_values("datetime").strftime("%Y-%m-%d").tolist() == days[:4]


def test_production_files_and_prefix_hash(provider, tmp_path):
    output = tmp_path / "exports"
    summary = csi.prepare_data(output, provider)
    assert not (output / csi.FINAL_DIR).exists()
    debug = pd.read_hdf(output / csi.DEBUG_DIR / "daily_pv.h5", key="data")
    assert debug.index.get_level_values("datetime").max() == pd.Timestamp("2014-12-31")
    assert sorted(p.name for p in (output / csi.DEBUG_DIR).iterdir()) == ["README.md", "daily_pv.h5"]
    final = csi.prepare_final_data(output, provider)
    assert summary["research_panel_sha256"] == final["research_panel_sha256"]
    assert summary["panel_sha256"] == summary["research_panel_sha256"]
    assert final["panel_sha256"] != final["research_panel_sha256"]
    pd.testing.assert_frame_equal(
        pd.read_hdf(output / csi.FULL_DIR / "daily_pv.h5", key="data"),
        pd.read_hdf(output / csi.FINAL_DIR / "daily_pv.h5", key="data").loc[:csi.RESEARCH_END],
    )
    before = (output / "data_summary.json").read_bytes()
    (provider / "features/sh600001/open.day.bin").write_bytes(b"broken")
    with pytest.raises(ValueError, match="binary size"):
        csi.prepare_data(output, provider)
    assert (output / "data_summary.json").read_bytes() == before


def test_publish_restores_previous_files_on_failure(tmp_path, monkeypatch):
    stage, output = tmp_path / "stage", tmp_path / "output"
    stage.mkdir()
    output.mkdir()
    names = [Path("first"), Path("second")]
    for name in names:
        (stage / name).write_text("new")
        (output / name).write_text("old")
    replace = csi.os.replace

    def interrupt_second(source, target):
        if source == stage / "second":
            raise OSError("simulated failure")
        return replace(source, target)

    monkeypatch.setattr(csi.os, "replace", interrupt_second)
    with pytest.raises(OSError, match="simulated"):
        csi._publish(stage, output, names)
    assert [(output / name).read_text() for name in names] == ["old", "old"]
