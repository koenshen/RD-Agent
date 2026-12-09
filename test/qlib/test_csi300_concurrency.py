"""Exercise the course CLI's real locks using independent processes and a tiny price panel."""

import multiprocessing
import sys
import traceback
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from filelock import Timeout

from rdagent.scenarios.qlib.experiment import csi300_data as data
from scripts import csi300 as cli


DEADLINE = 30


def _argv(root, provider, *command):
    return ["csi300.py", *command, "--output-root", str(root), "--provider-uri", str(provider)]


def _closes(root):
    frame = pd.read_hdf(root / data.FULL_DIR / "daily_pv.h5", key="data")
    return tuple(frame["$close"].tolist())


def _child(root, provider, command, status, release):
    def wait_for_release():
        if not release.wait(DEADLINE):
            raise AssertionError("Parent did not release the test worker")

    def reader(args):
        with pd.HDFStore(args.output_root / data.FULL_DIR / "daily_pv.h5", mode="r") as store:
            snapshot = tuple(store["data"]["$close"])
            status.send(("reading", snapshot))
            wait_for_release()
            assert tuple(store["data"]["$close"]) == snapshot

    publish = data._publish
    write_lock = data.data_write_lock

    @contextmanager
    def observed_write_lock(output):
        status.send(("acquiring_write_lock", None))
        with write_lock(output):
            status.send(("writing", None))
            yield

    def writer(stage, output, names):
        status.send(("publishing", None))
        wait_for_release()
        publish(stage, output, names)

    try:
        with (
            patch.object(sys, "argv", _argv(root, provider, *command)),
            patch.object(cli, "_run", reader),
            patch.object(data, "data_write_lock", observed_write_lock),
            patch.object(data, "_publish", writer),
            redirect_stdout(StringIO()),
        ):
            status.send(("starting", None))
            cli.main()
        status.send(("finished", None))
    except BaseException:
        status.send(("error", traceback.format_exc()))
    finally:
        status.close()


def _expect(status, expected):
    assert status.poll(DEADLINE), f"Timed out waiting for worker to report {expected!r}"
    event, payload = status.recv()
    assert event == expected, f"Expected {expected!r}, received {event!r}: {payload}"
    return payload


@contextmanager
def _process(root, provider, *command):
    ctx = multiprocessing.get_context("spawn")
    status, sender = ctx.Pipe(duplex=False)
    release = ctx.Event()
    child = ctx.Process(target=_child, args=(root, provider, command, sender, release))
    child.start()
    sender.close()
    try:
        _expect(status, "starting")
        yield status, release
    finally:
        release.set()
        child.join(DEADLINE)
        if child.is_alive():
            child.terminate()
            child.join(DEADLINE)
            pytest.fail(f"Worker for {command!r} did not exit")
        status.close()
        assert child.exitcode == 0


@pytest.fixture
def prices(tmp_path):
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    dates = ["2008-01-02", "2012-01-04", "2014-12-31", "2016-12-30"]
    (provider / "calendars/day.txt").write_text("\n".join(dates))
    (provider / "instruments/csi300.txt").write_text(f"SH600001\t{dates[0]}\t{dates[-1]}\n")
    features = provider / "features/sh600001"
    features.mkdir(parents=True)
    for field in data.FIELDS:
        np.array([0, 10, 11, 12, 13], dtype="<f4").tofile(features / f"{field[1:]}.day.bin")
    root = tmp_path / "experiment"
    data.prepare_data(root, provider)
    return root, provider


def _run(root, provider, group, body):
    with patch.object(sys, "argv", _argv(root, provider, "run", group)), patch.object(cli, "_run", body):
        cli.main()


def _must_not_run(args):
    pytest.fail(f"Lock admitted unexpected group {args.group!r}")


def test_two_independent_groups_and_exception_reentry(prices):
    root, provider = prices
    with _process(root, provider, "run", "factor") as (factor, release_factor):
        snapshot = _expect(factor, "reading")
        assert snapshot == (10, 11, 12, 13)
        # One slot is still free. The rejection must come from same-group exclusion.
        with pytest.raises(Timeout):
            _run(root, provider, "factor", _must_not_run)

        with _process(root, provider, "run", "model") as (model, release_model):
            assert _expect(model, "reading") == snapshot
            with pytest.raises(Timeout):
                _run(root, provider, "joint", _must_not_run)
            release_factor.set()
            _expect(factor, "finished")

            def fail_after_read(args):
                assert _closes(args.output_root) == snapshot
                raise RuntimeError("synthetic run failure")

            with pytest.raises(RuntimeError, match="synthetic run failure"):
                _run(root, provider, "joint", fail_after_read)
            # Same live process, same group, model still owns the other slot.
            observed = []
            _run(root, provider, "joint", lambda args: observed.append(_closes(args.output_root)))
            assert observed == [snapshot]
            release_model.set()
            _expect(model, "finished")


def test_prepare_waits_for_all_readers_and_excludes_new_ones(prices):
    root, provider = prices
    # The next real prepare-data run will publish visibly different close prices.
    np.array([0, 20, 21, 22, 23], dtype="<f4").tofile(provider / "features/sh600001/close.day.bin")
    with _process(root, provider, "run", "factor") as (factor, release_factor):
        assert _expect(factor, "reading") == (10, 11, 12, 13)
        with _process(root, provider, "run", "model") as (model, release_model):
            assert _expect(model, "reading") == (10, 11, 12, 13)
            with _process(root, provider, "prepare-data") as (writer, release_writer):
                _expect(writer, "acquiring_write_lock")
                assert not writer.poll(0.25), "Writer reached publication while both readers were active"
                release_factor.set()
                _expect(factor, "finished")
                assert not writer.poll(0.25), "Writer reached publication while the model reader was still active"
                release_model.set()
                _expect(model, "finished")
                _expect(writer, "writing")
                _expect(writer, "publishing")
                with pytest.raises(Timeout):
                    _run(root, provider, "joint", _must_not_run)
                with _process(root, provider, "prepare-data") as (next_writer, release_next):
                    _expect(next_writer, "acquiring_write_lock")
                    assert not next_writer.poll(0.25), "Two prepare-data processes reached publication together"
                    release_writer.set()
                    _expect(writer, "finished")
                    _expect(next_writer, "writing")
                    _expect(next_writer, "publishing")
                    release_next.set()
                    _expect(next_writer, "finished")
    observed = []
    _run(root, provider, "joint", lambda args: observed.append(_closes(args.output_root)))
    assert observed == [(20, 21, 22, 23)]
