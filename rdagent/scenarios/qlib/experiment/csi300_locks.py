"""Cross-process locks for the market data and experiment groups in one output root."""

import fcntl
from contextlib import ExitStack, contextmanager
from pathlib import Path

from filelock import FileLock, Timeout


@contextmanager
def _data_lock(root: Path, mode: int):
    # Leave this file in place: all readers and writers must flock the same inode.
    path = root / ".csi300-data.lock"
    with path.open("ab") as handle:
        try:
            fcntl.flock(handle, mode)
        except BlockingIOError as exc:
            raise Timeout(str(path)) from exc
        yield


def data_write_lock(root: Path):
    return _data_lock(root, fcntl.LOCK_EX)


def data_read_lock(root: Path, *, wait: bool = True):
    return _data_lock(root, fcntl.LOCK_SH if wait else fcntl.LOCK_SH | fcntl.LOCK_NB)


class GroupLimitReached(Timeout):
    def __str__(self) -> str:
        return f"Both CSI300 experiment slots are occupied in {self.lock_file}."


@contextmanager
def group_run_lock(root: Path, group: str):
    runs = root.resolve() / "csi300_runs"
    group_dir = runs / group
    with data_read_lock(root, wait=False):
        group_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(group_dir / ".run.lock"), timeout=0), ExitStack() as slots:
            for number in (1, 2):
                try:
                    slots.enter_context(FileLock(str(runs / f".slot-{number}.lock"), timeout=0))
                except Timeout:
                    continue
                break
            else:
                raise GroupLimitReached(str(runs))
            yield
