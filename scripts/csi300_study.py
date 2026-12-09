"""Run or resume the four approved CSI300 conditions. No work starts on import."""

import argparse
import fcntl
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COURSE_CLI = REPO / "scripts/csi300.py"
sys.path.insert(0, str(REPO))

from rdagent.scenarios.qlib.experiment.csi300_api import resolve_api
from rdagent.scenarios.qlib.experiment.csi300_eval import _load_bundle
from rdagent.scenarios.qlib.experiment.csi300_locks import data_read_lock
from rdagent.scenarios.qlib.experiment.csi300_protocol import GROUPS, SEED, THREADS, segment_dates

BUDGET = 7200
EXCESS = "1day.excess_return_with_cost."
REQUIRED_METRICS = ("IC", EXCESS + "annualized_return", EXCESS + "max_drawdown")
METRICS = (*REQUIRED_METRICS, "ICIR", "Rank IC", "Rank ICIR", EXCESS + "information_ratio")
PACKAGES = ("rdagent", "pyqlib", "lightgbm", "torch", "pandas", "numpy", "litellm", "tables", "pyarrow")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _git_sha():
    return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--verify", "HEAD"], text=True).strip()


def _secret_values(environ):
    suffixes = ("_API_KEY", "_TOKEN", "_PASSWORD", "_SECRET", "_SIGNING_KEY")
    return sorted({value.encode() for key, value in environ.items()
                   if value and key.upper().endswith(suffixes)}, key=len, reverse=True)


def _versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    qlib_env = os.environ.get("CONDA_ENV_NAME", "rdagent4qlib")
    result = {"python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(),
              "packages": versions, "qlib_conda_env": qlib_env}
    if shutil.which("conda"):
        try:
            proc = subprocess.run(["conda", "list", "-n", qlib_env, "--json"], capture_output=True,
                                  text=True, check=True, timeout=45)
            result["qlib_packages"] = {p["name"]: p["version"] for p in json.loads(proc.stdout)
                                       if p["name"] in (*PACKAGES, "python")}
        except (OSError, ValueError, subprocess.SubprocessError):
            result["qlib_packages"] = "version query unavailable"
    return result


def _tmux():
    return {name: value for name in ("CSI300_SESSION", "CSI300_TMUX_SOCKET")
            if (value := os.environ.get(name)) and re.fullmatch(r"[\w./-]{1,240}", value)}


def _api_settings(route, environ):
    settings = {**route, "concurrent_chat_requests_per_group": 1,
                "max_concurrent_groups": 2, "threads_per_group": THREADS}
    usage = environ["LITELLM_CHAT_INCLUDE_USAGE"].strip().lower()
    if usage not in {"1", "true", "t", "yes", "y", "on", "0", "false", "f", "no", "n", "off"}:
        raise ValueError("LITELLM_CHAT_INCLUDE_USAGE must be a boolean")
    settings["LITELLM_CHAT_INCLUDE_USAGE"] = usage in {"1", "true", "t", "yes", "y", "on"}
    for name in ("CHAT_MAX_TOKENS", "LITELLM_CHAT_MAX_TOKENS", "CHAT_TEMPERATURE", "LITELLM_CHAT_TEMPERATURE"):
        value = environ.get(name)
        settings[name] = value if value and re.fullmatch(r"\d+(?:\.\d+)?", value) else None
    return settings


def _check_resume_route(history, current):
    header = history[0]
    recorded = dict(header.get("api", {}))
    if header["format"] == 1 and recorded.get("embedding_base"):
        # v1 logged the raw endpoint, while the child stripped an optional /embeddings suffix.
        recorded["embedding_base"] = recorded["embedding_base"].removesuffix("/embeddings")
    for key in current:
        if recorded.get(key) != current[key]:
            raise ValueError(f"Cannot resume: {key} differs from the study journal. Start a new study for a new route.")
    for row in history[1:]:
        if row.get("event") == "supervisor":
            settings = row.get("api", row)
            keys = current if "api" in row or header["format"] == 2 else ("chat_model", "embedding_model")
            if any(settings.get(key) != current[key] for key in keys):
                raise ValueError("Cannot resume a journal containing different supervisor model routes")


@contextmanager
def _study_lock(root):
    directory = root / "csi300_runs"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".study.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another study is active under {root}") from exc
        yield lock


class Journal:
    def __init__(self, path, stream, history):
        self.path = path
        self.stream = stream
        self.history = history
        self.lock = threading.Lock()

    def add(self, event, **fields):
        with self.lock:
            row = {"time": _now(), "event": event, **fields}
            self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.history.append(row)
            if event == "running":
                print(f"{row['time']}  {row['group']}  running  pid={row['pid']}", flush=True)
            elif event == "finish":
                print(f"{row['time']}  {row['group']}  {row['status']}  exit={row['exit_code']}", flush=True)
            elif event == "study_status":
                print(f"{row['time']}  study  {row['status']}", flush=True)


def _protocol(root, provider):
    summary = json.loads((root / "data_summary.json").read_text())
    digest = summary["research_panel_sha256"]
    if Path(summary["provider"]).resolve() != provider or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Research provider or data fingerprint does not match the data summary")
    for folder in ("factor_implementation_source_data", "factor_implementation_source_data_debug"):
        if not (root / folder / "daily_pv.h5").is_file():
            raise ValueError(f"Missing research data under {root / folder}")
    return {"research_panel_sha256": digest, "dates": segment_dates(provider), "seed": SEED, "threads": THREADS}


def _frozen(root, group, protocol, route, *, legacy_launch=False):
    bundle = root / "frozen" / group
    manifest = _load_bundle(bundle)
    selection = manifest["selection"]
    if (selection["mode"] != group or selection["protocol"] != protocol
            or manifest["research_panel_sha256"] != protocol["research_panel_sha256"]):
        raise ValueError("Frozen protocol does not match this study")
    if group != "baseline" and not (legacy_launch and "api" not in selection):
        if selection.get("api") != route:
            raise ValueError("Frozen model route does not match the study journal")
    attempt = Path(selection["run_directory"]).resolve()
    if attempt.parent != (root / "csi300_runs" / group) or not attempt.name.startswith("run-"):
        raise ValueError("Frozen run directory does not belong to this group")
    rounds = json.loads((attempt / "rounds.json").read_text())
    valid = sum(bool(r.get("valid")) for r in rounds)
    if len(rounds) != selection["completed_loops"] or valid != selection["valid_loops"]:
        raise ValueError("Frozen candidate round counts disagree with its attempt")
    measured = selection["validation_metrics"]
    if any(not math.isfinite(measured.get(key, math.nan)) for key in REQUIRED_METRICS):
        raise ValueError("Frozen validation metrics are incomplete")
    return {"manifest": str(bundle / "manifest.json"), "attempt": str(attempt), "rounds": str(attempt / "rounds.json"),
            "trace": str(attempt / "trace"), "workspaces": str(attempt / "workspaces"), "commit": selection["commit"],
            "search_budget": selection["search_budget"], "completed_loops": len(rounds), "valid_loops": valid,
            "no_valid_search_rounds": group != "baseline" and valid == 0,
            "accepted_loops": selection["accepted_loops"], "selected_loop": selection.get("selected_loop"),
            "metrics": {key: measured[key] for key in METRICS if key in measured}}


def _run_group(root, provider, group, protocol, journal, lock, route, child_env):
    folder = root / "csi300_runs" / group
    folder.mkdir(exist_ok=True)
    launches = [r for r in journal.history if r.get("group") == group and r["event"] == "launch"]
    finishes = {r["id"]: r for r in journal.history if r.get("group") == group and r["event"] == "finish"}
    bundle = root / "frozen" / group

    def validate(launch):
        legacy_launch = journal.history[0]["format"] == 1 and "api" not in launch
        if group != "baseline" and not legacy_launch and launch.get("api") != route:
            raise ValueError("Recorded launch used a different model route")
        result = _frozen(root, group, protocol, route, legacy_launch=legacy_launch)
        if (result["commit"] != launch["commit"]
                or (group != "baseline" and result["search_budget"] != launch["duration"])):
            raise ValueError("Frozen result does not match the recorded launch")
        return result

    if bundle.exists():
        try:
            if not launches or finishes.get(launches[-1]["id"], {}).get("exit_code", 0) != 0:
                raise ValueError("Frozen directory has no matching successful or interrupted launch")
            frozen = validate(launches[-1])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            journal.add("blocked", group=group, reason="existing frozen result failed validation", detail=str(exc))
            return False
        journal.add("skip", group=group, reason="verified frozen files, protocol, attempt and metrics", **frozen)
        return True

    # An inherited flock prevents a new supervisor while a surviving child is running.
    # For an interrupted supervisor without an exit timestamp, charge the whole
    # interval conservatively; downtime never grants an extra research budget.
    spent = 0.0
    for launch in launches:
        previous = finishes.get(launch["id"])
        if previous is None:
            elapsed = max(0, time.time() - launch["started_epoch"])
            journal.add("finish", group=group, id=launch["id"], exit_code=None, elapsed=elapsed,
                        status="interrupted", reason="upper bound through resume; no frozen candidate")
        else:
            elapsed = previous["elapsed"]
        spent += elapsed
    remaining = BUDGET - math.ceil(spent)
    if group != "baseline" and remaining <= 0:
        journal.add("blocked", group=group, reason="research budget exhausted without a valid freeze",
                    charged_seconds=round(spent, 3), budget_seconds=BUDGET)
        return False
    duration = "2h" if not launches or group == "baseline" else f"{remaining}s"
    command = [sys.executable, "-u", str(COURSE_CLI), "run", group, "--output-root", str(root),
               "--provider-uri", str(provider), "--all-duration", duration]
    run_id = uuid.uuid4().hex
    console = folder / f"console-{run_id}.log"
    before = set(folder.glob("run-*"))
    commit = _git_sha()
    started = time.time()
    timer = time.monotonic()
    launch = {"commit": commit, "duration": duration}
    if group != "baseline":
        launch["api"] = route
    journal.add("launch", group=group, id=run_id, started_epoch=started, **launch,
                charged_before_seconds=round(spent, 3), command=shlex.join(command),
                console=str(console), attempt_parent=str(folder))
    secrets = _secret_values(child_env)
    try:
        with console.open("xb") as output, subprocess.Popen(
            command, cwd=REPO, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)
        ) as proc:
            journal.add("running", group=group, id=run_id, pid=proc.pid)
            for line in proc.stdout:
                for secret in secrets:
                    line = line.replace(secret, b"[redacted]")
                output.write(line)
                output.flush()
            code = proc.wait()
    except OSError as exc:
        journal.add("finish", group=group, id=run_id, exit_code=None, status="launcher_error",
                    elapsed=round(time.monotonic() - timer, 3), console=str(console), reason=type(exc).__name__)
        return False
    elapsed = round(time.monotonic() - timer, 3)
    new_attempts = sorted(str(p) for p in set(folder.glob("run-*")) - before)
    fields = {"exit_code": code, "elapsed": elapsed, "attempts": new_attempts, "console": str(console)}
    if code == 0:
        try:
            frozen = validate(launch)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            journal.add("finish", group=group, id=run_id, status="invalid_freeze", reason=str(exc), **fields)
            return False
        journal.add("finish", group=group, id=run_id, status="frozen", **fields, **frozen)
        return True
    journal.add("finish", group=group, id=run_id, status="failed", **fields)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start", help="Start a new four-condition study")
    start.add_argument("--output-root", type=Path, default=REPO / "git_ignore_folder")
    start.add_argument("--provider-uri", type=Path, default=Path.home() / ".qlib/qlib_data/cn_data")
    start.add_argument("--log", type=Path, help="New .txt reproduction journal in the repository root")
    resume = commands.add_parser("resume", help="Continue this exact study and keep the previous journal")
    resume.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = (args.log or (REPO / f"csi300_study_{timestamp}_{uuid.uuid4().hex[:8]}.txt")).expanduser().resolve()
    if log.parent != REPO or log.suffix != ".txt":
        raise ValueError("The reproduction journal must be a .txt file in the repository root")
    if args.action == "start":
        root, provider = args.output_root.expanduser().resolve(), args.provider_uri.expanduser().resolve()
    else:
        with log.open(encoding="utf-8") as stream:
            header = json.loads(stream.readline())
        if header.get("event") != "study" or header.get("format") not in (1, 2) or header.get("budget_seconds") != BUDGET:
            raise ValueError("Unrecognized study journal")
        root, provider = Path(header["output_root"]), Path(header["provider"])
    if not (root / "data_summary.json").is_file():
        raise ValueError(f"Missing prepared research data in {root}")
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")
    api = resolve_api()
    child_env = os.environ.copy()
    api.apply(child_env)
    route = api.log_settings()
    settings = _api_settings(route, child_env)
    with _study_lock(root) as lock, data_read_lock(root):
        protocol = _protocol(root, provider)
        pointer = root / "csi300_runs/.study-journal"
        if pointer.exists() and (args.action == "start" or Path(pointer.read_text().strip()) != log):
            raise ValueError(f"This root already has a study. Resume its journal: {pointer.read_text().strip()}")
        if args.action == "start":
            if any((root / "frozen" / group).exists() for group in GROUPS):
                raise ValueError("This root already contains frozen results. Resume the matching study journal.")
            history = []
        else:
            with log.open(encoding="utf-8") as stream:
                history = [json.loads(line) for line in stream if line.strip()]
            if history[0]["protocol"] != protocol:
                raise ValueError("Prepared data or calendar changed since this study was started")
            _check_resume_route(history, route)
        mode = "x" if args.action == "start" else "a"
        with log.open(mode, encoding="utf-8") as stream:
            journal = Journal(log, stream, history)
            if args.action == "start":
                journal.add("study", format=2, output_root=str(root), provider=str(provider), protocol=protocol,
                            data_summary=str(root / "data_summary.json"), log=str(log), budget_seconds=BUDGET,
                            research_hdf=str(root / "factor_implementation_source_data/daily_pv.h5"),
                            debug_hdf=str(root / "factor_implementation_source_data_debug/daily_pv.h5"),
                            frozen_directories={g: str(root / "frozen" / g) for g in GROUPS}, api=settings,
                            commit=_git_sha(), command=shlex.join([sys.executable, str(REPO / "scripts/csi300_study.py"),
                                "start", "--output-root", str(root), "--provider-uri", str(provider), "--log", str(log)]))
            if not pointer.exists():
                with pointer.open("x", encoding="utf-8") as target:
                    target.write(str(log) + "\n")
            journal.add("supervisor", action=args.action, pid=os.getpid(), commit=_git_sha(), environment=_versions(),
                        tmux=_tmux(),
                        schedule=[["baseline"], ["factor", "model"], ["joint"]],
                        chat_model=route["chat_model"], embedding_model=route["embedding_model"], api=settings)
            print(log, flush=True)

            def run(group):
                try:
                    return _run_group(root, provider, group, protocol, journal, lock, route, child_env)
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                    journal.add("error", group=group, reason=type(exc).__name__)
                    return False

            success = run("baseline")
            if success:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(run, group) for group in ("factor", "model")]
                    # Collect both results even if the first search failed.
                    results = [future.result() for future in futures]
                success = all(results)
            if success:
                success = run("joint")
            else:
                journal.add("pending", group="joint", reason="required predecessor groups did not all freeze successfully")
            journal.add("study_status", status="completed" if success else "incomplete", holdout_evaluated=False)
            return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
