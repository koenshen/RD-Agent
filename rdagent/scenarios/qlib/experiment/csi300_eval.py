"""Freeze a validation-selected CSI300 candidate and replay it without calling an LLM."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rdagent.scenarios.qlib.experiment.csi300_protocol import GROUPS, SEED, THREADS

EXCESS = "1day.excess_return_with_cost."
MODEL_FILE = "model.py"
REFERENCE_FILE = "validation_features.parquet"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def freeze_candidate(output_root, group: str, exp, *, selection: dict | None = None) -> Path:
    """Publish one immutable bundle containing the actual configuration, code and retained columns."""
    from filelock import FileLock

    if group not in GROUPS or exp.result is None:
        raise ValueError(f"Cannot freeze {group!r} without a successfully evaluated experiment")
    root = Path(output_root)
    research_digest = json.loads((root / "data_summary.json").read_text())["research_panel_sha256"]
    parent = root / "frozen"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / group

    columns = list(exp.joint_feature_columns)
    sources = exp.joint_factor_sources
    if len(set(columns)) != len(columns) or set(columns) != set(sources):
        raise ValueError("Each selected feature must have exactly one source")
    workspace = exp.experiment_workspace
    run_env = dict(exp.joint_run_env)
    for setting in ("csi300_seed", "csi300_threads", "csi300_cpu", "csi300_provider_uri"):
        if setting in os.environ:
            run_env.setdefault(setting, os.environ[setting])
    config_name = exp.joint_config_name
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        bundle = Path(temp) / group
        bundle.mkdir()
        (bundle / "strategy.yaml.j2").write_text(workspace.file_dict[config_name], encoding="utf-8")
        factor_files = {}
        for name in columns:
            code = sources[name]
            if not isinstance(name, str) or not isinstance(code, str) or not code.strip():
                raise ValueError(f"Missing source for frozen feature {name!r}")
            filename = "factor_" + hashlib.sha256(code.encode()).hexdigest() + ".py"
            (bundle / filename).write_text(code, encoding="utf-8")
            factor_files[name] = filename
        if columns:
            import pandas as pd

            ref = pd.read_parquet(workspace.workspace_path / "combined_factors_df.parquet")["feature"]
            if ref.columns.tolist() != columns or ref.empty:
                raise ValueError("Frozen feature order differs from the actual validation input")
            if ref.index.get_level_values("datetime").max() >= pd.Timestamp("2017-01-01"):
                raise ValueError("Validation feature panel extends into the holdout")
            ref.to_parquet(bundle / REFERENCE_FILE)
        if exp.joint_model_task is not None:
            code = workspace.file_dict[MODEL_FILE]
            if not code.strip():
                raise ValueError("Selected predictor has no implementation")
            (bundle / MODEL_FILE).write_text(code, encoding="utf-8")
        # Keep these as ordered pairs: the model's feature order is part of the selected candidate.
        manifest = {
            "version": 1,
            "group": group,
            "research_panel_sha256": research_digest,
            "selection": selection or {},
            "base_features": list(exp.base_features.items()),
            "factor_sources": factor_files,
            "feature_columns": columns,
            "model": MODEL_FILE if exp.joint_model_task is not None else "LightGBM",
            "model_name": exp.joint_model_task.name if exp.joint_model_task is not None else "LightGBM",
            "model_type": exp.joint_model_task.model_type if exp.joint_model_task is not None else "tree",
            "template": config_name,
            "validation_env": {k: v for k, v in run_env.items() if k != "PYTHONPATH"},
            "sha256": {p.name: _sha256(p) for p in sorted(bundle.iterdir())},
        }
        _write_json(bundle / "manifest.json", manifest)
        with FileLock(str(parent / f"{group}.lock")):
            if dest.exists():
                old = _load_bundle(dest)
                if old != json.loads((bundle / "manifest.json").read_text()):
                    raise FileExistsError(f"A different {group} candidate is already frozen at {dest}")
            else:
                bundle.rename(dest)
    return dest / "manifest.json"


def _load_bundle(bundle: Path) -> dict:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1 or manifest["group"] != bundle.name or bundle.name not in GROUPS:
        raise ValueError(f"Unexpected frozen candidate in {bundle}")
    files = {"strategy.yaml.j2", *manifest["factor_sources"].values()}
    if manifest["model"] == MODEL_FILE:
        files.add(MODEL_FILE)
    if manifest["feature_columns"]:
        files.add(REFERENCE_FILE)
    if set(manifest["sha256"]) != files or list(manifest["factor_sources"]) != manifest["feature_columns"]:
        raise ValueError(f"Incomplete frozen candidate in {bundle}")
    for name, digest in manifest["sha256"].items():
        if Path(name).name != name or _sha256(bundle / name) != digest:
            raise ValueError(f"Frozen candidate checksum mismatch: {bundle / name}")
    return manifest


def _factor_panel(frame):
    """Match the factor runner's index convention, including redundant equal GroupBy levels."""
    import pandas as pd

    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    levels = []
    for name in ("datetime", "instrument"):
        matches = [frame.index.get_level_values(i) for i, n in enumerate(frame.index.names) if n == name]
        if not matches or not all(matches[0].equals(other) for other in matches[1:]):
            raise ValueError(f"Missing or ambiguous factor index level {name}")
        levels.append(matches[0])
    frame = frame.copy(deep=False)
    frame.index = pd.MultiIndex.from_arrays(levels, names=["datetime", "instrument"])
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError("Frozen factor returned duplicate panel keys or column names")
    return frame.sort_index()


def _recompute_features(bundle: Path, manifest: dict, daily_pv: Path, workspace: Path) -> None:
    import pandas as pd

    from rdagent.scenarios.qlib.experiment.csi300_data import RESEARCH_END

    columns = manifest["feature_columns"]
    if not columns:
        return
    frames = []
    for filename in dict.fromkeys(manifest["factor_sources"].values()):
        names = [name for name in columns if manifest["factor_sources"][name] == filename]
        with tempfile.TemporaryDirectory(dir=workspace) as temp:
            folder = Path(temp)
            (folder / "daily_pv.h5").symlink_to(daily_pv)
            shutil.copyfile(bundle / filename, folder / "factor.py")
            with (workspace / (filename + ".log")).open("w") as log:
                subprocess.run(
                    [sys.executable, "factor.py"],
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=3600,
                )
            frame = _factor_panel(pd.read_hdf(folder / "result.h5"))
            frames.append(frame.loc[:, names])
    combined = pd.concat(frames, axis=1).sort_index().loc[:, columns]
    reference = _factor_panel(pd.read_parquet(bundle / REFERENCE_FILE))
    # Compare the whole historical prefix, including rows or non-null values that
    # appear only when later data are supplied. This checks the research boundary.
    replay_history = combined.loc[:RESEARCH_END]
    if not reference.index.equals(replay_history.index):
        raise ValueError("Frozen factor replay changed research-period panel rows")
    pd.testing.assert_frame_equal(
        reference, replay_history, check_dtype=False, check_exact=False,
        check_freq=False, rtol=1e-6, atol=1e-9,
    )
    combined.columns = pd.MultiIndex.from_product([["feature"], columns])
    combined.to_parquet(workspace / "combined_factors_df.parquet")


def _load_strategy(path: Path) -> dict:
    """Read the rendered strategy with the same safe YAML parser as Qlib's qrun."""
    from ruamel.yaml import YAML

    with path.open(encoding="utf-8") as stream:
        return YAML(typ="safe", pure=True).load(stream)


def _train_in_worker() -> None:
    """Run Qlib's standard task trainer and read only the recorder returned by this fit."""
    import random

    import numpy as np
    import pandas as pd
    import qlib
    from qlib.model.trainer import task_train

    random.seed(SEED)
    np.random.seed(SEED)
    sys.path.insert(0, str(Path.cwd()))  # GeneralPTNN imports the frozen model.model_cls.
    config = _load_strategy(Path("strategy.yaml"))
    qlib.init(**config["qlib_init"])
    rec = task_train(config["task"], experiment_name="csi300_holdout")
    returns = rec.load_object("portfolio_analysis/report_normal_1day.pkl")
    returns.to_parquet("daily_portfolio.parquet")
    pd.concat(
        {"IC": rec.load_object("sig_analysis/ic.pkl"), "Rank IC": rec.load_object("sig_analysis/ric.pkl")},
        axis=1,
    ).to_parquet("daily_signal.parquet")
    pd.Series(rec.list_metrics(), dtype=float).to_csv("qlib_metrics.csv", header=["value"])


def _run_group(root: Path, group: str, work: Path, manifest: dict, provider: Path, dates: dict) -> None:
    from jinja2 import Environment

    bundle = root / "frozen" / group
    daily_pv = root / "factor_implementation_source_data_final" / "daily_pv.h5"
    _recompute_features(bundle, manifest, daily_pv, work)
    if manifest["model"] == MODEL_FILE:
        shutil.copyfile(bundle / MODEL_FILE, work / MODEL_FILE)
    env = {
        **manifest["validation_env"],
        **dates,
        "csi300_provider_uri": str(provider),
        "csi300_seed": str(SEED),
        "csi300_threads": str(THREADS),
        "csi300_cpu": "1",
    }
    template = Environment(autoescape=False).from_string((bundle / "strategy.yaml.j2").read_text())
    (work / "strategy.yaml").write_text(template.render(**env), encoding="utf-8")
    before = time.perf_counter()
    source_root = str(Path(__file__).resolve().parents[4])
    worker_env = {
        **os.environ,
        "PYTHONHASHSEED": str(SEED),
        "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join([source_root, os.getenv("PYTHONPATH", "")]),
    }
    with (work / "train.log").open("w") as log:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--qlib-worker"],
            cwd=work, env=worker_env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    _write_json(work / "timing.json", {"train_and_backtest_seconds": time.perf_counter() - before})


def _group_results(group: str, folder: Path, manifest: dict):
    import numpy as np
    import pandas as pd

    report = pd.read_parquet(folder / "daily_portfolio.parquet").sort_index()
    if report.empty or report.index.has_duplicates:
        raise ValueError(f"{group} has an empty or duplicate-date portfolio report")
    required = report[["return", "cost", "bench"]]
    if not np.isfinite(required.to_numpy()).all():
        raise ValueError(f"{group} has incomplete daily portfolio or benchmark returns")
    net = report["return"] - report["cost"]
    nav = (1 + net).cumprod()
    bench_nav = (1 + report["bench"]).cumprod()
    if (nav <= 0).any() or (bench_nav <= 0).any():
        raise ValueError(f"{group} has nonpositive NAV")
    # Include the initial capital of 1 in the running high, including on a losing first day.
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    signals = pd.read_parquet(folder / "daily_signal.parquet").sort_index()
    if signals.index.has_duplicates or signals.dropna(subset=["Rank IC"]).empty:
        raise ValueError(f"{group} has no usable daily Rank IC")
    curves = pd.DataFrame({
        "net_return": net, "benchmark_return": report["bench"], "cost": report["cost"],
        "net_excess_return": net - report["bench"], "turnover": report["turnover"],
        "net_nav": nav, "benchmark_nav": bench_nav,
        "relative_nav": nav / bench_nav, "net_drawdown": drawdown,
    }).join(signals, how="outer")
    metrics = pd.read_csv(folder / "qlib_metrics.csv", index_col=0)["value"]
    select = manifest["selection"]
    counts = ("elapsed_seconds", "total_loops", "valid_loops", "accepted_loops", "selected_loop")
    excess_stats = ("annualized_return", "information_ratio", "max_drawdown")
    row = {
        "group": group, "base_factor_count": len(manifest["base_features"]),
        "added_factor_count": len(manifest["feature_columns"]), "model": manifest["model_name"],
        **{key: select.get(key) for key in counts},
        "train_and_backtest_seconds": json.loads((folder / "timing.json").read_text())["train_and_backtest_seconds"],
        "trading_days": len(net),
        "first_trading_date": str(net.index.min().date()),
        "last_trading_date": str(net.index.max().date()),
        **{key: metrics[key] for key in ("IC", "ICIR", "Rank IC", "Rank ICIR")},
        "net_portfolio_cagr": nav.iloc[-1] ** (252 / len(net)) - 1,
        "net_portfolio_mdd": drawdown.min(), "mean_daily_turnover": report["turnover"].mean(),
        **{f"qlib_excess_with_cost_{k}": metrics[EXCESS + k] for k in excess_stats},
    }
    return row, curves


def _write_comparison(directory: Path, manifests: dict, dates: dict, *, output_dir: Path | None = None) -> None:
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output_dir = output_dir or directory
    first, last = pd.Timestamp(dates["test_start"]), pd.Timestamp(dates["test_end"])
    rows, frames = [], {}
    for group in GROUPS:
        row, frame = _group_results(group, directory / group, manifests[group])
        trading_index = frame["net_nav"].dropna().index
        if trading_index.min() < first or trading_index.max() > last:
            raise ValueError(f"{group} produced portfolio data outside the frozen test interval")
        if frames:
            pd.testing.assert_series_equal(
                frame["benchmark_return"].dropna(), frames["baseline"]["benchmark_return"].dropna()
            )
        rows.append(row)
        frames[group] = frame
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)
    pd.concat(frames, names=["group", "date"]).to_csv(output_dir / "curves.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for group, frame in frames.items():
        axes[0].plot(frame.index, frame["net_nav"], label=group)
        axes[1].plot(frame.index, frame["relative_nav"], label=group)
    base = frames["baseline"]
    axes[0].plot(base.index, base["benchmark_nav"], label="CSI 300", color="black", linestyle="--")
    axes[1].axhline(1, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Portfolio NAV after costs")
    axes[1].set_ylabel("Portfolio NAV / CSI 300 NAV")
    axes[1].set_xlabel("Holdout trading date")
    axes[0].legend(ncol=3)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(output_dir / "curves.png", dpi=160)
    plt.close(fig)


def evaluate_frozen(output_root, provider_uri) -> Path:
    """Refit the four frozen candidates and score them on one untouched test period.

    Each completed group is committed independently. A retry continues from the last
    completed group only if its inputs (including frozen source and market panel) match.
    """
    from rdagent.scenarios.qlib.experiment.csi300_locks import data_read_lock

    root = Path(output_root).expanduser().resolve()
    provider = Path(provider_uri).expanduser().resolve()
    with data_read_lock(root):
        return _evaluate_frozen(root, provider)


def _evaluate_frozen(root: Path, provider: Path) -> Path:
    from filelock import FileLock

    from rdagent.scenarios.qlib.experiment.csi300_protocol import segment_dates

    bundles = {g: root / "frozen" / g for g in GROUPS}
    manifests = {g: _load_bundle(p) for g, p in bundles.items()}
    baseline = manifests["baseline"]
    if any(m["base_features"] != baseline["base_features"] for m in manifests.values()):
        raise ValueError("All four candidates must share the same ordered baseline factors")
    if any(manifests[g]["model"] != "LightGBM" for g in ("baseline", "factor")):
        raise ValueError("The baseline and factor-only portfolios must use fixed LightGBM")
    if manifests["model"]["factor_sources"] != baseline["factor_sources"]:
        raise ValueError("The model-only portfolio must keep the baseline feature set fixed")
    dates = segment_dates(provider, final=True)
    research = json.loads((root / "data_summary.json").read_text())
    final = json.loads((root / "final_data_summary.json").read_text())
    if research["research_panel_sha256"] != final["research_panel_sha256"] or final["provider"] != str(provider):
        raise ValueError("Research and holdout panels must use the same provider and historical market observations")
    if any(m["research_panel_sha256"] != final["research_panel_sha256"] for m in manifests.values()):
        raise ValueError("The historical market data changed after a candidate was frozen")
    research_dates = segment_dates(provider)
    protocol = {"dates": research_dates, "research_panel_sha256": research["research_panel_sha256"],
                "seed": SEED, "threads": THREADS}
    for group, manifest in manifests.items():
        if manifest["selection"].get("protocol") != protocol:
            raise ValueError(f"The frozen {group} selection uses a different research protocol")
        if any(manifest["validation_env"].get(k) != v for k, v in research_dates.items()):
            raise ValueError(f"The measured {group} date splits differ from its frozen research protocol")
    key = {
        "provider": str(provider), "dates": dates,
        "market_sha256": final["panel_sha256"],
        "frozen_sha256": {g: _sha256(p / "manifest.json") for g, p in bundles.items()},
    }
    directory = root / "evaluation"
    directory.mkdir(exist_ok=True)
    with FileLock(str(directory / "evaluation.lock")):
        inputs = directory / "inputs.json"
        if inputs.exists():
            if json.loads(inputs.read_text()) != key:
                raise ValueError("Inputs changed since the first evaluation. Use a new output root.")
        else:
            pending = directory / "inputs.tmp"
            _write_json(pending, key)
            pending.replace(inputs)
        if (directory / "complete.json").exists():
            return directory
        for group in GROUPS:
            work = directory / group
            # Keep the absolute recorder/artifact paths inside the MLflow store valid after completion.
            # The completion marker is published only after Qlib and the reporting checks both succeed.
            completed = work / "complete.json"
            if completed.exists():
                continue
            work.mkdir(exist_ok=True)
            try:
                _run_group(root, group, work, manifests[group], provider, dates)
                _group_results(group, work, manifests[group])
            except Exception as error:
                raise RuntimeError(f"Frozen {group} evaluation failed. Diagnostics: {work}") from error
            _write_json(completed.with_suffix(".tmp"), {"group": group})
            completed.with_suffix(".tmp").replace(completed)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp)
            _write_comparison(directory, manifests, dates, output_dir=stage)
            _write_json(stage / "complete.json", {"groups": list(GROUPS)})
            for name in ("metrics.csv", "curves.csv", "curves.png", "complete.json"):
                (stage / name).replace(directory / name)
    return directory


if __name__ == "__main__" and sys.argv[1:] == ["--qlib-worker"]:
    _train_in_worker()
