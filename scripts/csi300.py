"""Course workflow. prepare-data only exports data; run and evaluate explicitly start experiments."""

import argparse
import asyncio
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rdagent.scenarios.qlib.experiment.csi300_protocol import GROUPS, SEED, THREADS, segment_dates


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--output-root", type=Path, default=REPO / "git_ignore_folder")
    paths.add_argument("--provider-uri", type=Path, default=Path.home() / ".qlib/qlib_data/cn_data")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare-data", parents=[paths], help="Export research and debug data only")
    run = commands.add_parser("run", parents=[paths], help="Run one course condition in the rdagent environment")
    run.add_argument("group", choices=GROUPS)
    run.add_argument("--all-duration", default="2h", help="Search time budget, for example 2h or 30m")
    commands.add_parser("evaluate", parents=[paths], help="Evaluate the four frozen groups on the holdout")
    args = parser.parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    args.provider_uri = args.provider_uri.expanduser().resolve()
    duration_pattern = r"(?:[1-9]\d*(?:\.\d+)?|0\.\d*[1-9]\d*)[smhd]"
    if args.command == "run" and not re.fullmatch(duration_pattern, args.all_duration):
        parser.error("--all-duration must be positive and include s, m, h or d")
    return args


def _configure_api():
    # Accept both the course API exports and RD-Agent's normal environment names.
    chat_base = os.environ.get("OPENAI_API_BASE") or os.environ.get("LLM_BASE_URL", "")
    emb_base = os.environ.get("LITELLM_PROXY_API_BASE") or os.environ.get("EMBEDDING_BASE_URL", "")
    emb_key = os.environ.get("LITELLM_PROXY_API_KEY") or os.environ.get("EMBEDDING_API_KEY")
    if not chat_base or not emb_base or not emb_key:
        raise ValueError("Set the Qwen and embedding service URLs and embedding credential before running a search")
    os.environ.update(
        OPENAI_API_BASE=chat_base.rstrip("/"),
        OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY", "empty"),
        LITELLM_PROXY_API_BASE=emb_base.rstrip("/").removesuffix("/embeddings"),
        LITELLM_PROXY_API_KEY=emb_key,
        BACKEND="rdagent.oai.backend.LiteLLMAPIBackend",
        CHAT_MODEL="openai/Qwen3.8-27B",
        EMBEDDING_MODEL="litellm_proxy/BAAI/bge-m3",
        CHAT_MODEL_MAP="{}",
        LITELLM_CHAT_MODEL="openai/Qwen3.8-27B",
        LITELLM_EMBEDDING_MODEL="litellm_proxy/BAAI/bge-m3",
        LITELLM_CHAT_MODEL_MAP="{}",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )


def _configure_run(root, provider, dates, attempt):
    qlib_env = os.environ.get("CONDA_ENV_NAME", "rdagent4qlib")
    # Use the same interpreter to compute a factor in search and in frozen replay.
    factor_python = subprocess.check_output(
        ["conda", "run", "-n", qlib_env, "python", "-c", "import sys; print(sys.executable)"], text=True
    ).strip()
    if not Path(factor_python).is_file():
        raise RuntimeError(f"Could not resolve the Python executable in {qlib_env!r}")
    for arm in ("FACTOR", "MODEL", "QUANT"):
        for k, v in dates.items():
            os.environ[f"QLIB_{arm}_{k.upper()}"] = v
    os.environ.update(
        csi300_provider_uri=str(provider),
        csi300_threads=str(THREADS),
        csi300_seed=str(SEED),
        csi300_cpu="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONHASHSEED=str(SEED),
        OMP_NUM_THREADS=str(THREADS),
        MKL_NUM_THREADS=str(THREADS),
        OPENBLAS_NUM_THREADS=str(THREADS),
        FACTOR_COSTEER_DATA_FOLDER=str(root / "factor_implementation_source_data"),
        FACTOR_COSTEER_DATA_FOLDER_DEBUG=str(root / "factor_implementation_source_data_debug"),
        FACTOR_COSTEER_PYTHON_BIN=factor_python,
        MODEL_COSTEER_ENV_TYPE="conda",
        CACHE_WITH_PICKLE="False",
        PICKLE_CACHE_FOLDER_PATH_STR=str(attempt / "pickle_cache"),
        WORKSPACE_PATH=str(attempt / "workspaces"),
        LOG_TRACE_PATH=str(attempt / "trace"),
        STEP_SEMAPHORE="1",
        MULTI_PROC_N="1",
        SUBPROC_STEP="False",
        QLIB_QUANT_ACTION_SELECTION="bandit",
    )


def _metrics(exp):
    if exp is None or exp.result is None:
        return {}
    return {str(k): float(v) for k, v in exp.result.items() if math.isfinite(float(v))}


def _run(args):
    from dotenv import load_dotenv
    from filelock import FileLock

    root, provider, group = args.output_root, args.provider_uri, args.group
    load_dotenv(REPO / ".env")
    summary = json.loads((root / "data_summary.json").read_text())
    if summary["provider"] != str(provider):
        raise ValueError("Data summary belongs to a different Qlib provider")
    for folder in ("factor_implementation_source_data", "factor_implementation_source_data_debug"):
        if not (root / folder / "daily_pv.h5").is_file():
            raise FileNotFoundError(f"Missing {folder}/daily_pv.h5; run prepare-data")
    if group != "baseline":
        _configure_api()

    dates = segment_dates(provider)
    protocol = {
        "research_panel_sha256": summary["research_panel_sha256"],
        "dates": dates,
        "seed": SEED,
        "threads": THREADS,
    }
    runs = root / "csi300_runs" / group
    runs.mkdir(parents=True, exist_ok=True)
    with FileLock(str(runs / ".run.lock"), timeout=0):
        if (root / "frozen" / group / "manifest.json").exists():
            raise FileExistsError(f"A frozen {group} result already exists in {root}")
        baseline_metrics = None
        if group != "baseline":
            baseline_path = root / "frozen/baseline/manifest.json"
            if not baseline_path.is_file():
                raise FileNotFoundError("Run baseline before the three search conditions")
            initial = json.loads(baseline_path.read_text())["selection"]
            if initial["protocol"] != protocol:
                raise ValueError("The frozen baseline uses different data or research settings")
            baseline_metrics = initial["validation_metrics"]
        attempt = Path(mkdtemp(prefix="run-", dir=runs))
        _configure_run(root, provider, dates, attempt)
        # Several inherited caches use cwd. Keep all four groups independent.
        os.chdir(attempt)
        import numpy as np
        import pandas as pd

        from rdagent.app.qlib_rd_loop.conf import QUANT_PROP_SETTING
        from rdagent.app.qlib_rd_loop.quant import QuantRDLoop
        from rdagent.scenarios.qlib.experiment.csi300_eval import freeze_candidate

        random.seed(SEED)
        np.random.seed(SEED)
        fixed_action = group if group in ("factor", "model") else None
        loop = QuantRDLoop(QUANT_PROP_SETTING, fixed_action=fixed_action)
        loop.plan["user_instruction"] = (
            "Use CPU-compatible models. Each feature may use only information available at the signal date. "
            "Use only the supplied research-period market data."
        )
        started = time.monotonic()
        loop.ensure_baseline(None if baseline_metrics is None else pd.Series(baseline_metrics, dtype=float))
        if group != "baseline":
            asyncio.run(loop.run(all_duration=args.all_duration))
        elapsed = time.monotonic() - started
        accepted = loop.trace.get_accepted_experiment()
        rounds = []
        selected = None
        for idx, (exp, fb) in enumerate(loop.trace.hist):
            li = loop.trace.idx2loop_id.get(idx, idx)
            if exp is accepted:
                selected = li
            ws = getattr(exp, "experiment_workspace", None)
            parents = loop.trace.dag_parent[idx]
            model_task = getattr(exp, "joint_model_task", None)
            valid = hasattr(exp, "joint_config_name")
            rounds.append(
                {
                    "loop": li,
                    "parent_loop": loop.trace.idx2loop_id[parents[0]] if parents else None,
                    "action": getattr(getattr(exp, "hypothesis", None), "action", None),
                    "hypothesis": str(exp.hypothesis) if exp is not None else None,
                    "valid": valid,
                    "accepted": bool(fb),
                    "feedback": str(fb),
                    "validation_metrics": _metrics(exp),
                    "workspace": str(ws.workspace_path) if ws else None,
                    "model": model_task.name if model_task else ("LightGBM" if valid else None),
                    "additional_features": list(getattr(exp, "joint_feature_columns", ())),
                }
            )
        (attempt / "rounds.json").write_text(json.dumps(rounds, indent=2, ensure_ascii=False) + "\n")
        selection = {
            "mode": group, "protocol": protocol, "run_directory": str(attempt),
            "validation_metrics": _metrics(accepted), "selected_loop": selected,
            "elapsed_seconds": elapsed, "search_budget": args.all_duration if group != "baseline" else None,
            "total_loops": sum(bool(steps) for steps in loop.loop_trace.values()),
            "completed_loops": len(rounds),
            "valid_loops": sum(row["valid"] for row in rounds),
            "accepted_loops": sum(row["accepted"] for row in rounds),
            "commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        }
        print(freeze_candidate(root, group, accepted, selection=selection))


def main():
    args = _args()
    if args.command == "prepare-data":
        from rdagent.scenarios.qlib.experiment.csi300_data import prepare_data

        print(json.dumps(prepare_data(args.output_root, args.provider_uri), ensure_ascii=False, indent=2))
    elif args.command == "run":
        from filelock import FileLock

        if not (args.output_root / "data_summary.json").is_file():
            raise FileNotFoundError("Run prepare-data before the four experiment conditions")
        with FileLock(str(args.output_root / ".csi300-data.lock"), timeout=0):
            _run(args)
    else:
        # Evaluate under the same Qlib installation as the search runner.
        qlib_env = os.environ.get("CONDA_ENV_NAME", "rdagent4qlib")
        if os.environ.get("CONDA_DEFAULT_ENV") != qlib_env:
            subprocess.run(
                ["conda", "run", "--no-capture-output", "-n", qlib_env, "python", str(Path(__file__).resolve()), *sys.argv[1:]],
                check=True,
            )
            return
        from rdagent.scenarios.qlib.experiment.csi300_data import prepare_final_data
        from rdagent.scenarios.qlib.experiment.csi300_eval import evaluate_frozen

        for group in GROUPS:
            if not (args.output_root / "frozen" / group / "manifest.json").is_file():
                raise FileNotFoundError(f"Freeze {group} before accessing final data")
        prepare_final_data(args.output_root, args.provider_uri)
        print(evaluate_frozen(args.output_root, args.provider_uri))


if __name__ == "__main__":
    main()
