"""Small manufactured panels only. No Qlib training, remote provider, or LLM calls."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from rdagent.scenarios.qlib.experiment import csi300_eval as ev


def _candidate(tmp_path, *, predictor=False, factor=False):
    (tmp_path / "data_summary.json").write_text('{"research_panel_sha256": "synthetic"}')
    workspace = SimpleNamespace(workspace_path=tmp_path, file_dict={"config.yaml": "seed: {{ csi300_seed }}\n"})
    experiment = SimpleNamespace(
        result=pd.Series({"IC": 0.1}), base_features={"base": "$close"},
        joint_config_name="config.yaml", joint_run_env={"batch_size": "32"},
        joint_model_task=None, joint_feature_columns=[], joint_factor_sources={},
        experiment_workspace=workspace,
    )
    if factor:
        idx = pd.MultiIndex.from_product(
            [pd.to_datetime(["2016-01-04", "2016-01-05"]), ["SH600000"]], names=["datetime", "instrument"]
        )
        df = pd.DataFrame({"value": [1.0, 2.0]}, index=idx)
        df.columns = pd.MultiIndex.from_product([["feature"], df.columns])
        df.to_parquet(tmp_path / "combined_factors_df.parquet")
        experiment.joint_feature_columns = ["value"]
        experiment.joint_factor_sources = {"value": "# actual successful implementation"}
    if predictor:
        workspace.file_dict["model.py"] = "# actual successful predictor"
        experiment.joint_model_task = SimpleNamespace(name="Test network", model_type="Tabular")
    return experiment


def test_freeze_selected_combination_and_detect_changed_sources(tmp_path):
    candidate = _candidate(tmp_path, predictor=True, factor=True)
    manifest_path = ev.freeze_candidate(tmp_path, "joint", candidate, selection={"selected_loop": 3})
    manifest = ev._load_bundle(manifest_path.parent)
    assert manifest["feature_columns"] == ["value"]
    assert manifest["base_features"] == [["base", "$close"]]
    assert manifest["model_name"] == "Test network"
    assert manifest["validation_env"]["batch_size"] == "32"
    assert (manifest_path.parent / manifest["factor_sources"]["value"]).read_text() == candidate.joint_factor_sources["value"]
    ev.freeze_candidate(tmp_path, "joint", candidate, selection={"selected_loop": 3})
    (manifest_path.parent / "model.py").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        ev._load_bundle(manifest_path.parent)


def _write_synthetic_report(path, group):
    path.mkdir()
    days = pd.date_range("2017-01-03", periods=3)
    pd.DataFrame({
        "return": [-0.05, 0.11, 0.01], "bench": [0.02, 0.01, 0.0],
        "cost": [0.01, 0.01, 0.01], "turnover": [0.1, 0.2, 0.3],
    }, index=days).to_parquet(path / "daily_portfolio.parquet")
    pd.DataFrame({"IC": [0.1, 0.2, 0.3], "Rank IC": [0.2, 0.3, 0.1]}, index=days).to_parquet(
        path / "daily_signal.parquet"
    )
    metrics = dict.fromkeys(["IC", "ICIR", "Rank IC", "Rank ICIR"], 0.2)
    metrics.update({ev.EXCESS + k: v for k, v in [
        ("annualized_return", 0.1), ("information_ratio", 0.3), ("max_drawdown", -0.06)
    ]})
    pd.Series(metrics).to_csv(path / "qlib_metrics.csv", header=["value"])
    (path / "timing.json").write_text(json.dumps({"train_and_backtest_seconds": 0.1}))
    return {"base_features": [["base", "$close"]], "feature_columns": [], "model_name": group,
            "selection": {"elapsed_seconds": 8, "valid_loops": 2}}


def test_curves_count_fees_once_and_use_same_benchmark(tmp_path):
    manifests = {g: _write_synthetic_report(tmp_path / g, g) for g in ev.GROUPS}
    dates = {"test_start": "2017-01-03", "test_end": "2017-01-05"}
    ev._write_comparison(tmp_path, manifests, dates)
    metrics = pd.read_csv(tmp_path / "metrics.csv").set_index("group")
    assert metrics.index.tolist() == list(ev.GROUPS)
    assert metrics.loc["joint", "net_portfolio_mdd"] == pytest.approx(-0.06)
    assert metrics.loc["factor", "valid_loops"] == 2
    curves = pd.read_csv(tmp_path / "curves.csv")
    last = curves[curves.group == "baseline"].iloc[-1]
    assert last.net_nav == pytest.approx(0.94 * 1.10)
    assert last.relative_nav == pytest.approx(last.net_nav / (1.02 * 1.01))
    assert (tmp_path / "curves.png").stat().st_size > 0
    report = pd.read_parquet(tmp_path / "joint" / "daily_portfolio.parquet")
    report.iloc[0, report.columns.get_loc("bench")] = 0.5
    report.to_parquet(tmp_path / "joint" / "daily_portfolio.parquet")
    with pytest.raises(AssertionError):
        ev._write_comparison(tmp_path, manifests, dates)


def test_replay_rejects_validation_values_revised_using_holdout(tmp_path, monkeypatch):
    candidate = _candidate(tmp_path, factor=True)
    path = ev.freeze_candidate(tmp_path, "factor", candidate)
    manifest = ev._load_bundle(path.parent)
    work = tmp_path / "holdout"
    work.mkdir()
    reference = pd.read_parquet(path.parent / ev.REFERENCE_FILE)
    extra = reference.iloc[[0]].copy()
    extra.index = pd.MultiIndex.from_tuples([(pd.Timestamp("2017-01-03"), "SH600000")], names=reference.index.names)
    replay = pd.concat([reference, extra])
    # The test supplies the output of a factor script directly, so it also runs without PyTables.
    monkeypatch.setattr(ev.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd, "read_hdf", lambda *args, **kwargs: replay)
    ev._recompute_features(path.parent, manifest, tmp_path / "unused.h5", work)
    assert pd.read_parquet(work / "combined_factors_df.parquet")["feature"].equals(replay)
    replay.iloc[0, 0] += 5
    with pytest.raises(AssertionError):
        ev._recompute_features(path.parent, manifest, tmp_path / "unused.h5", work)


def test_replay_rejects_lookahead_that_backfills_a_missing_research_row(tmp_path):
    candidate = _candidate(tmp_path, factor=True)
    days = pd.to_datetime(["2016-12-29", "2016-12-30", "2017-01-03"])
    index = pd.MultiIndex.from_product([days, ["SH600000"]], names=["datetime", "instrument"])
    raw = pd.DataFrame({"$close": [10.0, 11.0, 12.0]}, index=index)
    daily_pv = tmp_path / "daily_pv.h5"
    raw.to_hdf(daily_pv, key="data")
    reference = raw.iloc[:2].groupby(level="instrument")["$close"].shift(-1).dropna().to_frame("value")
    reference.columns = pd.MultiIndex.from_product([["feature"], reference.columns])
    reference.to_parquet(tmp_path / "combined_factors_df.parquet")
    candidate.joint_factor_sources["value"] = (
        "import pandas as pd\n"
        "raw = pd.read_hdf('daily_pv.h5', key='data')\n"
        "value = raw.groupby(level='instrument')['$close'].shift(-1).dropna().to_frame('value')\n"
        "value.to_hdf('result.h5', key='data')\n"
    )
    path = ev.freeze_candidate(tmp_path, "factor", candidate)
    work = tmp_path / "holdout"
    work.mkdir()
    with pytest.raises(ValueError, match="changed research-period panel rows"):
        ev._recompute_features(path.parent, ev._load_bundle(path.parent), daily_pv, work)


def test_final_replay_resumes_only_finished_groups_with_matching_inputs(tmp_path, monkeypatch):
    from rdagent.scenarios.qlib.experiment import csi300_protocol

    provider = tmp_path / "provider"
    candidate = _candidate(tmp_path)
    research_dates = {"test_start": "2016-01-04", "test_end": "2016-12-28"}
    protocol = {"dates": research_dates, "research_panel_sha256": "synthetic", "seed": ev.SEED, "threads": ev.THREADS}
    candidate.joint_run_env.update(research_dates)
    for group in ev.GROUPS:
        ev.freeze_candidate(tmp_path, group, candidate, selection={"protocol": protocol})
    raw = {"provider": str(provider), "research_panel_sha256": "synthetic", "panel_sha256": "complete-raw"}
    (tmp_path / "final_data_summary.json").write_text(json.dumps(raw))
    final_dates = {"test_start": "2017-01-03", "test_end": "2017-01-05"}
    monkeypatch.setattr(csi300_protocol, "segment_dates", lambda provider, final=False: final_dates if final else research_dates)
    calls = []
    failed = False

    def fake_group(root, group, work, manifest, provider_path, dates):
        nonlocal failed
        calls.append(group)
        if group == "model" and not failed:
            failed = True
            raise RuntimeError("simulated interrupted fit")
        # Only produce synthetic daily observations. The Qlib worker never starts.
        nested = work / "synthetic"
        _write_synthetic_report(nested, group)
        for item in nested.iterdir():
            item.replace(work / item.name)
        nested.rmdir()

    monkeypatch.setattr(ev, "_run_group", fake_group)
    with pytest.raises(RuntimeError, match="model evaluation failed"):
        ev.evaluate_frozen(tmp_path, provider)
    assert not (tmp_path / "evaluation" / "metrics.csv").exists()
    dest = ev.evaluate_frozen(tmp_path, provider)
    assert calls == ["baseline", "factor", "model", "model", "joint"]
    assert ev.evaluate_frozen(tmp_path, provider) == dest
    raw["panel_sha256"] = "different-raw"
    (tmp_path / "final_data_summary.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Inputs changed"):
        ev.evaluate_frozen(tmp_path, provider)
    model_manifest = tmp_path / "frozen" / "model" / "manifest.json"
    changed = json.loads(model_manifest.read_text())
    changed["selection"]["protocol"]["dates"]["test_end"] = "2016-12-30"
    model_manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="model selection uses a different research protocol"):
        ev.evaluate_frozen(tmp_path, provider)


@pytest.mark.parametrize("template", [
    "factor_template/conf_baseline.yaml",
    "factor_template/conf_combined_factors.yaml",
    "factor_template/conf_combined_factors_sota_model.yaml",
    "model_template/conf_baseline_factors_model.yaml",
    "model_template/conf_sota_factors_model.yaml",
])
def test_final_worker_uses_frozen_template_and_new_split(tmp_path, monkeypatch, template):
    from pathlib import Path

    candidate = _candidate(tmp_path)
    candidate.experiment_workspace.file_dict["config.yaml"] = (Path(ev.__file__).parent / template).read_text()
    candidate.joint_run_env = dict(
        feature_expressions="['$close']", feature_names="['base']", n_epochs="2", lr="0.001",
        early_stop="1", batch_size="4", weight_decay="1e-05", num_features="1",
        dataset_cls="DatasetH", test_start="2016-01-01", test_end="2016-12-31",
    )
    path = ev.freeze_candidate(tmp_path, "baseline", candidate)
    manifest = ev._load_bundle(path.parent)
    work = tmp_path / "test-workspace"
    work.mkdir()
    dates = {
        "train_start": "2008-01-02", "train_end": "2014-12-29",
        "valid_start": "2015-01-05", "valid_end": "2015-12-29",
        "test_start": "2017-01-03", "test_end": "2020-07-29",
    }
    monkeypatch.setattr(ev.subprocess, "run", lambda *a, **kw: None)
    provider = tmp_path / "provider"
    ev._run_group(tmp_path, "baseline", work, manifest, provider, dates)
    cfg = ev._load_strategy(work / "strategy.yaml")
    assert cfg["qlib_init"]["provider_uri"] == str(provider)
    assert str(cfg["task"]["dataset"]["kwargs"]["segments"]["test"][0]) == dates["test_start"]
    assert str(cfg["port_analysis_config"]["backtest"]["end_time"]) == dates["test_end"]
    assert cfg["port_analysis_config"]["strategy"]["kwargs"]["topk"] == 50
    assert cfg["task"]["model"]["kwargs"]["seed"] == 42
    if cfg["task"]["model"]["class"] == "GeneralPTNN":
        assert cfg["task"]["model"]["kwargs"]["weight_decay"] == 1e-5
    assert "infer_processors" in cfg["data_handler_config"]
