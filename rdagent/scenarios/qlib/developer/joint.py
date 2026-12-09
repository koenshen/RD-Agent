"""Evaluate one change to a portfolio of factors and a prediction model."""

import numpy as np
import pandas as pd

from rdagent.components.runner import CachedRunner
from rdagent.core.exception import FactorEmptyError, ModelEmptyError
from rdagent.scenarios.qlib.developer.utils import process_factor_data
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment


FACTOR_FILE = "combined_factors_df.parquet"


def _saved_features(exp) -> pd.DataFrame:
    if not exp.joint_feature_columns:
        return pd.DataFrame()
    path = exp.experiment_workspace.workspace_path / FACTOR_FILE
    features = pd.read_parquet(path)["feature"]
    if list(features.columns) != exp.joint_feature_columns:
        raise FactorEmptyError(f"Saved feature columns do not match the evaluated combination in {path}")
    return features


def _model_env(task, feature_count: int) -> dict[str, str]:
    if task.model_type not in {"TimeSeries", "Tabular"}:
        raise ModelEmptyError(f"Unsupported Qlib model type: {task.model_type!r}")
    parameters = task.training_hyperparameters or {}
    defaults = {"n_epochs": 100, "lr": 0.0002, "early_stop": 10, "batch_size": 256, "weight_decay": 0.0001}
    env = {key: str(parameters.get(key, value)) for key, value in defaults.items()}
    env.update(num_features=str(feature_count), dataset_cls="DatasetH")
    if task.model_type == "TimeSeries":
        env.update(dataset_cls="TSDatasetH", step_len="20", num_timesteps="20")
    return env


class JointQuantEvaluation:
    """Shared baseline and candidate evaluation, kept outside LoopMeta's workflow steps."""

    def ensure_baseline(self, validation_result: pd.Series | None = None) -> QlibFactorExperiment:
        """Evaluate the initial portfolio, or reuse its separately measured validation metrics."""
        baseline = getattr(self.trace, "baseline", None)
        if baseline is None:
            baseline = QlibFactorExperiment(sub_tasks=[])
            baseline.base_features = dict(self.plan["features"])
            baseline.base_feature_codes = dict(self.plan["feature_codes"])
            evaluate_combination(baseline, self.quant_settings, validation_result=validation_result)
            self.trace.baseline = baseline
        return baseline


def qlib_cache_key(runner, exp):
    # Task descriptions alone do not identify both arms of a measured portfolio.
    if hasattr(exp, "joint_settings"):
        return None
    return CachedRunner.get_cache_key(runner, exp)


def evaluate_combination(exp, settings, incumbent=None, *, deduplicate=None, validation_result: pd.Series | None = None):
    date_fields = ("train_start", "train_end", "valid_start", "valid_end", "test_start", "test_end")
    env = {key: str(getattr(settings, key)) for key in date_fields if getattr(settings, key) is not None}
    env.update(
        PYTHONPATH="./",
        feature_names=str(list(exp.base_features)),
        feature_expressions=str(list(exp.base_features.values())),
    )
    model_task = None
    sources = {}
    features = pd.DataFrame()
    if incumbent is not None:
        features = _saved_features(incumbent)
        sources = dict(incumbent.joint_factor_sources)
        model_task = incumbent.joint_model_task

    if incumbent is None:
        if exp.base_feature_codes:
            features = process_factor_data(exp, column_sources=sources)
    elif isinstance(exp, QlibFactorExperiment):
        new_sources = {}
        additions = process_factor_data(exp, column_sources=new_sources, include_base=False)
        additions = additions.loc[:, ~additions.columns.isin([*sources, *exp.base_features])]
        if len(additions.columns) and not features.empty:
            # Feature selection sees only the training period. Preserve the full
            # time series of retained columns for validation and frozen replay.
            train = slice(settings.train_start, settings.train_end)
            keep = deduplicate(
                features.sort_index().loc[train], additions.sort_index().loc[train]
            ).columns
            additions = additions.loc[:, keep]
        if additions.empty:
            raise FactorEmptyError("No distinct, executable factor was added to the accepted portfolio.")
        features = pd.concat([features, additions], axis=1) if not features.empty else additions
        sources.update({column: new_sources[column] for column in additions.columns})
    else:
        if not exp.sub_tasks or not exp.sub_workspace_list or exp.sub_workspace_list[0] is None:
            raise ModelEmptyError("Model candidate has no executable implementation.")
        model_task = exp.sub_tasks[0]

    extra_columns = list(features.columns)
    if features.columns.intersection(list(exp.base_features)).size:
        raise FactorEmptyError("Additional factors overlap the expression-based feature names.")
    if not features.empty:
        features = features.sort_index().copy()
        features.columns = pd.MultiIndex.from_product([["feature"], features.columns])
        features.to_parquet(exp.experiment_workspace.workspace_path / FACTOR_FILE, engine="pyarrow")

    if model_task is None:
        config = "conf_baseline.yaml" if features.empty else "conf_combined_factors.yaml"
    else:
        if isinstance(exp, QlibFactorExperiment):
            model_code = incumbent.experiment_workspace.file_dict["model.py"]
            config = "conf_combined_factors_sota_model.yaml"
        else:
            model_code = exp.sub_workspace_list[0].file_dict.get("model.py")
            config = "conf_baseline_factors_model.yaml" if features.empty else "conf_sota_factors_model.yaml"
        if not model_code:
            raise ModelEmptyError("Model candidate has no model.py.")
        exp.experiment_workspace.inject_files(**{"model.py": model_code})
        env.update(_model_env(model_task, len(exp.base_features) + features.shape[1]))

    if validation_result is None:
        exp.result, exp.stdout = exp.experiment_workspace.execute(qlib_config_name=config, run_env=env)
    else:
        exp.result, exp.stdout = validation_result.copy(), ""
    required = ["IC", "1day.excess_return_with_cost.annualized_return", "1day.excess_return_with_cost.max_drawdown"]
    if exp.result is None or not np.isfinite(exp.result.reindex(required).astype(float)).all():
        error = FactorEmptyError if isinstance(exp, QlibFactorExperiment) else ModelEmptyError
        raise error(f"Qlib did not return finite validation metrics for {config}: {exp.stdout}")
    exp.joint_feature_columns = extra_columns
    exp.joint_factor_sources = {column: sources[column] for column in extra_columns}
    exp.joint_model_task = model_task
    exp.joint_config_name = config
    exp.joint_run_env = env
    return exp
