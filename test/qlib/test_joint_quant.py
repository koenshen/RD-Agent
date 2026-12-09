"""The quant loop's handoff, using synthetic factors and an in-process scoring stub."""

import asyncio
import json
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from rdagent.app.qlib_rd_loop.quant import QuantRDLoop
from rdagent.components.coder.factor_coder.factor import FactorTask
from rdagent.components.coder.model_coder.model import ModelTask
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.exception import FactorEmptyError
from rdagent.scenarios.qlib.developer import joint
from rdagent.scenarios.qlib.developer.factor_runner import QlibFactorRunner
from rdagent.scenarios.qlib.developer.feedback import QlibFactorExperiment2Feedback, QlibModelExperiment2Feedback
from rdagent.scenarios.qlib.developer.model_runner import QlibModelRunner
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rdagent.scenarios.qlib.experiment.model_experiment import QlibModelExperiment
from rdagent.scenarios.qlib.experiment.workspace import QlibFBWorkspace
from rdagent.scenarios.qlib.proposal.bandit import extract_metrics_from_experiment
from rdagent.scenarios.qlib.proposal.quant_proposal import QlibQuantHypothesisGen, QuantTrace
from rdagent.utils.qlib import ALPHA20


SYNTHETIC_MODEL = """import numpy as np

class model_cls:
    def __init__(self, num_features, num_timesteps):
        self.input_shape = (num_timesteps, num_features)
        self.weights = np.zeros(num_features)
        self.weights[20] = 2.0

    def __call__(self, inputs):
        assert inputs.shape[1:] == self.input_shape
        return inputs[:, -1, :] @ self.weights
"""


@pytest.mark.parametrize("selected,returned", [("factor", "model"), ("model", "factor")])
def test_fixed_research_arm_controls_action(selected, returned):
    generator = QlibQuantHypothesisGen(scen=None)
    trace = QuantTrace(scen=None)
    trace.fixed_action = selected
    generator.prepare_context(trace)
    assert generator.convert_response(json.dumps({"action": returned})).action == selected


def test_factor_model_factor_and_rejection(monkeypatch, tmp_path):
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path)
    monkeypatch.setattr("rdagent.app.qlib_rd_loop.quant.logger", Mock())
    loop = object.__new__(QuantRDLoop)
    loop.trace = QuantTrace(scen=None)
    loop.plan = {"features": dict(ALPHA20), "feature_codes": {}}
    loop.quant_settings = SimpleNamespace(
        train_start="2010-01-01", train_end="2012-12-31", valid_start="2013-01-01",
        valid_end="2013-12-31", test_start="2014-01-01", test_end="2014-12-31",
    )
    loop.factor_runner = QlibFactorRunner(scen=None)
    loop.model_runner = QlibModelRunner(scen=None)
    loop.factor_summarizer = QlibFactorExperiment2Feedback(scen=None)
    loop.model_summarizer = QlibModelExperiment2Feedback(scen=None)
    loop.get_unfinished_loop_cnt = lambda index: 0
    returns = "1day.excess_return_with_cost.annualized_return"
    metrics = pd.Series({"IC": 0.02, returns: 0.1, "1day.excess_return_with_cost.max_drawdown": -0.2}, name="0")
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2011-01-03", "2014-03-01"]), ["A", "B", "C"]], names=["datetime", "instrument"]
    )
    a_values = [1, 2, 3, 4, 5, 6]
    b_values = [2, 1, 3, 6, 4, 5]
    next_scores = iter([0.12, 0.14, 0.09])

    def score(workspace, qlib_config_name, run_env):
        assert run_env["feature_names"] == str(list(ALPHA20))
        scored = metrics.copy()
        scored[returns] = next(next_scores)
        frame = pd.read_parquet(workspace.workspace_path / joint.FACTOR_FILE)["feature"]
        assert frame["a"].tolist() == a_values
        assert frame.index.equals(index)
        if run_env.get("num_features") == "22":
            assert list(frame) == ["a", "b"]
            assert frame["b"].tolist() == b_values
        else:
            assert list(frame) == ["a"]
        if "num_features" in run_env:
            constructor = runpy.run_path(str(workspace.workspace_path / "model.py"))["model_cls"]
            timesteps = int(run_env["num_timesteps"])
            predictor = constructor(int(run_env["num_features"]), timesteps)
            base = np.zeros((len(frame), len(ALPHA20)))
            daily = np.column_stack([base, frame.to_numpy()])
            inputs = np.repeat(daily[:, None, :], timesteps, axis=1)
            np.testing.assert_array_equal(predictor(inputs), np.array(a_values) * 2)
        return scored, "ok"

    monkeypatch.setattr(QlibFBWorkspace, "execute", score)

    def factors(exp, *, column_sources, include_base):
        assert not include_base
        column = exp.sub_tasks[0].name
        if column == "broken":
            raise FactorEmptyError("No executable factor")
        column_sources[column] = f"# code for {column}"
        return pd.DataFrame({column: a_values if column == "a" else b_values}, index=index)

    monkeypatch.setattr(joint, "process_factor_data", factors)

    def select(previous, additions):
        assert previous.index.get_level_values("datetime").max().year == 2011
        return additions

    monkeypatch.setattr(loop.factor_runner, "deduplicate_new_factors", select)
    reviews = iter([(0.12, 0.1, True), (0.14, 0.12, True), (0.09, 0.14, False)])

    def review(*, user_prompt, **kwargs):
        candidate, incumbent, decision = next(reviews)
        assert f"{returns}: candidate={candidate:.6f}, incumbent={incumbent:.6f}" in user_prompt
        return json.dumps({"Decision": decision, "Reasoning": "compared", "Observations": "",
                           "Feedback for Hypothesis": "", "New Hypothesis": ""})

    backend = Mock()
    backend.build_messages_and_create_chat_completion.side_effect = review
    monkeypatch.setattr("rdagent.scenarios.qlib.developer.feedback.APIBackend", lambda: backend)
    assert "ensure_baseline" not in QuantRDLoop.steps
    assert QuantRDLoop.skip_loop_error_stepname == "feedback"
    baseline = loop.ensure_baseline(validation_result=metrics)
    assert baseline is loop.trace.get_accepted_experiment()
    assert len(baseline.base_features) == 20 and baseline.joint_feature_columns == []
    assert baseline.joint_model_task is None

    def run(action, name):
        loop.loop_idx = len(loop.trace.hist)
        incumbent = loop.trace.get_accepted_experiment()
        hypothesis = SimpleNamespace(action=action)
        loop._propose = lambda: hypothesis
        if action == "factor":
            task = FactorTask(name, "synthetic price factor", "x")
            exp = QlibFactorExperiment(sub_tasks=[task], hypothesis=hypothesis)
            loop.factor_hypothesis2experiment = Mock()
            loop.factor_hypothesis2experiment.convert.return_value = exp
            loop.factor_coder = Mock()
            loop.factor_coder.develop.return_value = exp
        else:
            task = ModelTask(
                name=name, description="synthetic predictor", architecture="linear", hyperparameters={},
                model_type="TimeSeries", training_hyperparameters={"batch_size": 32},
            )
            exp = QlibModelExperiment(sub_tasks=[task], hypothesis=hypothesis)
            exp.sub_workspace_list = [SimpleNamespace(file_dict={"model.py": SYNTHETIC_MODEL})]
            loop.model_hypothesis2experiment = Mock()
            loop.model_hypothesis2experiment.convert.return_value = exp
            loop.model_coder = Mock()
            loop.model_coder.develop.return_value = exp
        outputs = {"direct_exp_gen": asyncio.run(loop.direct_exp_gen({})), loop.LOOP_IDX_KEY: loop.loop_idx}
        assert outputs["direct_exp_gen"]["exp_gen"].based_experiments == [incumbent]
        outputs["coding"] = loop.coding(outputs)
        if name == "broken":
            with pytest.raises(FactorEmptyError) as error:
                loop.running(outputs)
            outputs[loop.EXCEPTION_KEY] = error.value
        else:
            outputs["running"] = loop.running(outputs)
        outputs["feedback"] = loop.feedback(outputs)
        loop.record(outputs)
        return exp

    first = run("factor", "a")
    assert first.joint_feature_columns == ["a"]
    model = run("model", "net")
    assert model.joint_config_name == "conf_sota_factors_model.yaml"
    assert model.joint_run_env["num_features"] == "21"
    assert model.joint_run_env["step_len"] == "20"

    second = run("factor", "b")
    assert second.joint_config_name == "conf_combined_factors_sota_model.yaml"
    assert second.joint_model_task is model.sub_tasks[0]
    assert second.experiment_workspace.file_dict["model.py"] == SYNTHETIC_MODEL
    assert second.joint_run_env["num_features"] == "22"
    assert second.joint_run_env["batch_size"] == "32"
    assert second.joint_factor_sources == {"a": "# code for a", "b": "# code for b"}
    assert loop.trace.get_accepted_experiment() is model
    run("factor", "broken")
    assert loop.trace.dag_parent == [loop.trace.NEW_ROOT, (0,), (1,), (1,)]
    assert not loop.trace.hist[-1][1].decision
    assert backend.build_messages_and_create_chat_completion.call_count == 3
    assert loop.trace.get_accepted_experiment() is model
    assert list(joint._saved_features(model)) == ["a"]
    measured = extract_metrics_from_experiment(model)
    assert measured.calmar == pytest.approx(0.7)
    assert np.isfinite(measured.as_vector()).all()
