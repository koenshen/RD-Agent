from datetime import date
from pathlib import Path

import yaml
from jinja2 import Template

from rdagent.scenarios.qlib.experiment.csi300_protocol import segment_dates
from rdagent.utils.qlib import ALPHA20


def test_label_dates_do_not_cross_any_boundary(tmp_path):
    (tmp_path / "calendars").mkdir()
    calendar = [
        "2008-01-02", "2014-12-29", "2014-12-30", "2014-12-31",
        "2015-01-05", "2015-12-29", "2015-12-30", "2015-12-31",
        "2016-01-04", "2016-12-28", "2016-12-29", "2016-12-30",
        "2017-01-03", "2020-07-29", "2020-07-30", "2020-07-31",
    ]
    (tmp_path / "calendars/day.txt").write_text("\n".join(calendar))
    research = segment_dates(tmp_path)
    final = segment_dates(tmp_path, final=True)
    assert research["train_end"] == "2014-12-29"
    assert research["valid_end"] == "2015-12-29"
    assert (research["test_start"], research["test_end"]) == ("2016-01-04", "2016-12-28")
    assert (final["test_start"], final["test_end"]) == ("2017-01-03", "2020-07-29")


def test_course_templates_use_identical_protocol():
    root = Path(__file__).resolve().parents[2] / "rdagent/scenarios/qlib/experiment"
    settings = dict(
        feature_names=list(ALPHA20), feature_expressions=list(ALPHA20.values()), num_features=21,
        csi300_seed=42, csi300_threads=20, csi300_cpu=1, csi300_provider_uri="/test/cn",
        test_start="2016-01-04", test_end="2016-12-28", n_epochs=2, lr=0.001, early_stop=1,
        batch_size=16, weight_decay=0.0,
    )
    configs = [yaml.safe_load(Template(p.read_text()).render(**settings)) for p in root.glob("*_template/conf*.yaml")]
    assert len(configs) == 5
    for cfg in configs:
        handler = cfg["data_handler_config"]
        assert cfg["qlib_init"]["provider_uri"] == "/test/cn"
        assert handler["infer_processors"] == configs[0]["data_handler_config"]["infer_processors"]
        assert handler["learn_processors"] == configs[0]["data_handler_config"]["learn_processors"]
        assert cfg["port_analysis_config"] == configs[0]["port_analysis_config"]
        assert cfg["task"]["dataset"]["kwargs"]["segments"]["test"] == [date(2016, 1, 4), date(2016, 12, 28)]
        model = cfg["task"]["model"]
        assert model["kwargs"]["seed"] == 42
        if model["class"] == "GeneralPTNN":
            assert model["kwargs"]["GPU"] == -1
            assert model["kwargs"]["n_jobs"] == 20
        else:
            assert model["kwargs"]["num_threads"] == 20
