# Automated Quantitative Research on CSI 300 Constituents: Joint Optimization of Factors and Return Predictors with a Large Language Model Agent

**Financial Technology Group 26, Fudan University**

[English report](nips-template/course_report.pdf) · [中文报告](nips-template/course_report_zh.pdf) · [English presentation slides](nips-template/presentations/CSI300-Group26.pptx) · [Run the study](#run-the-study)

## Abstract

Can a research agent improve stock selection by revising both its input factors and its return predictor? We ran the same agent twice on historical CSI 300 constituents, using Qwen3.8-27B or GLM-5.3-Flash as its underlying language model. In each run, we compared a fixed baseline with factor-only, model-only and joint search. Over 869 independent test days, joint search gave the best stock ranking with either backend. Mean daily Rank IC, the correlation between predicted and realized stock ranks, reached **0.0389 with Qwen** and **0.0499 with GLM**, compared with **0.0299** for the baseline. The GLM joint strategy also delivered the highest after-cost compound annual return (**21.37%**). In the Qwen run, model-only search earned the most (**14.68%**).

## How the agent conducts research

The LLM proposes a change, writes Python and reviews backtest evidence. **Stock scores come from a separate predictor** that Qlib fits to historical data. All four conditions start with the same 20 price–volume factors (Alpha20) and the same LightGBM predictor.

| Condition | What the agent can change |
| --- | --- |
| Fixed baseline | Keep Alpha20 and LightGBM fixed. This run uses no LLM. |
| Factor only | Add factors and refit LightGBM on the expanded input. |
| Model only | Design a predictor using the original 20 factors. |
| Joint | Change one component per round and inherit the other from the last accepted strategy. |

![Joint search workflow. A factor proposal inherits the predictor, and a predictor proposal inherits the ordered factors. Co-STEER implements the change, Qlib evaluates it, and the agent accepts or rejects it against its parent.](docs/images/csi300-workflow.png)

1. **Propose and implement.** Joint search opens with a factor proposal. In later rounds a two-arm linear Thompson sampler chooses which component to change. The agent sees prior hypotheses and feedback. Co-STEER uses BGE-M3 to retrieve coding experience and tests generated code on a 100-stock sample from the training period.
2. **Compare with the parent.** Qlib fits the candidate and runs the 2016 feedback backtest. The LLM reviews the feature columns and model actually scored. It prioritizes annualized after-cost excess return and weighs two other measures, the information coefficient (IC) and maximum drawdown of excess returns. Acceptance makes the candidate the parent for later rounds. Rejection keeps the previous parent.
3. **Freeze and replay.** Each condition saves its ordered factor definitions, predictor source and training settings. Before the independent test, the evaluator recomputes the factors with the extended market history and checks that earlier rows, missing values and feature values agree. It then refits the frozen predictor using the original training and early-stopping periods.

**What passed between rounds?** With Qwen, rounds 0 and 1 added seven columns. Round 2 trained a GRU on all 27 inputs. Round 3 reused that GRU’s source and training settings, added an overnight-gap factor and refitted the weights for 28 inputs. With GLM, round 0 added five factors. Round 1 tried five more and improved Rank IC, but annualized after-cost excess return fell from 12.42% to 11.80%. The agent rejected that proposal. Round 2 inherited round 0’s **25 inputs** and trained the attention-based GRU that became the final predictor.

## Data and evaluation

The universe follows CSI 300 membership on each historical date. The agent sees adjusted open, high, low and close prices, volume and the price adjustment factor. For a signal formed at the close of day _t_, the target is the return from the close at _t + 1_ to the close at _t + 2_. The last two signal dates of each window are dropped so that its labels stay inside that window.

| Stage | Eligible signal dates | Use |
| --- | --- | --- |
| Training | 2008-01-02 to 2014-12-29 | Fit predictors and preprocessing. Data from 2007 warm up rolling factors. |
| Early stopping | 2015-01-05 to 2015-12-29 | Choose the training iteration. |
| Research feedback | 2016-01-04 to 2016-12-28 | Compare candidates and decide which to retain. |
| Independent holdout | 2017-01-03 to 2020-07-29 | Evaluate all eight frozen configurations under the same trading rules. |

Each search has a two-hour budget, 20 CPU threads, seed 42 and one concurrent LLM call per group. The scheduler checks the time between workflow steps. Both runs use Qlib’s TopkDropout rule with a target of 50 holdings and a dropout parameter of five per rebalance. Trades execute at closing prices. Buy and sell fees are 0.05% and 0.15%, with a CNY 5 minimum and a 9.5% price-limit threshold.

## Independent test results

The two baseline runs had identical daily after-cost returns and net asset values, so the table shows the common baseline once. IC and Rank IC are mean daily cross-sectional Pearson and Spearman correlations. Net CAGR and maximum drawdown refer to the portfolio after costs. Annualized excess return is Qlib’s after-cost return measure relative to the CSI 300. The test contains 869 portfolio dates and 866 days with a defined Rank IC.

| LLM backend | Condition | Inputs | IC | Rank IC | Net CAGR | Annualized excess | Max. drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | Baseline | 20 | 0.0299 | 0.0299 | 13.33% | 3.03% | −35.98% |
| Qwen | Factor only | 22 | 0.0332 | 0.0350 | 13.89% | 3.53% | −32.84% |
| Qwen | Model only | 20 | 0.0423 | 0.0367 | 14.68% | 4.04% | −31.31% |
| Qwen | Joint | 28 | 0.0357 | 0.0389 | 14.29% | 3.91% | −32.92% |
| GLM | Factor only | 24 | 0.0345 | 0.0371 | 13.58% | 3.22% | −34.60% |
| GLM | Model only | 20 | 0.0323 | 0.0291 | 10.91% | 0.96% | −34.31% |
| GLM | Joint | 25 | **0.0434** | **0.0499** | **21.37%** | **9.24%** | **−26.82%** |

The original holdout exports are available below. In the daily CSVs, `net_return` is the portfolio’s daily return after trading costs, `net_nav` is its cumulative net asset value starting from one unit of wealth, and `benchmark_return` is the daily CSI 300 return.

| LLM backend | Four-group metrics | Daily returns and NAV | Return curves | Completion record |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B | [metrics.csv](results/qwen/metrics.csv) | [curves.csv](results/qwen/curves.csv) | [curves.png](results/qwen/curves.png) | [complete.json](results/qwen/complete.json) |
| GLM-5.3-Flash | [metrics.csv](results/glm/metrics.csv) | [curves.csv](results/glm/curves.csv) | [curves.png](results/glm/curves.png) | [complete.json](results/glm/complete.json) |

![After-cost portfolio net asset value over the independent test. The upper panel shows the Qwen run and the lower panel shows the GLM run. Both use the same dates, scale, fixed baseline and CSI 300 benchmark.](docs/images/csi300-holdout-nav.png)

Starting from one unit of wealth, the joint portfolios finished at **1.5851 with Qwen** and **1.9502 with GLM**, versus **1.5395** for the baseline and **1.4136** for the index. In the Qwen run, joint search ranked stocks most accurately, yet model-only search earned more. Rank IC covers all eligible stocks, while portfolio growth depends on the returns of the stocks actually held and the cost of trading them. These results describe one search per backend and condition on one holdout window.

## Run the study

### 1. Install the controller and the Qlib worker

Run these Bash commands on Linux with Git, Conda and a C/C++ build toolchain. The controller runs the agent and calls the model APIs. The separate `rdagent4qlib` environment fits and backtests the stock predictors on CPU. Run the remaining commands from the repository root.

```bash
git clone https://github.com/koenshen/RD-Agent.git
cd RD-Agent

conda create -y -n rdagent python=3.11 pip
conda run -n rdagent python -m pip install -c constraints/3.11.txt -e . \
  'litellm==1.108.1' 'langchain==1.4.9' 'langchain-community==0.4.2' \
  'numpy==2.2.6' 'pandas==2.3.3' 'pyarrow==26.0.1' 'tables==3.11.1'

conda create -y -n rdagent4qlib python=3.10 pip
conda run -n rdagent4qlib python -m pip install cython
conda run -n rdagent4qlib python -m pip install \
  'git+https://github.com/microsoft/qlib.git@2fb9380b342556ddb50a4b24e4fe8655d548b2b8' \
  'mlflow==2.22.5' 'lightgbm==4.7.0' 'numpy==2.2.6' 'pandas==2.3.3' \
  'pyarrow==19.0.1' 'tables==3.10.1' 'Jinja2==3.1.6' 'ruamel.yaml==0.19.1' \
  matplotlib filelock catboost xgboost
conda run -n rdagent4qlib python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rdagent
```

### 2. Prepare a daily Chinese equity provider

Set `PROVIDER` to your local Qlib binary data directory. It must cover the 2007 warm-up through **2020-07-31**, including historical membership (`instruments/csi300.txt`), the daily trading calendar, per-stock price, volume, adjustment and price-change fields, and the `SH000300` benchmark. To populate a fresh directory, use the data downloader in the pinned Qlib environment.

```bash
export PROVIDER="$HOME/.qlib/qlib_data/cn_data"
conda run --no-capture-output -n rdagent4qlib python -m qlib.cli.data qlib_data \
  --target_dir "$PROVIDER" --region cn --interval 1d --version v2 \
  --exists_skip True --delete_old False
```

If you already have a provider, set `PROVIDER` and use it directly. The paper’s research panel contains 715,522 constituent-day rows across 574 historical identifiers. [Qlib data releases](https://github.com/SunsetWolf/qlib_dataset/releases/tag/v2)

<details>
<summary>Check whether your data snapshot matches the report</summary>

The study used `qlib_data_cn_1d_latest.zip` with archive SHA-256 `8a323fec32e1bd0c1662c1fc753ad033f190523e450936e63c9509796ea32e41`. The exporter also fingerprints the panel contents. Compare the research fingerprint after `prepare-data` and the extended-panel fingerprint after `evaluate`.

| File | Field | SHA-256 in the reported runs |
| --- | --- | --- |
| `data_summary.json` | `research_panel_sha256` | `f307dd92cda6f3171010ae2b69db3765f6ea304cbfeec53dea26e5e3e042f8e8` |
| `final_data_summary.json` | `panel_sha256` | `e6f54ffaebc99ec46b44e2e98920bab2b9b025eb9414d00f666197d8176b44a0` |

</details>

### 3. Configure the two model services

Create two local files in the repository root, `.env.qwen` and `.env.glm`. Both use the six shell-compatible assignments below. In `.env.glm`, set `LLM_MODEL_NAME='zai-org/GLM-5.3-Flash'` and use that service’s chat endpoint and key. In both files, set the embedding service to BGE-M3. The example hosts and keys are placeholders. These files are covered by the repository’s `.env*` ignore rule.

```bash
LLM_BASE_URL='https://your-chat-provider.example/v1'
LLM_API_KEY='your-chat-key'
LLM_MODEL_NAME='Qwen3.8-27B'
EMBEDDING_BASE_URL='https://your-embedding-provider.example/v1/embeddings'
EMBEDDING_API_KEY='your-embedding-key'
EMBEDDING_MODEL='BAAI/bge-m3'
```

### 4. Search and backtest each backend

The following function gives each backend its own output directory and journal. `prepare-data` exports the research panel and the training-only debug sample. The supervisor then runs the baseline first, the factor and model searches in parallel, and the joint search last. Once all four groups have frozen a strategy, `evaluate` prepares the holdout panel and runs the independent backtest without LLM calls.

```bash
run_backend() (
  set -eu
  backend="$1"
  set -a
  source "./.env.$backend"
  set +a
  out="$PWD/git_ignore_folder/$backend"
  journal="$PWD/csi300_study_$backend.txt"

  python scripts/csi300.py prepare-data --provider-uri "$PROVIDER" --output-root "$out"
  python scripts/csi300_study.py start --provider-uri "$PROVIDER" --output-root "$out" --log "$journal"
  conda run --no-capture-output -n rdagent4qlib python scripts/csi300.py evaluate \
    --provider-uri "$PROVIDER" --output-root "$out"
)

run_backend qwen
run_backend glm
```

Use a fresh output directory and journal for a new search. To continue an interrupted search, load the same backend settings and resume its existing journal. If only the holdout was interrupted, rerun `evaluate` against the same output root. The evaluator verifies the input fingerprints and skips groups with a completion marker.

```bash
# Example for the GLM run
set -a
source ./.env.glm
set +a
python scripts/csi300_study.py resume --log "$PWD/csi300_study_glm.txt"
conda run --no-capture-output -n rdagent4qlib python scripts/csi300.py evaluate \
  --provider-uri "$PROVIDER" --output-root "$PWD/git_ignore_folder/glm"
```

### Where to find the results

Paths below are relative to the output root for the chosen backend.

| Path | Contents |
| --- | --- |
| `data_summary.json` | Research data coverage and fingerprint |
| `csi300_runs/<group>/run-*/rounds.json` | Round history, parent rounds, actual input columns, available scores and acceptance decisions |
| `frozen/<group>/` | Selected strategy manifest, configuration and applicable factor or predictor source |
| `evaluation/metrics.csv` | Four-group holdout comparison |
| `evaluation/curves.csv`, `evaluation/curves.png` | Daily portfolio and benchmark series, and the corresponding plot |
| `evaluation/complete.json` | Completion record for all four holdout evaluations |

The command-line entry points are [the data and evaluation CLI](scripts/csi300.py) and [the study supervisor](scripts/csi300_study.py). The implementation of [factor and predictor inheritance](rdagent/scenarios/qlib/developer/joint.py) and the [review logic](rdagent/scenarios/qlib/developer/feedback.py) show how a scored candidate becomes the next parent.

## Reference

Yuante Li, Xu Yang, Xiao Yang, Minrui Xu, Xisen Wang, Weiqing Liu, and Jiang Bian (2025). *R&D-Agent-Quant: A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization*. [arXiv:2505.15155](https://arxiv.org/abs/2505.15155), version 2.
