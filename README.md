# 银行信用风险评分卡与违约预测系统

这是一个可本地运行、可复现、适合开源展示的银行风控建模项目。项目以 Kaggle / Give Me Some Credit 数据集为默认数据结构，覆盖从数据校验、探索性分析、WOE/IV 分箱、Logistic Regression 评分卡建模，到批量评分、模型评估、稳定性监控、审批策略分析和 Streamlit 前端页面的完整流程。

如果你暂时没有真实数据，也可以直接使用项目内置的 demo 数据生成逻辑跑通全链路。

## 核心功能

- 数据读取与质量校验：检查字段完整性、缺失率、目标变量是否合法。
- EDA 分析：输出目标变量分布、缺失率、数值特征摘要、变量分箱坏样本率图。
- WOE / IV 特征工程：自动分箱、缺失值处理、WOE 映射、IV 特征筛选。
- 评分卡建模：使用 WOE 特征训练 Logistic Regression，并映射为信用分。
- 模型对比：对比 Raw Logistic、Random Forest、Gradient Boosting、XGBoost、LightGBM。
- 模型评估：输出 AUC、KS、Precision、Recall、F1、Lift、PSI。
- 批量评分：输出每个客户的 PD、score、grade、decision。
- 变量贡献：可输出每个客户每个变量对应的评分贡献明细。
- 稳定性监控：基于 PSI 监控新批次分数、等级和审批决策分布。
- 策略分析：模拟不同审批 cutoff 下的通过率、拒绝率、坏客户拦截率。
- 前端页面：Streamlit 单客户评分页面，支持中英文切换。

## 技术栈

- Python 3.11+，已在 Python 3.13 环境验证
- pandas / numpy：数据处理与数值计算
- scikit-learn：Logistic Regression、Random Forest、Gradient Boosting、模型评估
- matplotlib：图表输出
- joblib：模型持久化
- Streamlit：交互式前端页面
- pytest：自动化测试
- 可选依赖：SHAP、XGBoost、LightGBM、scorecardpy、OptBinning、Kaggle CLI

## 使用的算法与方法

- Binary Classification：预测客户未来是否违约，输出违约概率 `PD`
- Automatic Binning：对连续变量进行分位数分箱，对类别变量做低频合并
- WOE：将分箱映射为适合评分卡建模的风险特征
- IV：衡量变量区分好坏客户的能力，并用于特征筛选
- Logistic Regression Scorecard：主评分卡模型
- Score Mapping：根据 log-odds、PDO、base score、base odds 映射信用分
- KS / AUC / Lift：评估模型排序能力和坏客户捕获能力
- PSI：评估训练样本与新批次样本之间的分布稳定性
- Cutoff Simulation：模拟不同审批分数线的业务效果
- SHAP：可选，用于解释树模型的变量贡献

## 快速开始

创建环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

运行 demo 全流程：

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py --use-demo-data --batch-name demo --skip-contrib
```

运行真实数据全流程：

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset.py --data-path data\raw\give_me_some_credit\cs-training.csv
.\.venv\Scripts\python.exe scripts\run_project.py --data-path data\raw\give_me_some_credit\cs-training.csv --require-real-data --batch-name gmsc_real --skip-contrib
```

启动前端页面：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

运行测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 数据放置位置

默认真实数据路径：

```text
data/raw/give_me_some_credit/cs-training.csv
```

项目默认字段结构来自 Give Me Some Credit：

- `SeriousDlqin2yrs`：目标变量，1 表示未来两年发生财务困境
- `RevolvingUtilizationOfUnsecuredLines`
- `age`
- `NumberOfTime30-59DaysPastDueNotWorse`
- `DebtRatio`
- `MonthlyIncome`
- `NumberOfOpenCreditLinesAndLoans`
- `NumberOfTimes90DaysLate`
- `NumberRealEstateLoansOrLines`
- `NumberOfTime60-89DaysPastDueNotWorse`
- `NumberOfDependents`

如果你使用自己的数据，需要在 [src/data.py](src/data.py) 中修改：

- `TARGET`
- `FEATURE_COLUMNS`
- `RAW_CANDIDATES`
- `load_credit_data`

## 主要输出

完整运行后会生成：

```text
models/scorecard_model.joblib
reports/model_report.md
reports/eda_report.md
reports/data_quality.csv
reports/iv_table.csv
reports/woe_table.csv
reports/scorecard_table.csv
reports/model_comparison.csv
reports/lift_table.csv
reports/psi_table.csv
reports/baseline_scores.csv
reports/batch_scores.csv
reports/monitoring/monitoring_report.md
reports/strategy/strategy_report.md
reports/figures/
```

其中：

- `scorecard_table.csv`：评分卡分箱、WOE、系数、分数贡献
- `model_comparison.csv`：多模型效果对比
- `batch_scores.csv`：客户 PD、信用分、风险等级、审批建议
- `monitoring_report.md`：PSI 稳定性监控报告
- `strategy_report.md`：审批 cutoff 策略报告

## 文档导航

- [项目说明文档](docs/project_description.md)
- [操作说明文档](docs/operation_guide.md)
- [目录与代码文件说明](docs/project_structure.md)
- [前端页面使用说明](docs/frontend_usage.md)
- [环境配置](docs/environment_setup.md)
- [真实数据运行手册](docs/real_data_runbook.md)
- [数据字典](docs/data_dictionary.md)
- [模型卡](docs/model_card.md)
- [数据集清单](docs/dataset_inventory.md)
- [面试讲解指南](docs/interview_guide.md)
- [面试常见问题与参考回答](docs/interview_q_and_a.md)

## 开源发布说明

仓库默认忽略真实数据、模型文件和运行报告，避免把大文件或敏感数据提交到 GitHub：

```text
data/raw/*
data/processed/*
models/*
reports/*
```

目录中的 `.gitkeep` 和说明文档会保留，用户 clone 后可以自行放置数据或直接运行 demo。

## 许可协议

本项目使用 MIT License，详见 [LICENSE](LICENSE)。
