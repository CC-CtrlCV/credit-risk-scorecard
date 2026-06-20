# 目录与代码文件说明

本文档逐一说明项目中的文件夹和代码文件，方便新使用者快速理解项目结构。

## 顶层目录

### `app/`

Streamlit 前端页面目录。

- 作用：提供单客户实时评分页面。
- 使用方式：运行 `python -m streamlit run app\streamlit_app.py`。

### `config/`

配置文件目录。

- 作用：保存审批策略等可调整配置。
- 当前文件：`decision_policy.json`。

### `data/`

数据目录。

- `data/raw/`：原始数据目录，真实数据放在这里。
- `data/processed/`：处理后的建模数据输出目录。

注意：真实数据通常不应提交到 GitHub，仓库只保留 `.gitkeep` 和说明文件。

### `docs/`

项目文档目录。

- 作用：保存项目说明、操作手册、数据字典、模型说明、前端说明等。

### `models/`

模型输出目录。

- 作用：保存训练后的 `scorecard_model.joblib`。
- 注意：模型文件默认不提交到 GitHub。

### `reports/`

报告输出目录。

- 作用：保存 EDA、模型、监控、策略分析等运行产物。
- `reports/figures/`：保存图表。
- 注意：运行报告默认不提交到 GitHub。

### `scripts/`

命令行脚本目录。

- 作用：提供一键运行、数据校验、数据下载、环境激活等脚本。

### `src/`

核心 Python 源码目录。

- 作用：保存数据处理、建模、评分、监控、策略分析等核心逻辑。

### `tests/`

自动化测试目录。

- 作用：验证核心流程是否可运行。

## 顶层文件

### `README.md`

项目首页文档。用于 GitHub 展示，介绍项目功能、技术栈、算法、快速开始、输出结果和文档导航。

### `LICENSE`

开源许可证。当前使用 MIT License。

### `CONTRIBUTING.md`

贡献指南。说明如何提交 issue、pull request，以及数据安全要求。

### `.gitignore`

Git 忽略规则。用于避免提交虚拟环境、真实数据、模型文件、运行报告、缓存目录等。

### `requirements.txt`

核心运行依赖，包括 pandas、numpy、scikit-learn、matplotlib、joblib、streamlit、tabulate。

### `requirements-dev.txt`

开发和测试依赖。包含核心依赖、可选依赖和 pytest。

### `requirements-optional.txt`

可选增强依赖。包括 SHAP、XGBoost、LightGBM、scorecardpy、OptBinning、Kaggle CLI 等。

### `pytest.ini`

pytest 配置文件。指定测试路径、临时目录、缓存策略等。

## `app/` 文件说明

### `app/streamlit_app.py`

Streamlit 单客户评分页面。

主要功能：

- 加载 `models/scorecard_model.joblib`
- 在侧边栏输入客户特征
- 支持中英文切换
- 实时计算 PD、信用分、风险等级和审批建议
- 展示评分贡献明细
- 展示入模变量

依赖模型文件：

```text
models/scorecard_model.joblib
```

如果模型不存在，需要先运行训练流程。

## `config/` 文件说明

### `config/decision_policy.json`

审批策略配置文件。

默认规则：

- `score >= 650`：approve
- `580 <= score < 650`：manual_review
- `score < 580`：reject

可以根据业务需要修改 `approve_min_score` 和 `manual_review_min_score`。

## `data/` 文件说明

### `data/raw/README.md`

说明真实数据应该如何放置。

### `data/raw/.gitkeep`

用于保留空目录。

### `data/processed/.gitkeep`

用于保留处理后数据输出目录。

## `docs/` 文件说明

### `docs/project_description.md`

项目说明文档，介绍项目定位、功能、技术、算法、建模流程和主要产物。

### `docs/operation_guide.md`

操作说明文档，介绍环境配置、数据放置、运行代码、参数修改、测试和发布前检查。

### `docs/project_structure.md`

当前文档，说明每个文件夹和代码文件的作用。

### `docs/frontend_usage.md`

前端页面使用说明，介绍 Streamlit 页面启动方式、中英文切换、输入字段和输出结果。

### `docs/environment_setup.md`

环境配置说明，介绍 Python 环境、依赖安装和常见环境问题。

### `docs/real_data_runbook.md`

真实数据运行手册，说明如何准备真实数据并跑完整流程。

### `docs/data_dictionary.md`

数据字典，解释默认 Give Me Some Credit 字段含义。

### `docs/dataset_inventory.md`

数据集清单，说明数据文件、来源和使用方式。

### `docs/model_card.md`

模型卡，说明模型用途、输入、输出、限制和评估方式。

### `docs/interview_guide.md`

面试讲解指南，帮助使用者讲清楚项目亮点和算法逻辑。

## `scripts/` 文件说明

### `scripts/run_project.py`

一键运行完整项目流程。

执行顺序：

1. `src.pipeline`：训练模型并生成报告
2. `src.predict`：批量评分
3. `src.monitor`：稳定性监控
4. `src.strategy`：审批策略分析

常用命令：

```powershell
python scripts\run_project.py --use-demo-data --batch-name demo --skip-contrib
```

### `scripts/validate_dataset.py`

真实数据预检脚本。

检查内容：

- 数据文件是否存在
- 必要字段是否齐全
- 目标变量是否为二分类
- 缺失率和字段基本信息

### `scripts/download_gmsc.py`

Give Me Some Credit 数据下载脚本。

需要安装并配置 Kaggle CLI。

### `scripts/activate_env.ps1`

Windows PowerShell 环境激活辅助脚本。

## `src/` 代码文件说明

### `src/__init__.py`

Python 包初始化文件，使 `src` 可以作为模块被导入。

### `src/data.py`

数据读取、校验和 demo 数据生成。

核心内容：

- `TARGET`：目标变量字段名
- `FEATURE_COLUMNS`：默认特征字段
- `RAW_CANDIDATES`：默认真实数据候选路径
- `validate_credit_schema`：字段和缺失值校验
- `load_credit_data`：读取真实数据或 demo 数据
- `generate_demo_credit_data`：生成模拟风控数据

如果你使用自己的数据，通常最先修改这个文件。

### `src/eda.py`

探索性数据分析。

核心功能：

- 数据集概览
- 数值特征摘要
- 缺失值统计
- 分箱坏样本率
- EDA 报告和图片输出

### `src/woe.py`

自动分箱、WOE 和 IV 计算。

核心类：

- `WOETransformer`

核心功能：

- 数值变量分位数分箱
- 类别变量低频合并
- 缺失值单独处理
- WOE 映射
- IV 计算
- WOE 表展开输出

### `src/scorecard.py`

评分卡分数映射和评分贡献计算。

核心功能：

- 概率转信用分
- log-odds 转信用分
- 分数等级划分
- 评分卡表生成
- 单客户变量分数贡献计算

### `src/metrics.py`

模型评估指标。

核心功能：

- KS 曲线
- KS 统计量
- 最佳 KS 阈值
- AUC、Precision、Recall、F1
- Lift 表
- PSI 计算

### `src/pipeline.py`

训练主流程。

核心步骤：

1. 读取数据
2. 数据质量校验
3. EDA 输出
4. WOE/IV 特征工程
5. Logistic Regression 评分卡训练
6. 多模型对比
7. 指标和图表输出
8. 模型保存

这是项目最核心的训练入口。

### `src/predict.py`

批量评分模块。

核心功能：

- 加载 `scorecard_model.joblib`
- 校验输入字段
- WOE 转换
- 输出 PD、score、grade、decision
- 可选输出评分贡献明细

### `src/policy.py`

审批策略模块。

核心功能：

- 读取 `decision_policy.json`
- 根据分数输出 `approve`、`manual_review` 或 `reject`

### `src/monitor.py`

模型监控模块。

核心功能：

- 比较基准批次和当前批次的分数分布
- 计算 score PSI
- 比较等级分布
- 比较审批决策分布
- 输出监控报告

### `src/strategy.py`

审批策略分析模块。

核心功能：

- 分数段统计
- cutoff 模拟
- 通过率、拒绝率、坏客户拦截率计算
- 推荐平衡 cutoff
- 输出策略报告

### `src/plots.py`

图表输出模块。

核心功能：

- ROC 曲线
- KS 曲线
- 分数分布图
- IV Top Features 图

### `src/explainability.py`

模型解释模块。

核心功能：

- 尝试使用 SHAP 生成树模型 summary plot
- 如果 SHAP 未安装或运行失败，会返回状态说明，不影响主流程

## `tests/` 文件说明

### `tests/test_pipeline.py`

自动化测试文件。

覆盖内容：

- WOE 类别映射稳定性
- 显式缺失数据路径不能自动回退 demo
- demo 数据端到端训练流程
- 批量评分
- 监控报告生成
- 策略报告生成
- 一键运行脚本 smoke test
- 数据校验脚本
