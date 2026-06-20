# 操作说明文档

本文档说明如何配置环境、放置数据、运行代码、修改参数、查看结果和使用前端页面。

## 1. 获取项目

```powershell
git clone <your-repo-url>
cd <repo-folder>
```

如果你已经在项目目录中，确认当前目录下存在：

```text
README.md
src/
scripts/
app/
docs/
requirements.txt
```

## 2. 创建 Python 环境

推荐使用虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

安装开发依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

如果只运行核心流程，也可以安装：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

可选依赖包括 SHAP、XGBoost、LightGBM、Kaggle CLI 等：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

## 3. 激活环境

Windows PowerShell：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\activate_env.ps1
```

激活后可以直接使用：

```powershell
python -m pytest -q
```

如果没有激活环境，请继续使用：

```powershell
.\.venv\Scripts\python.exe
```

## 4. 数据放在哪里

默认真实数据路径：

```text
data/raw/give_me_some_credit/cs-training.csv
```

你可以手动创建目录：

```powershell
New-Item -ItemType Directory -Force data\raw\give_me_some_credit
```

然后把 `cs-training.csv` 放入该目录。

项目默认会依次查找以下路径：

```text
data/raw/give_me_some_credit/cs-training.csv
data/raw/cs-training.csv
data/raw/give_me_some_credit.csv
data/raw/gmsc_train.csv
```

## 5. 没有真实数据时运行 demo

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py --use-demo-data --batch-name demo --skip-contrib
```

常用 demo 参数：

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py `
  --use-demo-data `
  --demo-rows 5000 `
  --batch-name demo `
  --skip-contrib
```

## 6. 校验真实数据

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset.py `
  --data-path data\raw\give_me_some_credit\cs-training.csv `
  --output reports\data_preflight.csv
```

重点检查输出：

- `missing_columns` 是否为空
- `target_binary` 是否为 `true`
- `bad_rate` 是否在业务可接受范围内

## 7. 运行真实数据全流程

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py `
  --data-path data\raw\give_me_some_credit\cs-training.csv `
  --require-real-data `
  --batch-name gmsc_real `
  --skip-contrib
```

这条命令会依次运行：

1. 训练评分卡模型
2. 生成 EDA 和模型报告
3. 批量评分
4. 稳定性监控
5. 审批策略分析

## 8. 输出目录

默认输出：

```text
models/scorecard_model.joblib
data/processed/modeling_dataset.csv
reports/model_report.md
reports/eda_report.md
reports/batch_scores.csv
reports/monitoring/monitoring_report.md
reports/strategy/strategy_report.md
reports/figures/
```

你可以指定输出目录：

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py `
  --use-demo-data `
  --reports-dir .tmp\demo_reports `
  --models-dir .tmp\demo_models `
  --processed-dir .tmp\demo_processed `
  --batch-name demo `
  --skip-contrib
```

## 9. 单独运行训练流程

```powershell
.\.venv\Scripts\python.exe -m src.pipeline `
  --data-path data\raw\give_me_some_credit\cs-training.csv `
  --require-real-data `
  --output-dir reports `
  --model-dir models `
  --processed-dir data\processed
```

常用参数：

- `--data-path`：真实数据路径
- `--require-real-data`：找不到真实数据时直接失败，不回退到 demo
- `--use-demo-data`：强制使用 demo 数据
- `--demo-rows`：demo 数据行数
- `--test-size`：测试集比例
- `--max-bins`：最大分箱数
- `--min-iv`：入模变量最小 IV
- `--max-iv`：入模变量最大 IV
- `--output-dir`：报告输出目录
- `--model-dir`：模型输出目录
- `--processed-dir`：处理后数据输出目录
- `--policy`：审批策略配置文件

## 10. 单独运行批量评分

```powershell
.\.venv\Scripts\python.exe -m src.predict `
  --input data\processed\modeling_dataset.csv `
  --output reports\batch_scores.csv `
  --model-path models\scorecard_model.joblib `
  --policy config\decision_policy.json
```

如果需要输出每个客户、每个变量的评分贡献：

```powershell
.\.venv\Scripts\python.exe -m src.predict `
  --input data\processed\modeling_dataset.csv `
  --output reports\batch_scores.csv `
  --model-path models\scorecard_model.joblib `
  --policy config\decision_policy.json `
  --contrib-output reports\batch_score_contributions.csv
```

## 11. 单独运行监控

```powershell
.\.venv\Scripts\python.exe -m src.monitor `
  --baseline reports\baseline_scores.csv `
  --current reports\batch_scores.csv `
  --output-dir reports\monitoring `
  --batch-name current_batch
```

PSI 判断规则：

- `< 0.10`：stable
- `0.10 - 0.25`：watch
- `> 0.25`：drift

## 12. 单独运行审批策略分析

```powershell
.\.venv\Scripts\python.exe -m src.strategy `
  --scores reports\batch_scores.csv `
  --output-dir reports\strategy `
  --batch-name current_batch
```

重点查看：

- 通过率
- 拒绝率
- 坏客户拦截率
- 推荐 cutoff

## 13. 启动前端页面

先确保模型文件存在：

```text
models/scorecard_model.joblib
```

如果不存在，先运行：

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --use-demo-data
```

启动页面：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

浏览器打开：

```text
http://localhost:8501
```

页面左侧可以选择 `English` 或 `中文`，输入客户特征后，页面会显示：

- PD / 违约概率
- Score / 信用分
- Grade / 风险等级
- Decision / 审批建议
- Score Contributions / 评分贡献明细

更详细说明见 [前端页面使用说明](frontend_usage.md)。

## 14. 修改审批策略

审批策略文件：

```text
config/decision_policy.json
```

默认配置：

```json
{
  "approve_min_score": 650,
  "manual_review_min_score": 580,
  "labels": {
    "approve": "approve",
    "manual_review": "manual_review",
    "reject": "reject"
  }
}
```

含义：

- `score >= approve_min_score`：通过
- `manual_review_min_score <= score < approve_min_score`：人工复核
- `score < manual_review_min_score`：拒绝

## 15. 使用自己的数据需要改哪里

如果你的数据字段和 Give Me Some Credit 不一致，需要修改：

```text
src/data.py
```

重点修改：

- `TARGET`：目标变量字段名
- `FEATURE_COLUMNS`：特征字段列表
- `RAW_CANDIDATES`：默认查找路径
- `load_credit_data`：读取、字段选择、类型转换、清洗逻辑

如果目标变量不是 `0/1`，也需要在读取时转换为二分类标签。

## 16. 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

项目已在 `pytest.ini` 中禁用 pytest cache。测试代码会把运行产物写入 `test_artifacts/` 下的唯一目录，避免依赖 pytest 自带临时目录或 Windows 用户目录下的系统临时目录。`test_artifacts/` 已经被 `.gitignore` 忽略，不会上传到 GitHub。旧版本留下的 `.pytest_tmp`、`test_runs`、`pytest_runtime_tmp` 等目录也可以忽略。

## 17. GitHub 发布前检查

```powershell
git status
.\.venv\Scripts\python.exe -m pytest -q
```

不要提交以下内容：

```text
data/raw/*
data/processed/*
models/*
reports/*
.venv/
.kaggle/
```

这些路径已经在 `.gitignore` 中配置。
