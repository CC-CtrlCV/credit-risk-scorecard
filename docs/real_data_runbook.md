# 真实数据运行手册

当你准备把 demo 数据换成真实 Give Me Some Credit 数据时，按下面步骤执行。

## 1. 放置数据

把 Kaggle 下载的 `cs-training.csv` 放到：

```text
data/raw/give_me_some_credit/cs-training.csv
```

也可以用 Kaggle CLI：

```powershell
pip install -r requirements-optional.txt
python scripts/download_gmsc.py
```

## 2. 预检数据

```powershell
python scripts/validate_dataset.py --data-path data/raw/give_me_some_credit/cs-training.csv
```

预检会输出：

- 数据行数
- 字段数量
- 缺失字段
- 目标变量是否为 0/1
- 真实坏样本比例
- `reports/data_preflight.csv`

## 3. 运行真实数据全流程

建议加上 `--require-real-data`，这样如果路径错了，程序会直接失败，不会悄悄回退到 demo 数据。

```powershell
python scripts/run_project.py `
  --data-path data/raw/give_me_some_credit/cs-training.csv `
  --require-real-data `
  --batch-name gmsc_real
```

## 4. 检查核心产物

```text
reports/eda_report.md
reports/model_report.md
reports/scorecard_table.csv
reports/strategy/strategy_report.md
reports/monitoring/monitoring_report.md
models/scorecard_model.joblib
```

## 5. 启动展示页面

```powershell
streamlit run app/streamlit_app.py
```

## 6. 判断是否真的跑了真实数据

打开 `reports/model_report.md`，确认 Data Source 不是 `demo_synthetic`，而是类似：

```text
give_me_some_credit:data/raw/give_me_some_credit/cs-training.csv
```
