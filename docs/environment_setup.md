# 专属环境配置

本项目已经配置了独立虚拟环境 `.venv`，用于银行信用风险评分卡项目。

## 激活环境

PowerShell:

```powershell
.\scripts\activate_env.ps1
```

如果系统执行策略阻止脚本，先在当前 PowerShell 窗口临时放开:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\activate_env.ps1
```

也可以不用激活，直接使用环境里的 Python:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 重新创建环境

如果以后换电脑或环境损坏，可以重新创建:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## 已覆盖能力

- 核心建模: pandas, numpy, scikit-learn, scipy, matplotlib, joblib
- 项目展示: streamlit
- 评分卡增强: scorecardpy, optbinning
- 模型对比: xgboost, lightgbm
- 模型解释: shap
- 数据下载: kaggle
- 自动化验证: pytest

## Kaggle 凭证

如果要用 Kaggle CLI 下载数据，先激活环境，然后登录:

```powershell
kaggle auth login
```

凭证会放到:

```text
.kaggle/
```

启动脚本会自动设置:

```text
KAGGLE_CONFIG_DIR=.kaggle
```

## 常用命令

真实数据预检:

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset.py --data-path data\raw\give_me_some_credit\cs-training.csv
```

运行完整项目:

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py --data-path data\raw\give_me_some_credit\cs-training.csv --require-real-data --batch-name gmsc_real --skip-contrib
```

启动展示页:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

运行测试:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

项目已禁用 pytest cache。测试代码会把运行产物写入 `test_artifacts/` 下的唯一目录，避免依赖 pytest 自带临时目录或 Windows 用户目录下的系统临时目录。`test_artifacts/` 已被 `.gitignore` 忽略，不会上传到 GitHub。若旧版本运行后留下 `test_runs`、`.pytest_tmp`、`.pytest_cache_local`、`pytest_tmp`、`pytest_runtime_tmp` 等目录，可以忽略它们。
