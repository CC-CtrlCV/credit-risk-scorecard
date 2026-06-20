# Contributing

欢迎提交 issue 或 pull request 来改进本项目。你可以贡献代码、文档、测试、示例配置、模型评估方法或前端页面体验。

## 开发流程

1. Fork 仓库。
2. 创建功能分支。
3. 创建虚拟环境并安装依赖。
4. 修改代码、文档或测试。
5. 运行自动化测试。
6. 提交 pull request。

建议分支命名：

```text
feature/<short-name>
fix/<short-name>
docs/<short-name>
```

## 本地环境

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## 本地验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

如果修改了前端页面，请同时验证：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

如果修改了建模主流程，请至少跑一次 demo：

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py --use-demo-data --batch-name demo --skip-contrib
```

## 代码风格

- 优先保持现有项目风格。
- 新增逻辑应尽量有对应测试。
- 不要在核心流程中写入绝对路径。
- 不要把本地环境、临时目录、真实数据路径写死到代码里。
- 报告、模型、数据产物应继续输出到可配置目录。

## 文档要求

如果新增功能，请同步更新相关文档：

- `README.md`
- `docs/project_description.md`
- `docs/operation_guide.md`
- `docs/project_structure.md`
- `docs/frontend_usage.md`

如果新增文件或目录，请在 `docs/project_structure.md` 中补充说明。

## 数据安全

不要提交真实客户数据、Kaggle 凭证、模型文件或运行报告。项目已经在 `.gitignore` 中忽略这些目录：

```text
data/raw/*
data/processed/*
models/*
reports/*
.venv/
.kaggle/
.tmp/
.pytest_tmp/
```

如果要提供示例数据，请使用脱敏数据或 demo 数据生成逻辑。

## Pull Request 建议说明

提交 PR 时建议包含：

- 本次修改解决什么问题
- 修改了哪些模块
- 如何验证
- 是否影响已有数据格式、模型文件或输出报告

## Issue 建议说明

提交 bug issue 时建议包含：

- 操作系统和 Python 版本
- 运行的命令
- 完整报错信息
- 是否使用真实数据
- 是否能用 demo 数据复现
