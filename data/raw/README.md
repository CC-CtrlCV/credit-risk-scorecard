# 原始数据目录

真实数据请放在本目录下。

默认支持的 Give Me Some Credit 数据路径：

```text
data/raw/give_me_some_credit/cs-training.csv
```

项目不会把真实数据提交到 GitHub，`data/raw/*` 已经被 `.gitignore` 忽略。

如果没有真实数据，可以运行 demo：

```powershell
.\.venv\Scripts\python.exe scripts\run_project.py --use-demo-data --batch-name demo --skip-contrib
```
