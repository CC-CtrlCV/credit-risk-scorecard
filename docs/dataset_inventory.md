# 数据集分类清单

本清单基于当前 `data/raw` 和项目根目录中的下载文件整理。

## 当前项目主数据

| 文件 | 分类 | 行数 | 用途 |
|:--|:--|--:|:--|
| `data/raw/give_me_some_credit/cs-training.csv` | Give Me Some Credit 训练集 | 150000 | 当前银行信用风险评分卡项目主数据，可直接用于训练、EDA、WOE/IV、评分卡和策略分析 |
| `data/raw/give_me_some_credit/Data Dictionary.xls` | Give Me Some Credit 字段说明 | - | 字段含义说明 |

预检结果：

- 字段完整
- 目标变量 `SeriousDlqin2yrs` 为 0/1
- 坏样本率约 `6.684%`
- 预检报告：`reports/data_preflight.csv`

## 同一比赛包中的辅助文件

| 文件 | 分类 | 行数 | 用途 |
|:--|:--|--:|:--|
| `data/raw/give_me_some_credit/cs-test.csv` | Give Me Some Credit 测试集 | 101503 | Kaggle 测试集，目标列为空，不能用于离线模型评估；可用于最终批量评分演示 |
| `data/raw/give_me_some_credit/sampleEntry.csv` | Give Me Some Credit 提交样例 | 101503 | Kaggle 提交格式样例，不参与训练 |
| `data/raw/give_me_some_credit/archive (1).zip` | Give Me Some Credit 原始压缩包 | - | 已解压出 `cs-training.csv`、`cs-test.csv`、`sampleEntry.csv`、`Data Dictionary.xls` |

## 可选信用风险小数据集

| 文件 | 分类 | 行数 | 用途 |
|:--|:--|--:|:--|
| `data/raw/german_credit/german.data` | UCI German Credit 原始类别版 | 1000 | 可作为小型评分卡 Demo 或对比实验 |
| `data/raw/german_credit/german.data-numeric` | UCI German Credit 数值版 | 1000 | 可作为纯数值模型 Demo |
| `data/raw/german_credit/german.doc` | UCI German Credit 字段说明 | - | German Credit 数据说明 |
| `data/raw/german_credit/Index` | UCI German Credit 索引文件 | - | 数据集附属文件 |
| `data/raw/german_credit/statlog+german+credit+data.zip` | UCI German Credit 原始压缩包 | - | 已解压出 German Credit 相关文件 |

## 与当前信用风险项目无关的数据

| 文件或目录 | 分类 | 说明 |
|:--|:--|:--|
| `data/raw/stock_market/all_stocks_5yr.csv` | 股票历史行情 | 619040 行，字段为 `date/open/high/low/close/volume/Name` |
| `data/raw/stock_market/individual_stocks_5yr/` | 股票历史行情拆分文件 | 505 个股票 CSV 文件 |
| `data/raw/stock_market/Stock Market data .csv` | 股票基本面/行情混合数据 | 1568 行，偏股票分析项目 |
| `data/raw/stock_market/archive (2).zip` | 股票数据压缩包 | 对应 `Stock Market data .csv` |
| `data/raw/stock_market/archive (3).zip` | 股票数据压缩包 | 对应 S&P 500 五年行情数据 |
| `data/raw/stock_market/getSandP.py` | 股票数据下载脚本 | 来自股票数据包，不属于当前信用风险项目 |
| `data/raw/stock_market/merge.sh` | 股票数据合并脚本 | 来自股票数据包，不属于当前信用风险项目 |

## 建议

当前项目正式建模请使用：

```powershell
python scripts/validate_dataset.py --data-path data/raw/give_me_some_credit/cs-training.csv
python scripts/run_project.py --data-path data/raw/give_me_some_credit/cs-training.csv --require-real-data --batch-name gmsc_real
```

暂时不要把 `cs-test.csv` 合并进训练集，因为它没有真实标签。股票类数据建议保留给后续股票量化或因子项目，不纳入本信用风险评分卡项目。
