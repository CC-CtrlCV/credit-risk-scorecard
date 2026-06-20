# 项目说明文档

## 1. 项目定位

本项目是一个银行个人信用风险评分卡与违约预测系统。它模拟银行在个人贷款、信用卡、消费金融等业务中的风控建模流程，通过客户基础信息、负债情况、授信记录和逾期行为预测未来违约风险，并将模型输出转换为信用分、风险等级和审批建议。

项目不是单纯的二分类模型 demo，而是覆盖传统银行评分卡开发中常见的关键环节：

- 数据质量校验
- EDA 探索性分析
- 变量分箱
- WOE / IV
- Logistic Regression 评分卡
- 多模型效果对比
- KS / AUC / Lift 评估
- PSI 稳定性监控
- cutoff 审批策略分析
- 单客户前端评分页面

## 2. 适用场景

- 风控建模作品集
- 银行信用评分卡学习项目
- 贷款审批评分 demo
- 面试中讲解 WOE、IV、KS、PSI、评分卡
- 企业真实数据替换后的离线建模原型

## 3. 数据来源

项目默认适配 Kaggle / Give Me Some Credit 数据集。目标变量为：

```text
SeriousDlqin2yrs
```

该字段表示客户未来两年是否发生财务困境，取值为：

- `0`：未发生
- `1`：发生

如果没有真实数据，可以使用项目内置的 demo 数据生成逻辑。demo 数据会模拟年龄、收入、负债率、授信账户、逾期次数、家属人数等变量，并生成与风险因子相关的目标变量。

## 4. 技术架构

```text
data/raw                  原始数据
data/processed            处理后的建模数据
src/data.py               数据读取、校验、demo 数据生成
src/eda.py                EDA 报告和图表
src/woe.py                自动分箱、WOE、IV
src/pipeline.py           训练主流程
src/scorecard.py          信用评分映射和评分卡表
src/metrics.py            AUC、KS、Lift、PSI 等指标
src/predict.py            批量评分
src/monitor.py            PSI 稳定性监控
src/strategy.py           cutoff 策略分析
app/streamlit_app.py      单客户评分前端页面
scripts/run_project.py    一键运行全流程
```

## 5. 建模流程

1. 读取真实数据或生成 demo 数据。
2. 校验目标变量和特征字段。
3. 输出数据质量报告和 EDA 报告。
4. 对变量进行自动分箱。
5. 计算每个分箱的 WOE 和 IV。
6. 根据 IV 阈值筛选入模变量。
7. 使用 WOE 特征训练 Logistic Regression 评分卡模型。
8. 将 log-odds 映射为信用分。
9. 输出评分卡表、模型指标、Lift 表、PSI 表。
10. 训练 Raw Logistic、Random Forest、Gradient Boosting 和可选 Boosting 模型作为效果对比。
11. 对样本批量评分，生成 PD、score、grade、decision。
12. 使用 PSI 监控当前批次与基准批次的分布差异。
13. 模拟不同审批分数线的业务效果。

## 6. 使用的技术

### Python

项目使用 Python 编写，推荐 Python 3.11 及以上版本。当前项目已在 Python 3.13 环境下验证。

### pandas / numpy

用于 CSV 读取、字段清洗、缺失值处理、统计汇总、分箱、矩阵计算等。

### scikit-learn

用于训练和评估模型：

- `LogisticRegression`
- `RandomForestClassifier`
- `GradientBoostingClassifier`
- `train_test_split`
- `Pipeline`
- `SimpleImputer`
- `StandardScaler`
- AUC、Precision、Recall、F1 等指标

### matplotlib

用于保存 EDA、ROC、KS、分数分布、IV 排名等图片。

### joblib

用于保存训练后的评分卡模型和相关建模对象。

### Streamlit

用于构建单客户评分页面。页面支持中英文切换，可以输入客户变量并实时查看 PD、信用分、等级、审批建议和评分贡献。

### pytest

用于自动化测试，覆盖 WOE 稳定性、数据读取、pipeline 端到端流程、批量评分、监控、策略分析等。

### 可选组件

- SHAP：为树模型生成 summary plot。
- XGBoost：可选对比模型。
- LightGBM：可选对比模型。
- scorecardpy / OptBinning：预留给后续评分卡增强。
- Kaggle CLI：用于下载 Give Me Some Credit 数据。

## 7. 使用的算法

### Binary Classification

项目将违约预测建模为二分类问题，模型输出客户违约概率：

```text
PD = P(default = 1)
```

### Automatic Binning

连续变量默认按分位数分箱，离散变量按类别频率处理。缺失值会作为单独分箱 `MISSING`，低频类别会归入 `OTHER`。

### WOE

WOE 用于衡量某个分箱中好坏客户分布差异。项目将原始变量转换成 WOE 特征，以增强评分卡模型的可解释性。

### IV

IV 用于衡量变量区分好坏客户的能力。项目根据 `min_iv` 和 `max_iv` 参数筛选入模变量，并输出 `reports/iv_table.csv`。

### Logistic Regression Scorecard

评分卡主模型使用 Logistic Regression，输入为 WOE 特征，输出为违约概率，再映射为信用分。

### Score Mapping

项目使用以下参数将 log-odds 映射为信用分：

- base score：`600`
- PDO：`50`
- base bad odds：`1/20`

PDO 表示坏账 odds 翻倍时分数变化多少分。

### Tree / Boosting Models

项目训练 Random Forest 和 Gradient Boosting，并在安装可选依赖后训练 XGBoost 与 LightGBM，用于和评分卡模型对比。

### KS / AUC / Lift

这些指标用于评估模型排序能力和坏客户捕获能力。其中 KS 是银行风控场景中非常常用的指标。

### PSI

PSI 用于比较基准样本和当前样本的分数分布变化，判断模型是否可能出现样本漂移。

### Cutoff Simulation

项目模拟不同审批分数线下的通过率、拒绝率、坏客户拦截率，并推荐一个平衡通过率和风险控制的 cutoff。

### SHAP

安装 SHAP 后，项目会对表现较好的树模型生成 summary plot，用于辅助解释变量影响。

## 8. 主要产物

- `reports/model_report.md`：模型训练总结
- `reports/eda_report.md`：探索性分析报告
- `reports/iv_table.csv`：IV 排名
- `reports/woe_table.csv`：WOE 分箱明细
- `reports/scorecard_table.csv`：评分卡表
- `reports/model_comparison.csv`：模型对比
- `reports/batch_scores.csv`：批量评分结果
- `reports/monitoring/monitoring_report.md`：稳定性监控报告
- `reports/strategy/strategy_report.md`：审批策略报告
- `reports/figures/`：图表目录
