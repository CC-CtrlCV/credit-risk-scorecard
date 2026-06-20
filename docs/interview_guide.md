# 面试讲解稿

## 一分钟项目介绍

我做了一个银行信用风险评分与违约预测系统，用客户基础信息、负债、收入和逾期行为预测违约风险，并把模型输出转化成银行风控常见的信用评分、风险等级和审批建议。项目覆盖数据质量校验、EDA、变量分箱、WOE/IV 特征筛选、Logistic Regression 评分卡建模、模型对比、AUC/KS/Lift/PSI 评估、批量评分、模型监控和授信 cutoff 策略分析。

## 技术亮点

- 自己实现了 WOE/IV 分箱、评分卡分数映射和分箱分数表导出。
- 使用 Logistic Regression 构建可解释评分卡，并与 Random Forest、Gradient Boosting 等模型做效果对比。
- 输出完整风控产物：IV 表、WOE 表、评分卡表、模型报告、监控报告和策略报告。
- 支持批量评分新客户文件，输出 PD、score、grade 和 decision。
- 增加 PSI、等级分布、审批分布等上线后监控指标。
- 使用 cutoff simulation 分析不同审批分数线下的通过率、拒绝率和坏客户拦截率。
- 提供 Streamlit 单客评分页面，方便展示模型如何落地。

## 业务解释

模型不是只输出一个二分类标签，而是输出违约概率 PD，并映射成信用评分。业务上可以根据分数线决定审批策略，例如 580 分以上通过或进入复核区间。策略报告会展示每个 cutoff 下的通过率、拒绝率、通过客户坏账率和坏客户拦截率，方便讨论风控收益和业务规模之间的平衡。

## 演示方式

Demo 数据运行：

```powershell
python scripts/run_project.py --use-demo-data
streamlit run app/streamlit_app.py
```

真实数据运行：

```powershell
python scripts/validate_dataset.py --data-path data/raw/give_me_some_credit/cs-training.csv
python scripts/run_project.py --data-path data/raw/give_me_some_credit/cs-training.csv --require-real-data --batch-name gmsc_real
```

建议展示顺序：

1. `reports/eda_report.md`
2. `reports/model_report.md`
3. `reports/scorecard_table.csv`
4. `reports/strategy/strategy_report.md`
5. Streamlit 单客评分页面

## 详细问答

更完整的算法技术面和金融风控业务面问题，可参考：

- [面试常见问题与参考回答](interview_q_and_a.md)
