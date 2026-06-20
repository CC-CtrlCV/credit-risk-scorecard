# 模型卡

## 使用场景

本项目用于银行零售信贷风控评分卡 Demo。模型基于客户信用行为、负债、收入和逾期历史预测违约风险，并输出信用评分、风险等级和审批建议。

## 模型类型

- 主模型：WOE 转换后的 Logistic Regression 评分卡
- 对照模型：原始数值 Logistic Regression、Random Forest、Gradient Boosting
- 可选增强：安装可选依赖后可加入 XGBoost、LightGBM 和 SHAP 解释

## 核心输出

- `pd`：预测违约概率
- `score`：信用评分
- `grade`：A/B/C/D/E 风险等级
- `decision`：approve、manual_review 或 reject

## 评估指标

项目会导出以下评估结果：

- `reports/model_comparison.csv`
- `reports/model_report.md`
- `reports/lift_table.csv`
- `reports/psi_table.csv`

核心指标包括 AUC、KS、Recall、Lift 和 PSI。

## 监控方式

训练阶段导出 `reports/baseline_scores.csv` 作为开发样本基准。新批次评分后，可与 baseline 对比，监控分数分布漂移。

主要监控产物：

- `reports/monitoring/score_psi.csv`
- `reports/monitoring/grade_distribution.csv`
- `reports/monitoring/decision_distribution.csv`
- `reports/monitoring/monitoring_report.md`

## 局限性

- Demo 数据为合成数据，只用于工程链路验证。
- 简历或作品集最终指标应基于真实 Give Me Some Credit 数据重新生成。
- cutoff 推荐只是授信策略模拟，不等同于生产审批政策。

