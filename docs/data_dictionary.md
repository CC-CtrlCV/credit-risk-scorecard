# 数据字典

本项目默认使用 Kaggle Give Me Some Credit 数据结构。替换真实数据时，需要保证字段名与下表一致。

| 字段 | 含义 | 建模角色 |
|:--|:--|:--|
| `SeriousDlqin2yrs` | 客户未来两年是否发生严重逾期或财务困境 | 目标变量，1 = 坏客户 |
| `RevolvingUtilizationOfUnsecuredLines` | 无担保循环信用额度使用率 | 风险特征 |
| `age` | 客户年龄 | 风险特征 |
| `NumberOfTime30-59DaysPastDueNotWorse` | 30-59 天逾期次数 | 风险特征 |
| `DebtRatio` | 负债比率 | 风险特征 |
| `MonthlyIncome` | 月收入 | 风险特征，可能缺失 |
| `NumberOfOpenCreditLinesAndLoans` | 当前开放贷款和信用额度数量 | 风险特征 |
| `NumberOfTimes90DaysLate` | 90 天以上逾期次数 | 风险特征 |
| `NumberRealEstateLoansOrLines` | 房贷或地产贷款数量 | 风险特征 |
| `NumberOfTime60-89DaysPastDueNotWorse` | 60-89 天逾期次数 | 风险特征 |
| `NumberOfDependents` | 家属人数 | 风险特征，可能缺失 |

## 目标变量定义

模型预测 `SeriousDlqin2yrs`，可解释为客户违约或严重逾期风险。输出结果中的 `pd` 是预测违约概率，`score` 是由模型 log-odds 映射得到的信用评分。

