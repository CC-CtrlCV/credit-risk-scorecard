# 前端页面使用说明

本文档说明如何启动和使用 Streamlit 前端页面。

## 1. 页面作用

前端页面用于对单个客户进行实时信用风险评分。用户在侧边栏输入客户特征后，页面会显示：

- PD / 违约概率
- Score / 信用分
- Grade / 风险等级
- Decision / 审批建议
- Score Contributions / 评分贡献明细
- Selected Features / 入模变量

页面支持英文和中文切换。

## 2. 启动前准备

页面依赖训练好的模型文件：

```text
models/scorecard_model.joblib
```

如果该文件不存在，请先训练模型。

使用 demo 数据训练：

```powershell
python -m src.pipeline --use-demo-data
```

使用真实数据训练：

```powershell
python -m src.pipeline `
  --data-path data\raw\give_me_some_credit\cs-training.csv `
  --require-real-data
```

## 3. 启动页面

```powershell
python -m streamlit run app\streamlit_app.py
```

启动后终端会显示：

```text
Local URL: http://localhost:8501
```

在浏览器打开该地址即可使用。

如果第一次运行 Streamlit 时提示输入邮箱，可以直接留空并按回车。

## 4. 中英文切换

页面左侧顶部有：

```text
Language / 语言
```

可选择：

- `English`
- `中文`

切换后，页面标题、输入区标题、指标名称、审批建议、评分贡献表、入模变量展示会同步切换。

## 5. 输入字段说明

页面左侧会显示模型需要的全部特征字段。默认字段来自 Give Me Some Credit 数据集：

- `RevolvingUtilizationOfUnsecuredLines`：无担保循环授信使用率
- `age`：年龄
- `NumberOfTime30-59DaysPastDueNotWorse`：30-59 天逾期次数
- `DebtRatio`：负债率
- `MonthlyIncome`：月收入
- `NumberOfOpenCreditLinesAndLoans`：开放信贷及贷款数量
- `NumberOfTimes90DaysLate`：90 天以上逾期次数
- `NumberRealEstateLoansOrLines`：房产贷款或额度数量
- `NumberOfTime60-89DaysPastDueNotWorse`：60-89 天逾期次数
- `NumberOfDependents`：家属人数

默认值来自训练集各变量的中位数。你可以直接修改任意字段，页面会自动重新计算结果。

## 6. 输出结果说明

### PD / 违约概率

模型预测客户违约的概率。数值越高，风险越高。

### Score / 信用分

由模型 log-odds 映射得到的信用分。分数越高，风险越低。

### Grade / 风险等级

默认等级规则：

- `A`：最高等级
- `B`
- `C`
- `D`
- `E`：最低等级

### Decision / 审批建议

审批建议来自：

```text
config/decision_policy.json
```

默认规则：

- 分数大于等于 650：通过
- 分数大于等于 580 且小于 650：人工复核
- 分数小于 580：拒绝

### Score Contributions / 评分贡献明细

该表展示每个变量对应的分箱和分数贡献。

常见用途：

- 解释为什么客户得分较高或较低
- 查看哪些变量拉低了评分
- 辅助风控人员审核人工复核样本

### Selected Features / 入模变量

展示本次评分卡模型最终选择的变量。变量选择由训练流程中的 IV 筛选逻辑决定。

## 7. 常见问题

### 页面提示需要先训练模型

原因：没有找到 `models/scorecard_model.joblib`。

解决方式：

```powershell
python -m src.pipeline --use-demo-data
```

### 页面启动后打不开

确认终端是否显示：

```text
Local URL: http://localhost:8501
```

如果端口被占用，可以换端口：

```powershell
python -m streamlit run app\streamlit_app.py --server.port 8502
```

然后打开：

```text
http://localhost:8502
```

### 中文显示不符合预期

页面只翻译界面文字和默认字段名称。模型内部字段名仍保持英文，这是为了保证输入字段与训练模型一致。

### 审批建议想改成中文保存

当前模型和批量评分输出仍使用 `approve`、`manual_review`、`reject`，前端只做展示翻译。如果要修改输出文件中的标签，请修改 `config/decision_policy.json` 中的 `labels`。
