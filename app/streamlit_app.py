from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.policy import apply_decision_policy
from src.scorecard import assign_grade, decision_to_score, score_contributions


TRANSLATIONS = {
    "English": {
        "page_title": "Credit Risk Scorecard",
        "app_title": "Bank Credit Risk Scorecard",
        "language": "Language",
        "missing_model": "Run `python -m src.pipeline` first to train and save the scorecard model.",
        "inputs": "Applicant Inputs",
        "pd": "PD",
        "score": "Score",
        "grade": "Grade",
        "decision": "Decision",
        "contributions": "Score Contributions",
        "selected_features": "Selected Features",
        "feature": "Feature",
        "bin": "Bin",
        "points": "Points",
    },
    "中文": {
        "page_title": "信用风险评分卡",
        "app_title": "银行信用风险评分卡",
        "language": "语言",
        "missing_model": "请先运行 `python -m src.pipeline` 训练并保存评分卡模型。",
        "inputs": "申请人信息输入",
        "pd": "违约概率",
        "score": "信用分",
        "grade": "风险等级",
        "decision": "审批建议",
        "contributions": "评分贡献明细",
        "selected_features": "入模变量",
        "feature": "变量",
        "bin": "分箱",
        "points": "分数贡献",
    },
}

FEATURE_LABELS_ZH = {
    "RevolvingUtilizationOfUnsecuredLines": "无担保循环授信使用率",
    "age": "年龄",
    "NumberOfTime30-59DaysPastDueNotWorse": "30-59天逾期次数",
    "DebtRatio": "负债率",
    "MonthlyIncome": "月收入",
    "NumberOfOpenCreditLinesAndLoans": "开放信贷及贷款数量",
    "NumberOfTimes90DaysLate": "90天以上逾期次数",
    "NumberRealEstateLoansOrLines": "房产贷款或额度数量",
    "NumberOfTime60-89DaysPastDueNotWorse": "60-89天逾期次数",
    "NumberOfDependents": "家属人数",
}

DECISION_LABELS_ZH = {
    "approve": "通过",
    "manual_review": "人工复核",
    "reject": "拒绝",
}


st.set_page_config(page_title="Credit Risk Scorecard", layout="wide")

language = st.sidebar.selectbox(
    "Language / 语言",
    options=list(TRANSLATIONS),
    index=0,
)
text = TRANSLATIONS[language]

st.title(text["app_title"])

model_path = Path("models/scorecard_model.joblib")
if not model_path.exists():
    st.info(text["missing_model"])
    st.stop()

artifact = joblib.load(model_path)
binner = artifact["binner"]
model = artifact["model"]
features = artifact["feature_columns"]
selected_features = artifact["selected_features"]
defaults = artifact["feature_defaults"]

st.sidebar.header(text["inputs"])
values = {}
for feature in features:
    default = float(defaults.get(feature, 0.0))
    label = FEATURE_LABELS_ZH.get(feature, feature) if language == "中文" else feature
    values[feature] = st.sidebar.number_input(label, value=default, step=1.0, format="%.4f")

applicant = pd.DataFrame([values])
woe = binner.transform(applicant)[[f"{feature}_woe" for feature in selected_features]]
pd_bad = float(model.predict_proba(woe)[:, 1][0])
score = float(decision_to_score(model.decision_function(woe))[0])
grade = assign_grade([score]).iloc[0]
decision = apply_decision_policy([score], artifact.get("decision_policy", {})).iloc[0]
display_decision = DECISION_LABELS_ZH.get(decision, decision) if language == "中文" else decision

col1, col2, col3, col4 = st.columns(4)
col1.metric(text["pd"], f"{pd_bad:.2%}")
col2.metric(text["score"], f"{score:.0f}")
col3.metric(text["grade"], grade)
col4.metric(text["decision"], display_decision)

contrib = score_contributions(binner, model, applicant, selected_features)
display_contrib = contrib[["feature", "bin", "points"]].sort_values("points")
if language == "中文":
    display_contrib = display_contrib.assign(
        feature=lambda frame: frame["feature"].replace(FEATURE_LABELS_ZH)
    )
display_contrib = display_contrib.rename(
    columns={
        "feature": text["feature"],
        "bin": text["bin"],
        "points": text["points"],
    }
)

st.subheader(text["contributions"])
st.dataframe(
    display_contrib,
    use_container_width=True,
    hide_index=True,
)

st.subheader(text["selected_features"])
if language == "中文":
    st.write(", ".join(FEATURE_LABELS_ZH.get(feature, feature) for feature in selected_features))
else:
    st.write(", ".join(selected_features))
