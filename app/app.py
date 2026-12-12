from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Hypertension Risk Factor Explorer", layout="wide")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hypertension_clean.csv"

ORDERS = {
    "Age_Group": ["18-39", "40-49", "50-59", "60-69", "70+"],
    "BMI_Category": ["Underweight", "Healthy", "Overweight", "Obese"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Active", "Moderate", "Light", "Sedentary"],
    "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "Sleep_Category": ["Short (<6h)", "Normal (6-9h)", "Long (9h+)"],
    "Glucose_Category": ["Normal", "Prediabetes", "Diabetes range"],
    "Cholesterol_Category": ["Desirable", "Borderline high", "High"],
    "Family_History_HTN": ["No", "Yes"],
    "High_Waist": ["No", "Yes"],
    "Gender": ["Female", "Male"],
    "Lifestyle_Risk_Score": [0, 1, 2, 3, 4, 5, 6],
}

CATEGORY_LABELS = {
    "Age_Group": "Age group",
    "Gender": "Gender",
    "Family_History_HTN": "Family history of hypertension",
    "Salt_Intake": "Salt intake",
    "Physical_Activity": "Physical activity",
    "Alcohol_Consumption": "Alcohol consumption",
    "Smoking_Status": "Smoking status",
    "Stress_Level": "Stress level",
    "Sleep_Category": "Sleep duration",
    "BMI_Category": "BMI category",
    "High_Waist": "High waist (men 102cm+, women 88cm+)",
    "Glucose_Category": "Fasting glucose category",
    "Cholesterol_Category": "Cholesterol category",
    "Lifestyle_Risk_Score": "Number of unhealthy habits (0-6)",
}

NUMERIC_LABELS = {
    "Age": "Age (years)",
    "BMI": "BMI",
    "Waist_Circumference_cm": "Waist circumference (cm)",
    "Sleep_Hours": "Sleep (hours)",
    "Creatinine_mg_dL": "Creatinine (mg/dL)",
    "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
    "Cholesterol_mg_dL": "Cholesterol (mg/dL)",
}

COLOURS = {"No": "#4C78A8", "Yes": "#E45756"}


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def ordered(values, col):
    order = ORDERS.get(col)
    if order is None:
        return sorted(values)
    return [v for v in order if v in set(values)]


def rate_table(data, col):
    table = data.groupby(col)["Hypertension_Code"].agg(Patients="count", Rate="mean").reset_index()
    table["Rate"] = (table["Rate"] * 100).round(1)
    table[col] = pd.Categorical(table[col], categories=ordered(table[col].unique(), col), ordered=True)
    return table.sort_values(col)


df = load_data()

st.title("Hypertension Risk Factor Explorer")
st.caption("A tool for clinic staff to explore which patient characteristics are linked to hypertension.")
st.warning(
    "This app is for exploring patterns in an anonymised dataset only. "
    "It does not diagnose or predict hypertension for any individual. "
    "Clinical decisions should always be based on proper blood pressure measurement and professional judgement."
)

st.sidebar.header("Filter patients")
age_range = st.sidebar.slider("Age range", int(df["Age"].min()), int(df["Age"].max()),
                              (int(df["Age"].min()), int(df["Age"].max())))
genders = st.sidebar.multiselect("Gender", ["Female", "Male"], default=["Female", "Male"])
family = st.sidebar.multiselect("Family history of hypertension", ["No", "Yes"], default=["No", "Yes"])

filtered = df[
    df["Age"].between(*age_range)
    & df["Gender"].isin(genders)
    & df["Family_History_HTN"].isin(family)
]
st.sidebar.markdown(f"**{len(filtered):,}** of {len(df):,} patients selected")

if filtered.empty:
    st.error("No patients match these filters. Please widen your selection.")
    st.stop()

overview_tab, explore_tab = st.tabs(["Data Overview", "Interactive Exploration"])

with overview_tab:
    st.header("Data Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{len(filtered):,}")
    c2.metric("With hypertension", f"{filtered['Hypertension_Code'].mean() * 100:.1f}%")
    c3.metric("Average age", f"{filtered['Age'].mean():.1f}")
    c4.metric("Average BMI", f"{filtered['BMI'].mean():.1f}")

    left, right = st.columns(2)
    with left:
        counts = filtered["Hypertension"].value_counts().reindex(["No", "Yes"]).fillna(0).reset_index()
        counts.columns = ["Hypertension", "Patients"]
        fig = px.pie(counts, names="Hypertension", values="Patients", color="Hypertension",
                     color_discrete_map=COLOURS, title="Patients with and without hypertension", hole=0.4)
        st.plotly_chart(fig, width="stretch")
    with right:
        table = rate_table(filtered, "Age_Group")
        fig = px.bar(table, x="Age_Group", y="Rate", text="Rate",
                     title="Hypertension rate by age group",
                     labels={"Age_Group": "Age group", "Rate": "Hypertension rate (%)"})
        fig.update_traces(marker_color=COLOURS["Yes"], texttemplate="%{text}%")
        st.plotly_chart(fig, width="stretch")

    st.subheader("About the data")
    st.markdown(
        """
- **Source:** 5,000 anonymised adult patient records with 18 original variables.
- **Preprocessing:** missing values were filled (under 4% for most columns). Blank alcohol values were treated as non-drinkers.
  No duplicate rows were found. New grouped features were created using standard clinical cut-offs.
- **Blood pressure columns** define hypertension, so they are not shown as risk factors in this app.
- **No scaling** was applied, so all values are shown in their real units.
"""
    )

    with st.expander("View the filtered data"):
        st.dataframe(filtered, width="stretch")

    with st.expander("Summary statistics"):
        st.dataframe(filtered[list(NUMERIC_LABELS)].describe().round(2).rename(columns=NUMERIC_LABELS),
                     width="stretch")

with explore_tab:
    st.header("Interactive Exploration")

    st.subheader("1. Hypertension rate by risk factor")
    factor = st.selectbox("Choose a risk factor", list(CATEGORY_LABELS),
                          format_func=lambda c: CATEGORY_LABELS[c])
    table = rate_table(filtered, factor)
    overall = filtered["Hypertension_Code"].mean() * 100
    fig = px.bar(table, x=factor, y="Rate", text="Rate", hover_data=["Patients"],
                 labels={factor: CATEGORY_LABELS[factor], "Rate": "Hypertension rate (%)"},
                 title=f"Hypertension rate by {CATEGORY_LABELS[factor].lower()}")
    fig.update_traces(marker_color="#4C78A8", texttemplate="%{text}%")
    fig.update_xaxes(type="category")
    fig.add_hline(y=overall, line_dash="dash", line_color="red",
                  annotation_text=f"Average {overall:.1f}%")
    st.plotly_chart(fig, width="stretch")

    small = table[table["Patients"] < 50]
    if not small.empty:
        st.info("Groups with fewer than 50 patients: "
                + ", ".join(f"{g} (n={n})" for g, n in zip(small[factor], small["Patients"]))
                + ". Rates for these groups are less reliable.")

    st.subheader("2. Compare two risk factors together")
    c1, c2 = st.columns(2)
    first = c1.selectbox("Main factor", list(CATEGORY_LABELS), index=3,
                         format_func=lambda c: CATEGORY_LABELS[c])
    second = c2.selectbox("Split by", [c for c in CATEGORY_LABELS if c != first], index=2,
                          format_func=lambda c: CATEGORY_LABELS[c])
    combo = filtered.groupby([first, second])["Hypertension_Code"].agg(Patients="count", Rate="mean").reset_index()
    combo["Rate"] = (combo["Rate"] * 100).round(1)
    combo[second] = combo[second].astype(str)
    fig = px.bar(combo, x=first, y="Rate", color=second, barmode="group", hover_data=["Patients"],
                 category_orders={first: ordered(combo[first].unique(), first),
                                  second: [str(v) for v in ordered(filtered[second].unique(), second)]},
                 labels={first: CATEGORY_LABELS[first], second: CATEGORY_LABELS[second],
                         "Rate": "Hypertension rate (%)"},
                 title=f"{CATEGORY_LABELS[first]} split by {CATEGORY_LABELS[second].lower()}")
    fig.update_xaxes(type="category")
    st.plotly_chart(fig, width="stretch")

    st.subheader("3. Compare a measurement between groups")
    measure = st.selectbox("Choose a measurement", list(NUMERIC_LABELS),
                           format_func=lambda c: NUMERIC_LABELS[c])
    fig = px.box(filtered, x="Hypertension", y=measure, color="Hypertension",
                 color_discrete_map=COLOURS, category_orders={"Hypertension": ["No", "Yes"]},
                 labels={measure: NUMERIC_LABELS[measure]},
                 title=f"{NUMERIC_LABELS[measure]} for patients with and without hypertension")
    st.plotly_chart(fig, width="stretch")
    means = filtered.groupby("Hypertension")[measure].mean().round(1)
    st.write(f"Average {NUMERIC_LABELS[measure].lower()}: **{means.get('No', float('nan'))}** without hypertension "
             f"vs **{means.get('Yes', float('nan'))}** with hypertension.")

    st.subheader("Key findings from the analysis")
    st.markdown(
        """
- **Age** is the strongest single factor: rates rise from about 17% (18-39) to 63% (70+).
- **Salt and physical activity** are the strongest lifestyle factors (very high salt 54% vs low salt 18%).
- **Waist size** is more closely linked to hypertension than BMI.
- **Stress and short sleep** stay linked to hypertension within every age group.
- **Salt combined with family history** gives the highest rate of any group (66%).
- **Unhealthy habits add up:** 16% with none, rising to 60% with four.

These are patterns in this dataset, not proof of cause.
"""
    )