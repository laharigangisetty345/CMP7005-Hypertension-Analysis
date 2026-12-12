"""Hypertension Risk Factor Explorer.

A Streamlit decision-support and educational tool for practice nurses and GPs.
It shows patterns in an anonymised patient dataset. It does NOT diagnose or
predict hypertension for any individual patient.

Run from the project folder with:  streamlit run app/app.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hypertension_clean.csv"

RED = "#D1495B"
BLUE = "#3D7EAA"
GREY = "#8C8C8C"
HTN_COLOURS = {"No": BLUE, "Yes": RED}

ORDERS = {
    "Age_Group": ["18-39", "40-49", "50-59", "60-69", "70+"],
    "Gender": ["Female", "Male"],
    "Family_History_HTN": ["No", "Yes"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Active", "Moderate", "Light", "Sedentary"],
    "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "Sleep_Category": ["Short (<6h)", "Normal (6-9h)", "Long (9h+)"],
    "BMI_Category": ["Underweight", "Healthy", "Overweight", "Obese"],
    "High_Waist": ["No", "Yes"],
    "Glucose_Category": ["Normal", "Prediabetes", "Diabetes range"],
    "Cholesterol_Category": ["Desirable", "Borderline high", "High"],
    "Habit_Count": ["0", "1", "2", "3", "4", "5+"],
    "Hypertension": ["No", "Yes"],
}

FACTORS = {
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
    "Glucose_Category": "Fasting glucose",
    "Cholesterol_Category": "Cholesterol",
    "Habit_Count": "Number of unhealthy habits",
}

MEASUREMENTS = {
    "Age": "Age (years)",
    "BMI": "BMI (kg/m²)",
    "Waist_Circumference_cm": "Waist circumference (cm)",
    "Sleep_Hours": "Sleep (hours per night)",
    "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
    "Cholesterol_mg_dL": "Cholesterol (mg/dL)",
    "Creatinine_mg_dL": "Creatinine (mg/dL)",
}

LABELS = {**FACTORS, **MEASUREMENTS, "Rate": "Hypertension rate (%)", "Hypertension": "Hypertension"}

PROFILE_CHECKS = {
    "Family history of hypertension": lambda d: d["Family_History_HTN"].eq("Yes"),
    "High or very high salt intake": lambda d: d["Salt_Intake"].isin(["High", "Very High"]),
    "Sedentary": lambda d: d["Physical_Activity"].eq("Sedentary"),
    "Current smoker": lambda d: d["Smoking_Status"].eq("Current"),
    "Heavy alcohol use": lambda d: d["Alcohol_Consumption"].eq("Heavy"),
    "High or very high stress": lambda d: d["Stress_Level"].isin(["High", "Very High"]),
    "Short sleep (under 6 hours)": lambda d: d["Sleep_Category"].eq("Short (<6h)"),
    "Obese (BMI 30+)": lambda d: d["BMI_Category"].eq("Obese"),
    "High waist": lambda d: d["High_Waist"].eq("Yes"),
    "Raised glucose (100+ mg/dL)": lambda d: d["Glucose_Category"].isin(["Prediabetes", "Diabetes range"]),
    "Raised cholesterol (200+ mg/dL)": lambda d: d["Cholesterol_Category"].isin(["Borderline high", "High"]),
}

DATA_QUALITY = pd.DataFrame(
    [
        ["Alcohol_Consumption", 1368, "Filled with 'None'", "No non-drinker option existed, so blanks most likely mean the patient does not drink"],
        ["Fasting_Glucose_mg_dL", 179, "Median for the patient's gender", "Median is not pulled by extreme values"],
        ["Sleep_Hours", 163, "Median for the patient's gender", "Small amount missing (3.3%)"],
        ["Cholesterol_mg_dL", 159, "Median for the patient's gender", "Small amount missing (3.2%)"],
        ["Waist_Circumference_cm", 154, "Median for the patient's gender", "Men and women have different typical waist sizes"],
        ["Creatinine_mg_dL", 133, "Median for the patient's gender", "Men usually have higher creatinine"],
        ["Stress_Level", 91, "Most common value (Moderate)", "Very small amount missing (1.8%)"],
        ["Salt_Intake", 61, "Most common value (Normal)", "Very small amount missing (1.2%)"],
    ],
    columns=["Variable", "Missing values", "How it was handled", "Why"],
)
DATA_QUALITY.insert(2, "Missing %", (DATA_QUALITY["Missing values"] / 5000 * 100).round(1))


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["Habit_Count"] = data["Lifestyle_Risk_Score"].clip(upper=5).astype(int).astype(str).replace("5", "5+")
    return data


def order_values(values, col):
    values = list(pd.unique(pd.Series(values)))
    order = ORDERS.get(col)
    if order is None:
        return sorted(values)
    return [v for v in order if v in values]


def wilson_interval(cases, n, z=1.96):
    p = cases / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half) * 100, (centre + half) * 100


def rate_table(data, cols):
    cols = [cols] if isinstance(cols, str) else list(cols)
    table = data.groupby(cols)["Hypertension_Code"].agg(Patients="count", Cases="sum").reset_index()
    table["Rate"] = table["Cases"] / table["Patients"] * 100
    table["Low"], table["High"] = wilson_interval(table["Cases"], table["Patients"])
    table["Label"] = table["Rate"].map("{:.0f}%".format)
    return table.sort_values(
        cols, key=lambda s: s.map({v: i for i, v in enumerate(order_values(s, s.name))})
    ).reset_index(drop=True)


def rate_of(data, col, value):
    group = data.loc[data[col] == value, "Hypertension_Code"]
    return group.mean() * 100 if len(group) else math.nan


def palette(n):
    if n <= 2:
        return [BLUE, RED]
    return px.colors.sequential.Reds[-n - 1:-1] if n <= 7 else px.colors.qualitative.Safe


def style(fig, height=420):
    fig.update_layout(height=height, margin=dict(t=60, b=40, l=40, r=20),
                      font=dict(size=14), title_font=dict(size=17))
    return fig


def rate_bar(table, col, title, average=None):
    fig = px.bar(
        table, x=col, y="Rate", text="Label",
        error_y=table["High"] - table["Rate"], error_y_minus=table["Rate"] - table["Low"],
        hover_data={"Patients": True, "Cases": True, "Rate": ":.1f", "Label": False},
        category_orders={col: list(table[col])}, labels=LABELS, title=title,
    )
    fig.update_traces(marker_color=BLUE, textposition="inside", insidetextanchor="start",
                      textfont=dict(color="white"), error_y=dict(color=GREY, thickness=1.2))
    if average is not None:
        fig.add_hline(y=average, line_dash="dash", line_color=RED,
                      annotation_text=f"Average {average:.0f}%", annotation_position="top left")
    fig.update_xaxes(type="category", title="")
    return style(fig)


def grouped_bar(table, x, colour, title):
    fig = px.bar(
        table, x=x, y="Rate", color=colour, barmode="group", text="Label",
        hover_data={"Patients": True, "Cases": True, "Rate": ":.1f", "Label": False},
        category_orders={x: order_values(table[x], x), colour: order_values(table[colour], colour)},
        color_discrete_sequence=palette(table[colour].nunique()),
        labels=LABELS, title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(type="category", title=LABELS.get(x, x))
    fig.update_yaxes(range=[0, min(100, table["Rate"].max() + 15)])
    fig.update_layout(legend_title_text=LABELS.get(colour, colour))
    return style(fig)


def rate_lines(table, x, colour, title):
    fig = px.line(
        table, x=x, y="Rate", color=colour, markers=True,
        hover_data={"Patients": True, "Rate": ":.1f"},
        category_orders={x: order_values(table[x], x), colour: order_values(table[colour], colour)},
        color_discrete_sequence=palette(table[colour].nunique()), labels=LABELS, title=title,
    )
    fig.update_xaxes(type="category")
    fig.update_layout(legend_title_text=LABELS.get(colour, colour))
    return style(fig)


def profile_table(data, everyone):
    rows = []
    for name, check in PROFILE_CHECKS.items():
        rows.append({"Characteristic": name, "Group": "Selected patients", "Percent": check(data).mean() * 100})
        if len(data) < len(everyone):
            rows.append({"Characteristic": name, "Group": "All patients", "Percent": check(everyone).mean() * 100})
    return pd.DataFrame(rows)


def factor_gaps(data, min_patients=30):
    rows = []
    for col, label in FACTORS.items():
        table = rate_table(data, col)
        table = table[table["Patients"] >= min_patients]
        if len(table) < 2:
            continue
        high, low = table.loc[table["Rate"].idxmax()], table.loc[table["Rate"].idxmin()]
        rows.append({
            "Factor": label,
            "Gap": high["Rate"] - low["Rate"],
            "Highest group": f"{high[col]} ({high['Rate']:.0f}%)",
            "Lowest group": f"{low[col]} ({low['Rate']:.0f}%)",
        })
    return pd.DataFrame(rows, columns=["Factor", "Gap", "Highest group", "Lowest group"]).sort_values("Gap")


def describe_group(data, age, gender, family):
    noun = "men" if gender == ["Male"] else "women" if gender == ["Female"] else "patients"
    parts = [noun]
    if tuple(age) != (math.floor(data["Age"].min()), math.ceil(data["Age"].max())):
        parts.append(f"aged {age[0]}–{age[1]}")
    if family == ["Yes"]:
        parts.append("with a family history")
    elif family == ["No"]:
        parts.append("without a family history")
    return " ".join(parts), noun


def explain(how, shows, means, caution):
    st.caption(how)
    st.markdown(shows)
    st.success(f"**Why it matters for the clinic:** {means}")
    st.caption(f"⚠️ **Be careful:** {caution}")


def sidebar_filters(data):
    age_min, age_max = math.floor(data["Age"].min()), math.ceil(data["Age"].max())
    defaults = {"age": (age_min, age_max), "gender": ["Female", "Male"], "family": ["No", "Yes"]}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    st.sidebar.header("Choose a patient group")
    st.sidebar.caption("Filters change the Data Overview and Explore Patterns tabs. "
                       "Key Findings always use all 5,000 patients.")
    age = st.sidebar.slider("Age range", age_min, age_max, key="age")
    gender = st.sidebar.multiselect("Gender", defaults["gender"], key="gender")
    family = st.sidebar.multiselect("Family history of hypertension", defaults["family"], key="family")
    st.sidebar.button("Reset filters", on_click=lambda: st.session_state.update(defaults), width="stretch")

    selected = data[data["Age"].between(*age) & data["Gender"].isin(gender) & data["Family_History_HTN"].isin(family)]
    st.sidebar.metric("Patients selected", f"{len(selected):,} of {len(data):,}")
    group, noun = describe_group(data, age, gender, family)
    group = f"all {len(selected):,} patients" if len(selected) == len(data) else f"the {len(selected):,} {group}"
    st.sidebar.caption(f"Showing **{group}**.")
    return selected, group, noun


def show_overview(selected, everyone, group, noun, gaps):
    st.subheader("What is our patient population like?")
    overall = everyone["Hypertension_Code"].mean() * 100
    rate = selected["Hypertension_Code"].mean() * 100
    is_subset = len(selected) < len(everyone)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Patients", f"{len(selected):,}")
    c2.metric("With hypertension", f"{rate:.0f}%",
              f"{rate - overall:+.0f} pts vs all" if is_subset else None, delta_color="inverse")
    c3.metric("Median age", f"{selected['Age'].median():.0f}")
    c4.metric("Women", f"{selected['Gender'].eq('Female').mean() * 100:.0f}%")
    c5.metric("Family history", f"{selected['Family_History_HTN'].eq('Yes').mean() * 100:.0f}%")
    st.caption(f"Ages {selected['Age'].min():.0f} to {selected['Age'].max():.0f}. "
               f"For context, about 1 in 3 UK adults has hypertension (NHS England, 2022); "
               f"this clinic's overall rate is {overall:.0f}%.")
    if not gaps.empty:
        best = gaps.iloc[-1]
        st.markdown(f"**Biggest difference in this group:** {best['Factor'].lower()} "
                    f"(highest {best['Highest group']}, lowest {best['Lowest group']}). "
                    "See **Explore Patterns** for every factor.")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(selected, x="Age", color="Hypertension", nbins=36, barmode="stack",
                           color_discrete_map=HTN_COLOURS, category_orders={"Hypertension": ["No", "Yes"]},
                           labels=LABELS, title="Age of patients, with and without hypertension")
        fig.update_yaxes(title="Number of patients")
        st.plotly_chart(style(fig), width="stretch", key="chart_1")
        st.caption(f"Shows the ages of {group}. Blue = {noun} without hypertension, red = {noun} with "
                   f"hypertension. The red share grows with age.")
    with right:
        table = rate_table(selected, "Age_Group")
        st.plotly_chart(rate_bar(table, "Age_Group", "Hypertension rate by age group", rate), width="stretch", key="chart_2")
        st.caption(f"Each bar = % of {group} in that age group who have hypertension. Dashed line = their "
                   f"average ({rate:.0f}%); thin lines show how certain each rate is.")

    profile = profile_table(selected, everyone)
    fig = px.bar(profile, x="Percent", y="Characteristic", color="Group", barmode="group", orientation="h",
                 color_discrete_map={"Selected patients": BLUE, "All patients": "#C9C9C9"},
                 text=profile["Percent"].map("{:.0f}%".format),
                 category_orders={"Characteristic": list(PROFILE_CHECKS)[::-1],
                                  "Group": ["Selected patients", "All patients"]},
                 labels={"Percent": "% of patients", "Characteristic": ""},
                 title="How common is each risk factor in this group?")
    fig.update_traces(textposition="outside")
    fig.update_xaxes(range=[0, 100])
    fig.update_layout(showlegend=is_subset, legend_title_text="")
    st.plotly_chart(style(fig, height=520), width="stretch", key="chart_3")
    top = profile[profile["Group"] == "Selected patients"].nlargest(2, "Percent")["Characteristic"].str.lower().tolist()
    st.caption(f"Blue = % of {group} with each risk factor"
               + ("; grey = all 5,000 patients for comparison. " if is_subset else ". ")
               + f"The most common are {top[0]} and {top[1]}.")

    with st.expander("Data quality: what was cleaned and why it matters"):
        st.markdown(
            "- **5,000 patients, 18 original variables.** No duplicate records and no impossible values were found.\n"
            "- **Missing values** were filled rather than deleted, so no patients were lost. "
            "Filled values are estimates, so alcohol results in particular should be read with caution.\n"
            "- **Blood pressure readings are not used as risk factors.** Hypertension in this dataset is defined "
            "directly from the BP category (every Stage 1 and Stage 2 patient is 'Yes'), so using BP to explain "
            "hypertension would be circular.\n"
            "- **New grouped variables** use standard clinical cut-offs (WHO BMI groups, waist 102 cm men / 88 cm women, "
            "glucose 100 and 126 mg/dL, cholesterol 200 and 240 mg/dL, short sleep under 6 hours).\n"
            "- **No scaling** was applied, so every value is shown in its real clinical unit."
        )
        st.dataframe(DATA_QUALITY, hide_index=True, width="stretch")
        st.caption("How many values were missing in each column before cleaning and how each gap was filled. "
                   "Filling instead of deleting kept all 5,000 patients.")

    with st.expander("Summary statistics for the selected patients"):
        stats = selected[list(MEASUREMENTS)].describe().T.round(1)
        stats.index = [MEASUREMENTS[c] for c in stats.index]
        st.dataframe(stats, width="stretch")
        st.caption(f"Typical values for {group}: mean = average, 50% = median, min/max = lowest/highest. "
                   "All values are in real clinical units.")

def finding_age(data):
    table = rate_table(data, "Age_Group")
    st.plotly_chart(rate_bar(table, "Age_Group", "Hypertension rate rises steadily with age",
                             data["Hypertension_Code"].mean() * 100), width="stretch", key="chart_4")
    explain(
        "Each bar = % of patients in that age group with hypertension. Dashed line = clinic average; thin lines show certainty.",
        f"The rate climbs from {table['Rate'].iloc[0]:.0f}% in 18–39 year olds to {table['Rate'].iloc[-1]:.0f}% "
        f"in patients aged 70+. The steepest rises happen after 50.",
        "Age is the strongest single factor, so it should be considered first when looking at any other pattern. "
        "But a rate of almost 1 in 6 even in the youngest group shows that younger adults should not be ignored.",
        "This is a snapshot of different people at different ages, not the same people followed over time.",
    )


def finding_salt_family(data):
    table = rate_table(data, ["Salt_Intake", "Family_History_HTN"])
    st.plotly_chart(grouped_bar(table, "Salt_Intake", "Family_History_HTN",
                                "Salt intake and family history together"), width="stretch", key="chart_5")
    pivot = table.pivot(index="Salt_Intake", columns="Family_History_HTN", values="Rate")
    rise_no = pivot.loc["Very High", "No"] - pivot.loc["Low", "No"]
    rise_yes = pivot.loc["Very High", "Yes"] - pivot.loc["Low", "Yes"]
    explain(
        "Blue = patients without a family history, red = with one. A taller bar means a higher hypertension rate.",
        f"From low to very high salt, the rate rises by {rise_no:.0f} points for patients without a family history, "
        f"but by {rise_yes:.0f} points for those with one. Patients with both a family history and very high salt "
        f"have a rate of {pivot.loc['Very High', 'Yes']:.0f}%, the highest of any group in the analysis.",
        "Salt seems to matter more when hypertension runs in the family. When time is short, salt-reduction "
        "advice could be prioritised for patients with a family history.",
        "Salt intake is self-reported in broad categories, not measured.",
    )


def finding_waist(data):
    subset = data[data["BMI_Category"].isin(["Overweight", "Obese"])]
    table = rate_table(subset, ["BMI_Category", "High_Waist"])
    st.plotly_chart(grouped_bar(table, "BMI_Category", "High_Waist",
                                "Same BMI group, different waist size"), width="stretch", key="chart_6")
    r_waist = data["Waist_Circumference_cm"].corr(data["Hypertension_Code"])
    r_bmi = data["BMI"].corr(data["Hypertension_Code"])
    pivot = table.pivot(index="BMI_Category", columns="High_Waist", values="Rate")
    explain(
        "Blue = normal waist, red = high waist, compared within the same BMI group.",
        f"Waist size is more closely linked to hypertension (r = {r_waist:.2f}) than BMI (r = {r_bmi:.2f}). "
        f"Among obese patients, those with a high waist have a {pivot.loc['Obese', 'Yes']:.0f}% rate compared with "
        f"{pivot.loc['Obese', 'No']:.0f}% for those without.",
        "Two patients with the same BMI can carry different risk depending on where they carry fat. "
        "A tape measure adds useful information to BMI at almost no cost.",
        "Men have larger waists and more hypertension, so part of this link reflects gender. "
        "Sex-specific waist limits were used to reduce this.",
    )


def finding_stress(data):
    table = rate_table(data, ["Age_Group", "Stress_Level"])
    st.plotly_chart(rate_lines(table, "Age_Group", "Stress_Level",
                               "Stress and hypertension within each age group"), width="stretch", key="chart_7")
    young = table[table["Age_Group"] == "18-39"].set_index("Stress_Level")["Rate"]
    explain(
        "Each line is one stress level (darker = more stress). A higher point means more hypertension at that age.",
        f"In every age group, patients with very high stress have the highest rate. Even among 18–39 year olds, "
        f"the rate is {young['Very High']:.0f}% with very high stress compared with {young['Low']:.0f}% with low stress.",
        "Because the pattern holds within each age group, it is not just an age effect. "
        "Asking about stress and sleep at check-ups may help find patients at higher risk.",
        "Stress is self-reported, and quieter patients may under-report it.",
    )


def finding_habits(data):
    table = rate_table(data, "Habit_Count")
    table["Habit_Count_Label"] = table["Habit_Count"] + "<br>(n=" + table["Patients"].astype(str) + ")"
    fig = rate_bar(table, "Habit_Count", "Unhealthy habits add up", data["Hypertension_Code"].mean() * 100)
    fig.update_xaxes(tickvals=table["Habit_Count"], ticktext=table["Habit_Count_Label"],
                     title="Number of unhealthy habits (salt, inactivity, heavy alcohol, smoking, stress, short sleep)")
    st.plotly_chart(fig, width="stretch", key="chart_8")
    ages = data.groupby("Habit_Count")["Age"].mean()
    explain(
        "Each bar = patients with that many unhealthy habits (n = group size). Dashed line = clinic average.",
        f"The rate rises with every extra habit: {table['Rate'].iloc[0]:.0f}% with none, "
        f"{table.set_index('Habit_Count').loc['2', 'Rate']:.0f}% with two and "
        f"{table.set_index('Habit_Count').loc['4', 'Rate']:.0f}% with four. Average age is similar for every count "
        f"({ages.min():.0f}–{ages.max():.0f} years), so this is not explained by age.",
        "Counting habits needs no blood test, so it is a quick way to see which groups of patients carry the most "
        "lifestyle risk and would benefit most from lifestyle advice.",
        "This is a description of groups, not a score for individual patients. Each habit is weighted equally and "
        "the 5+ group is small.",
    )


def finding_smoking(data):
    table = rate_table(data, ["Age_Group", "Smoking_Status"])
    st.plotly_chart(rate_lines(table, "Age_Group", "Smoking_Status",
                               "Smoking and hypertension within each age group"), width="stretch", key="chart_9")
    ages = data.groupby("Smoking_Status")["Age"].mean()
    explain(
        "Each line is one smoking group (darker = current smokers). Compare lines within the same age group.",
        f"Overall, former smokers ({rate_of(data, 'Smoking_Status', 'Former'):.0f}%) look worse than current smokers "
        f"({rate_of(data, 'Smoking_Status', 'Current'):.0f}%). But former smokers are older on average "
        f"({ages['Former']:.0f} vs {ages['Current']:.0f} years). Within younger age groups, current smokers have the highest rates.",
        "This is an important lesson for reading any chart in this app: a simple comparison can mislead when another "
        "factor (here, age) is mixed in. Quitting smoking is not linked to more hypertension.",
        "Some age groups have few current smokers, so their rates are less certain.",
    )


FINDINGS = {
    "1. Age": finding_age,
    "2. Salt + family history": finding_salt_family,
    "3. Waist vs BMI": finding_waist,
    "4. Stress": finding_stress,
    "5. Habits add up": finding_habits,
    "6. Smoking puzzle": finding_smoking,
}


def show_findings(everyone):
    st.subheader("Key findings from the analysis")
    st.caption(f"These findings use all {len(everyone):,} patients so they match the analysis report. "
               "Pick a finding to see the evidence.")
    choice = st.radio("Finding", list(FINDINGS), horizontal=True, label_visibility="collapsed")
    FINDINGS[choice](everyone)


def show_explorer(selected, group, noun, gaps):
    average = selected["Hypertension_Code"].mean() * 100

    st.subheader("Which factors matter most for the selected patients?")
    if gaps.empty:
        st.info("This group is too small to rank factors (each group needs at least 30 patients). Widen the filters.")
    else:
        fig = px.bar(gaps, x="Gap", y="Factor", orientation="h", text=gaps["Gap"].map("{:.0f} pts".format),
                     hover_data={"Highest group": True, "Lowest group": True, "Gap": ":.1f"},
                     labels={"Gap": "Difference between highest and lowest group (percentage points)", "Factor": ""},
                     title="Difference in hypertension rate across the groups of each factor")
        fig.update_traces(marker_color=BLUE, textposition="outside")
        st.plotly_chart(style(fig, height=500), width="stretch", key="chart_10")
        best = gaps.iloc[-1]
        st.caption(f"For {group}: a longer bar means that factor separates high- and low-rate groups more. "
                   f"Biggest here is {best['Factor'].lower()}: highest group {best['Highest group']}, "
                   f"lowest {best['Lowest group']}.")

    st.divider()
    st.subheader("Explore one risk factor")
    c1, c2 = st.columns(2)
    factor = c1.selectbox("Risk factor", list(FACTORS), index=3, format_func=FACTORS.get)
    split_options = ["None"] + [c for c in FACTORS if c != factor]
    split = c2.selectbox("Compare across", split_options,
                         format_func=lambda c: "Nothing (single chart)" if c == "None" else FACTORS[c])

    if split == "None":
        table = rate_table(selected, factor)
        st.plotly_chart(rate_bar(table, factor, f"Hypertension rate by {FACTORS[factor].lower()}", average),
                        width="stretch", key="chart_11")
        high, low = table.loc[table["Rate"].idxmax()], table.loc[table["Rate"].idxmin()]
        st.caption(f"Each bar = % of {group} in that group with hypertension; dashed line = their average "
                   f"({average:.0f}%). Highest: {high[factor]} ({high['Rate']:.0f}%), lowest: {low[factor]} ({low['Rate']:.0f}%).")
    else:
        table = rate_table(selected, [factor, split])
        st.plotly_chart(grouped_bar(table, factor, split,
                                    f"{FACTORS[factor]} compared across {FACTORS[split].lower()}"),
                        width="stretch", key="chart_12")
        levels = order_values(table[split], split)
        colours = (f"Blue = {levels[0]}, red = {levels[1]}." if len(levels) == 2
                   else f"Lighter to darker = {levels[0]} to {levels[-1]}.")
        st.caption(f"Bars are {FACTORS[factor].lower()} groups for {group}; colours are {FACTORS[split].lower()}. "
                   f"{colours} If one colour climbs faster, the two factors may make each other worse.")

    small = table[table["Patients"] < 30]
    if not small.empty:
        st.warning(f"{len(small)} group(s) have fewer than 30 patients. Treat their rates with caution.")

    with st.expander("See the numbers"):
        shown = table.drop(columns=["Label"]).rename(columns={**LABELS, "Cases": "With hypertension",
                                                              "Low": "95% CI low", "High": "95% CI high"})
        st.dataframe(shown.round(1), hide_index=True, width="stretch")
        st.caption("Patients = group size, 'With hypertension' = number of cases, rate = % with hypertension. "
                   "95% CI = the range the true rate is likely to fall within.")
        st.download_button("Download this table (CSV)", shown.round(1).to_csv(index=False),
                           file_name=f"hypertension_by_{factor.lower()}.csv", mime="text/csv")

    st.divider()
    st.subheader("Compare a measurement")
    c1, c2 = st.columns(2)
    measure = c1.selectbox("Measurement", list(MEASUREMENTS), index=2, format_func=MEASUREMENTS.get)
    by_gender = c2.toggle("Split by gender", value=measure == "Waist_Circumference_cm")
    fig = px.box(selected, x="Gender" if by_gender else "Hypertension", y=measure, color="Hypertension",
                 color_discrete_map=HTN_COLOURS, category_orders=ORDERS, labels=LABELS, points=False,
                 title=f"{MEASUREMENTS[measure]}: patients with and without hypertension")
    st.plotly_chart(style(fig), width="stretch", key="chart_13")
    means = selected.groupby("Hypertension")[measure].median()
    name = MEASUREMENTS[measure].split(" (")[0].lower()
    medians = (f" Median {name}: {means['No']:.1f} without vs {means['Yes']:.1f} with hypertension."
               if {"No", "Yes"} <= set(means.index) else "")
    st.caption(f"Blue box = {noun} without hypertension, red = {noun} with it"
               + (", shown for each gender" if by_gender else "")
               + f". The line in each box is the median.{medians}")

def show_about():
    st.subheader("How to use this tool")
    st.markdown(
        "1. **Data Overview** – understand who is in the dataset and how common each risk factor is.\n"
        "2. **Key Findings** – the six most important patterns from the analysis, each explained in plain language.\n"
        "3. **Explore Patterns** – use the sidebar to choose a patient group (for example, men under 50), "
        "then see which factors matter most for them."
    )
    st.subheader("What this tool is not")
    st.error(
        "This tool does not diagnose hypertension or predict risk for an individual patient. "
        "It shows patterns across groups of patients. Diagnosis must follow proper blood pressure measurement "
        "and clinical guidance (NICE, 2026)."
    )
    st.subheader("Limitations")
    st.markdown(
        "- **Links, not causes.** The data is a single snapshot, so it shows which factors go together with "
        "hypertension, not what causes it.\n"
        "- **Factors overlap.** Older patients, men and people with several unhealthy habits often appear in the "
        "same groups, so one factor can make another look stronger or weaker (see the smoking finding).\n"
        "- **Self-reported lifestyle data.** Salt, stress, alcohol and activity are self-reported in broad "
        "categories, which may be inaccurate.\n"
        "- **Filled values.** About 27% of alcohol values and under 4% of other values were missing and were filled "
        "with estimates.\n"
        "- **Small groups.** Some combinations contain few patients. The app warns when a group has fewer than "
        "30 patients and shows confidence intervals.\n"
        "- **One clinic.** Results may not apply to other populations."
    )
    st.subheader("References")
    st.markdown(
        "- British Heart Foundation (2026) *High blood pressure – causes and symptoms*. Available at: https://www.bhf.org.uk/informationsupport/risk-factors/high-blood-pressure\n"
        "- NHS England (2022) *Health Survey for England, 2021 part 1*. Available at: https://digital.nhs.uk/data-and-information/publications/statistical/health-survey-for-england/2021\n"
        "- NICE (2026) *Hypertension in adults: diagnosis and management (NG136)*. Available at: https://www.nice.org.uk/guidance/ng136\n"
        "- World Health Organization (2026) *Obesity and overweight*. Available at: https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight"
    )


def main():
    st.set_page_config(page_title="Hypertension Risk Factor Explorer", page_icon="🩺", layout="wide")
    everyone = load_data()
    selected, group, noun = sidebar_filters(everyone)

    st.title("🩺 Hypertension Risk Factor Explorer")
    st.markdown("An educational tool for practice nurses and GPs to understand which patient characteristics "
                "are linked to hypertension in this clinic's population. It shows patterns across groups, "
                "not a diagnosis for any individual patient.")

    overview, findings, explore, about = st.tabs(
        ["📊 Data Overview", "💡 Key Findings", "🔍 Explore Patterns", "ℹ️ About & Limitations"])

    with findings:
        show_findings(everyone)
    with about:
        show_about()
    if selected.empty:
        for tab in (overview, explore):
            with tab:
                st.error("No patients match these filters. Please widen your selection or press Reset filters.")
        return
    gaps = factor_gaps(selected)
    with overview:
        show_overview(selected, everyone, group, noun, gaps)
    with explore:
        show_explorer(selected, group, noun, gaps)


main()
