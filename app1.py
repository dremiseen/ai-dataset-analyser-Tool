
import os
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


st.set_page_config(page_title="AI Dataset Analyst", layout="wide")


def load_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Please upload a CSV or Excel file.")


def basic_profile(df: pd.DataFrame) -> dict:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
        "missing_by_column": df.isna().sum().sort_values(ascending=False),
    }


# added function
def generate_rule_based_insights(df: pd.DataFrame) -> list[str]:
    insights = []

    if df.empty:
        return ["The dataset is empty."]

    # Missing values
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        top_col = missing.index[0]
        insights.append(
            f"Data quality issue: '{top_col}' has the most missing values ({int(missing.iloc[0])})."
        )

    # Duplicates
    dupes = int(df.duplicated().sum())
    if dupes > 0:
        insights.append(f"There are {dupes} duplicate rows that may need reviewing.")
    else:
        insights.append("No duplicate rows were found in the dataset.")

    # Numeric patterns
    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        means = numeric_df.mean(numeric_only=True).sort_values(ascending=False)
        insights.append(
            f"The highest-average numeric field is '{means.index[0]}' with an average of {means.iloc[0]:,.2f}."
        )

        stds = numeric_df.std(numeric_only=True).sort_values(ascending=False)
        insights.append(
            f"'{stds.index[0]}' is the most variable numeric field, which may indicate inconsistent performance or outliers."
        )

    # Categorical patterns
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
    if categorical_cols:
        col = categorical_cols[0]
        top_value = df[col].astype(str).value_counts(dropna=False).index[0]
        top_count = int(df[col].astype(str).value_counts(dropna=False).iloc[0])
        insights.append(
            f"The most common value in '{col}' is '{top_value}' with {top_count} records."
        )

    # Retail-specific
    if "sales" in df.columns and "profit" in df.columns:
        sales = pd.to_numeric(df["sales"], errors="coerce")
        profit = pd.to_numeric(df["profit"], errors="coerce")
        if sales.sum() != 0:
            margin = profit.sum() / sales.sum()
            insights.append(f"Estimated overall profit margin is {margin:.1%}.")

    # Membership-specific
    if "annual_revenue" in df.columns and "status" in df.columns:
        revenue_by_status = (
            df.groupby("status", dropna=False)["annual_revenue"]
            .mean()
            .sort_values(ascending=False)
        )
        if not revenue_by_status.empty:
            insights.append(
                f"'{revenue_by_status.index[0]}' members generate the highest average annual revenue (£{revenue_by_status.iloc[0]:,.2f})."
            )

    # Marketing-specific
    if "spend" in df.columns and "revenue" in df.columns:
        spend = pd.to_numeric(df["spend"], errors="coerce")
        revenue = pd.to_numeric(df["revenue"], errors="coerce")
        valid = spend.notna() & revenue.notna() & (spend != 0)
        if valid.any():
            roas = revenue[valid].sum() / spend[valid].sum()
            insights.append(f"Estimated return on ad spend (ROAS) is {roas:.2f}x.")

    return insights[:8]

#New function added
def generate_business_recommendations(df: pd.DataFrame) -> list[str]:
    recommendations = []

    # General checks
    missing_total = int(df.isna().sum().sum())
    if missing_total > 0:
        recommendations.append(
            "Review missing values before making business decisions, especially in the most incomplete columns."
        )

    if int(df.duplicated().sum()) > 0:
        recommendations.append(
            "Investigate duplicate rows to avoid inaccurate reporting or double counting."
        )

    # Retail dataset logic
    if "sales" in df.columns and "profit" in df.columns:
        recommendations.append(
            "Focus on the products, regions, or channels generating the highest sales and profit, and investigate low-performing combinations."
        )
        recommendations.append(
            "Track profit margin regularly so growth in sales does not hide poor profitability."
        )

    # Membership dataset logic
    if "engagement_score" in df.columns and "renewal_probability" in df.columns:
        recommendations.append(
            "Identify low-engagement members early and target them with retention or re-engagement actions."
        )
        recommendations.append(
            "Compare engagement score against renewal probability to spot members at risk of churn."
        )

    # Marketing dataset logic
    if "spend" in df.columns and "revenue" in df.columns:
        recommendations.append(
            "Shift budget toward campaigns or channels with stronger return on ad spend and review underperforming activity."
        )
        recommendations.append(
            "Monitor conversion rates closely to understand whether weak performance comes from poor traffic quality or poor conversion."
        )

    # Fallback if very generic data
    if not recommendations:
        recommendations.append(
            "Review the highest-performing categories and compare them against weaker areas to identify where action is needed most."
        )
        recommendations.append(
            "Address data quality issues first so any trends or conclusions are reliable."
        )

    return recommendations[:6]


def ask_llm(summary_text: str, user_question: str | None = None) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        fallback = (
            "AI mode is not active yet. Add your OPENAI_API_KEY to enable live AI summaries.\n\n"
            "For now, use the rule-based insights shown on screen. "
            "You can still upload files, inspect columns, view charts, and ask questions once the API key is added."
        )
        if user_question:
            fallback += f"\n\nYour question was: {user_question}"
        return fallback

    client = OpenAI(api_key=api_key)

    prompt = f"""
You are a business-focused data analyst assistant.
Use the dataset summary below to produce a concise, practical answer.

DATASET SUMMARY:
{summary_text}

USER QUESTION:
{user_question or "Give a short executive summary with top insights, data quality issues, and recommended next steps."}

Write in plain English.
Avoid making up facts not supported by the summary.
"""
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt,
    )
    return response.output_text


def make_summary_text(df: pd.DataFrame, profile: dict, insights: list[str]) -> str:
    lines = [
        f"Rows: {profile['rows']}",
        f"Columns: {profile['columns']}",
        f"Missing cells: {profile['missing_cells']}",
        f"Duplicate rows: {profile['duplicate_rows']}",
        f"Numeric columns: {', '.join(profile['numeric_columns']) or 'None'}",
        f"Categorical columns: {', '.join(profile['categorical_columns']) or 'None'}",
        "Top rule-based insights:",
    ]
    lines.extend([f"- {ins}" for ins in insights])
    return "\n".join(lines)

def answer_business_question(question: str, insights: list[str], recommendations: list[str]) -> str:
    q = question.lower()

    if "stand out" in q or "insight" in q:
        return "Here are the main things that stand out:\n\n" + "\n".join([f"- {x}" for x in insights[:4]])

    if "recommend" in q or "improve" in q or "next" in q:
        return "Here are the main recommendations:\n\n" + "\n".join([f"- {x}" for x in recommendations[:4]])

    if "data quality" in q or "missing" in q or "duplicate" in q:
        quality_points = [x for x in insights if "missing" in x.lower() or "duplicate" in x.lower()]
        if quality_points:
            return "Main data quality findings:\n\n" + "\n".join([f"- {x}" for x in quality_points])
        return "No major data quality issues were detected."

    return (
        "I do not have full AI question-answering enabled yet, but based on the current analysis:\n\n"
        + "\n".join([f"- {x}" for x in insights[:2]])
        + "\n\n"
        + "\n".join([f"- {x}" for x in recommendations[:2]])
    )

st.title("AI Dataset Analyst")
st.caption("Upload a CSV or Excel file, profile the data, visualise patterns, and generate simple AI-ready summaries.")

with st.sidebar:
    st.header("Upload data")
    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx", "xls"])

    st.header("Built-in sample files")
    st.markdown(
        """
        Starter sample files are included in the `data/` folder:
        - `retail_sales.csv`
        - `membership_events.csv`
        - `marketing_performance.csv`
        """
    )

if uploaded_file is None:
    st.info("Upload one of your sample files to get started.")
    st.stop()

try:
    df = load_file(uploaded_file)
except Exception as e:
    st.error(str(e))
    st.stop()

profile = basic_profile(df)
insights = generate_rule_based_insights(df)
summary_text = make_summary_text(df, profile, insights)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", profile["rows"])
col2.metric("Columns", profile["columns"])
col3.metric("Missing Cells", profile["missing_cells"])
col4.metric("Duplicate Rows", profile["duplicate_rows"])

st.subheader("Dataset preview")

show_all = st.checkbox("Show full dataset")

if show_all:
    st.dataframe(df, use_container_width=True)
else:
    st.dataframe(df.head(20), use_container_width=True)

st.subheader("Column types")
dtype_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values})
st.dataframe(dtype_df, use_container_width=True)

st.subheader("Missing values by column")
missing_df = profile["missing_by_column"].reset_index()
missing_df.columns = ["column", "missing_count"]
st.dataframe(missing_df, use_container_width=True)

st.subheader("Key insights")
for ins in insights:
    st.write(f"- {ins}")

recommendations = generate_business_recommendations(df)

st.subheader("Business recommendations")
for rec in recommendations:
    st.write(f"- {rec}")
    
    st.subheader("Management questions")

col_a, col_b, col_c = st.columns(3)

with col_a:
    if st.button("What stands out?"):
        for ins in insights[:3]:
            st.write(f"- {ins}")

with col_b:
    if st.button("Generate business recommendations"):
        for rec in recommendations:
            st.write(f"- {rec}")

with col_c:
    if st.button("What should management do next?"):
        next_steps = [
            "Review the main data quality issues first.",
            "Focus attention on the highest-performing and lowest-performing areas.",
            "Use the trends shown here to guide follow-up analysis and decision-making."
        ]
        for step in next_steps:
            st.write(f"- {step}")

numeric_cols = profile["numeric_columns"]
cat_cols = profile["categorical_columns"]

st.subheader("Visual exploration")

if numeric_cols:
    selected_num = st.selectbox("Pick a numeric column for a histogram", numeric_cols)
    fig, ax = plt.subplots()
    df[selected_num].dropna().plot(kind="hist", bins=20, ax=ax)
    ax.set_title(f"Distribution of {selected_num}")
    ax.set_xlabel(selected_num)
    st.pyplot(fig)

if cat_cols:
    selected_cat = st.selectbox("Pick a categorical column for a bar chart", cat_cols)
    top_counts = df[selected_cat].astype(str).value_counts(dropna=False).head(10)
    fig2, ax2 = plt.subplots()
    top_counts.plot(kind="bar", ax=ax2)
    ax2.set_title(f"Top values in {selected_cat}")
    ax2.set_xlabel(selected_cat)
    ax2.set_ylabel("Count")
    st.pyplot(fig2)

if len(numeric_cols) >= 2:
    st.subheader("Correlation matrix")
    corr = df[numeric_cols].corr(numeric_only=True)
    st.dataframe(corr, use_container_width=True)

st.subheader("AI summary")
if st.button("Generate executive summary"):
    ai_text = ask_llm(summary_text)
    st.write(ai_text)

st.subheader("Ask questions about the dataset")
question = st.text_input("Example: What stands out most in this dataset?")

if st.button("Answer question"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        response = answer_business_question(question, insights, recommendations)
        st.write(response)
