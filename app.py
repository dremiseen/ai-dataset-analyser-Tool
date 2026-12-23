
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


def generate_rule_based_insights(df: pd.DataFrame) -> list[str]:
    insights = []

    if df.empty:
        return ["The dataset is empty."]

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        top_col = missing.index[0]
        insights.append(
            f"Data quality issue: '{top_col}' has the most missing values ({int(missing.iloc[0])})."
        )

    dupes = int(df.duplicated().sum())
    if dupes > 0:
        insights.append(f"There are {dupes} duplicate rows that may need reviewing.")

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        means = numeric_df.mean(numeric_only=True).sort_values(ascending=False)
        insights.append(
            f"The highest-average numeric field is '{means.index[0]}' with an average of {means.iloc[0]:,.2f}."
        )

        stds = numeric_df.std(numeric_only=True).sort_values(ascending=False)
        insights.append(
            f"'{stds.index[0]}' appears to be the most variable numeric field, suggesting larger swings in performance."
        )

    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
    if categorical_cols:
        col = categorical_cols[0]
        top_value = df[col].astype(str).value_counts(dropna=False).index[0]
        top_count = int(df[col].astype(str).value_counts(dropna=False).iloc[0])
        insights.append(
            f"The most common value in '{col}' is '{top_value}' ({top_count} records)."
        )

    if "sales" in df.columns and "profit" in df.columns:
        sales = pd.to_numeric(df["sales"], errors="coerce")
        profit = pd.to_numeric(df["profit"], errors="coerce")
        margin = (profit.sum() / sales.sum()) if sales.sum() else 0
        insights.append(f"Estimated overall profit margin is {margin:.1%}.")

    if "annual_revenue" in df.columns and "status" in df.columns:
        revenue_by_status = (
            df.groupby("status", dropna=False)["annual_revenue"]
            .mean()
            .sort_values(ascending=False)
        )
        if not revenue_by_status.empty:
            insights.append(
                f"'{revenue_by_status.index[0]}' members have the highest average annual revenue (£{revenue_by_status.iloc[0]:,.2f})."
            )

    if "spend" in df.columns and "revenue" in df.columns:
        spend = pd.to_numeric(df["spend"], errors="coerce")
        revenue = pd.to_numeric(df["revenue"], errors="coerce")
        valid = spend.notna() & revenue.notna() & (spend != 0)
        if valid.any():
            roas = (revenue[valid].sum() / spend[valid].sum())
            insights.append(f"Estimated return on ad spend (ROAS) is {roas:.2f}x.")

    return insights[:6]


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

st.subheader("Rule-based insights")
for ins in insights:
    st.write(f"- {ins}")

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
if st.button("Ask AI about this dataset"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        answer = ask_llm(summary_text, question)
        st.write(answer)
