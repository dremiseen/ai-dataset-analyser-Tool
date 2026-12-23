"""
AI Dataset Analyst — app2.py
Powered by Claude (Anthropic) via the Anthropic API.
Run:  streamlit run app2.py
Set:  ANTHROPIC_API_KEY in a .env file (see .env.example)
"""

import os
from datetime import date
from io import BytesIO
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Read ANTHROPIC_API_KEY from a local .env file (see .env.example)
load_dotenv()

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import streamlit_authenticator as stauth
    import yaml
    from yaml.loader import SafeLoader
except ImportError:
    stauth = None

try:
    from pdf_export import build_pdf_report
except ImportError:
    build_pdf_report = None

try:
    from anomaly_detection import run_anomaly_detection, anomaly_summary_text
except ImportError:
    run_anomaly_detection = None
    anomaly_summary_text = None

from safe_query import UnsafeQuery, run_safe_query

MODEL = "claude-haiku-5-5"

# Limits that keep the cost of a shared demo under control
MAX_QUESTIONS_PER_SESSION = 20
MAX_QUESTIONS_PER_DAY = 200

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Dataset Analyst",
    page_icon="📊",
    layout="wide",
)

# ─────────────────────────────────────────────
# AUTHENTICATION SETUP
# ─────────────────────────────────────────────
def load_auth_config():
    # Use private accounts if set up, otherwise the demo accounts
    folder = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(folder, "auth_config.yaml")
    if not os.path.exists(config_path):
        config_path = os.path.join(folder, "auth_config.example.yaml")
    if not os.path.exists(config_path):
        return None
    with open(config_path) as f:
        return yaml.load(f, Loader=SafeLoader)


def run_login(config: dict):
    """Render the login form and return the authenticator object."""
    authenticator = stauth.Authenticate(
        credentials=config["credentials"],
        cookie_name=config["cookie"]["name"],
        cookie_key=config["cookie"]["key"],
        cookie_expiry_days=config["cookie"]["expiry_days"],
        auto_hash=False,
    )
    return authenticator


# ── Load config and authenticate ──
auth_config = load_auth_config()

if stauth is None:
    st.error("streamlit-authenticator is not installed. Run: pip install streamlit-authenticator")
    st.stop()

if auth_config is None:
    st.error("auth_config.yaml not found. Make sure it is in the same folder as app2.py")
    st.stop()

authenticator = run_login(auth_config)

# Render login widget
authenticator.login(location="main")

# Check authentication status
auth_status = st.session_state.get("authentication_status")
auth_name   = st.session_state.get("name", "")
auth_user   = st.session_state.get("username", "")

if auth_status is False:
    st.error("❌ Incorrect username or password. Please try again.")
    st.stop()

if auth_status is None:
    st.markdown(
        """
        <div style='text-align:center; padding: 2rem 0 1rem 0;'>
            <h2 style='color:#1A2E4A'>📊 AI Dataset Analyst</h2>
            <p style='color:#6B7280'>Enter your credentials above to access the platform.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "**Default accounts for testing:**\n\n"
        "| Username | Password | Role |\n"
        "|---|---|---|\n"
        "| admin | admin123 | Admin |\n"
        "| analyst | analyst123 | Analyst |\n"
        "| viewer | viewer123 | Viewer |"
    )
    st.stop()

# ─────────────────────────────────────────────
# SESSION STATE  (only reached when logged in)
# ─────────────────────────────────────────────
# Resolve role once and store in session state
user_role = auth_config["credentials"]["usernames"].get(auth_user, {}).get("role", "viewer")
st.session_state["user_role"] = user_role
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_queries" not in st.session_state:
    st.session_state.chat_queries = {}
if "last_file_name" not in st.session_state:
    st.session_state.last_file_name = None
if "sqlite_table" not in st.session_state:
    st.session_state.sqlite_table = None
if "sqlite_tmp_path" not in st.session_state:
    st.session_state.sqlite_tmp_path = None


# ─────────────────────────────────────────────
# FILE LOADING
# ─────────────────────────────────────────────
import sqlite3
import tempfile

def get_sqlite_tables(uploaded_file) -> list[str]:
    """Write SQLite file to a temp file and return its table names."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    uploaded_file.seek(0)  # reset for possible re-read
    conn = sqlite3.connect(tmp_path)
    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    return tables, tmp_path


def load_sqlite_table(tmp_path: str, table_name: str) -> pd.DataFrame:
    """Load a specific table from a SQLite file into a DataFrame."""
    conn = sqlite3.connect(tmp_path)
    df = pd.read_sql_query(f"SELECT * FROM '{table_name}'", conn)
    conn.close()
    return df


def load_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith((".db", ".sqlite")):
        raise ValueError("SQLite files are handled separately — use load_sqlite_table().")
    raise ValueError("Please upload a CSV, Excel, or SQLite file.")


# ─────────────────────────────────────────────
# DATA PROFILING
# ─────────────────────────────────────────────
def basic_profile(df: pd.DataFrame) -> dict:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    numeric_stats = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s):
            numeric_stats[col] = {
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
            }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": round(df.isna().sum().sum() / df.size * 100, 1),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": numeric_cols,
        "categorical_columns": cat_cols,
        "missing_by_column": df.isna().sum().sort_values(ascending=False),
        "numeric_stats": numeric_stats,
        "column_dtypes": df.dtypes.astype(str).to_dict(),
    }


# ─────────────────────────────────────────────
# RULE-BASED INSIGHTS
# ─────────────────────────────────────────────
def generate_rule_based_insights(df: pd.DataFrame) -> list[str]:
    insights = []

    if df.empty:
        return ["The dataset is empty — nothing to analyse."]

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        top_col = missing.index[0]
        insights.append(
            f"Data quality: '{top_col}' has the most missing values ({int(missing.iloc[0])} cells, "
            f"{int(missing.iloc[0]) / len(df) * 100:.1f}% of rows)."
        )
    else:
        insights.append("Data quality: No missing values detected — clean dataset.")

    dupes = int(df.duplicated().sum())
    if dupes > 0:
        insights.append(f"There are {dupes} duplicate rows that may skew totals or averages.")
    else:
        insights.append("No duplicate rows found.")

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        means = numeric_df.mean(numeric_only=True).sort_values(ascending=False)
        insights.append(
            f"Highest-average numeric field: '{means.index[0]}' (avg {means.iloc[0]:,.2f})."
        )
        stds = numeric_df.std(numeric_only=True).sort_values(ascending=False)
        insights.append(
            f"Most variable field: '{stds.index[0]}' (std dev {stds.iloc[0]:,.2f}) — "
            "may indicate outliers or inconsistent performance."
        )

    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    if cat_cols:
        col = cat_cols[0]
        vc = df[col].astype(str).value_counts(dropna=False)
        insights.append(
            f"Most common value in '{col}': '{vc.index[0]}' ({int(vc.iloc[0])} records, "
            f"{int(vc.iloc[0]) / len(df) * 100:.1f}%)."
        )

    if "sales" in df.columns and "profit" in df.columns:
        sales = pd.to_numeric(df["sales"], errors="coerce")
        profit = pd.to_numeric(df["profit"], errors="coerce")
        if sales.sum():
            margin = profit.sum() / sales.sum()
            insights.append(f"Retail: overall profit margin is {margin:.1%}.")

    if "engagement_score" in df.columns and "renewal_probability" in df.columns:
        low_eng = (df["engagement_score"] < 40).sum()
        if low_eng:
            insights.append(
                f"Membership: {low_eng} members have low engagement scores (<40) — potential churn risk."
            )

    if "annual_revenue" in df.columns and "status" in df.columns:
        rev_by_status = (
            df.groupby("status", dropna=False)["annual_revenue"]
            .mean()
            .sort_values(ascending=False)
        )
        if not rev_by_status.empty:
            insights.append(
                f"Membership: '{rev_by_status.index[0]}' members have the highest avg annual revenue "
                f"(£{rev_by_status.iloc[0]:,.2f})."
            )

    if "spend" in df.columns and "revenue" in df.columns:
        spend = pd.to_numeric(df["spend"], errors="coerce")
        revenue = pd.to_numeric(df["revenue"], errors="coerce")
        valid = spend.notna() & revenue.notna() & (spend != 0)
        if valid.any():
            roas = revenue[valid].sum() / spend[valid].sum()
            insights.append(f"Marketing: estimated ROAS is {roas:.2f}x.")

    if "ctr" in df.columns:
        avg_ctr = pd.to_numeric(df["ctr"], errors="coerce").mean()
        insights.append(f"Marketing: average click-through rate is {avg_ctr:.2%}.")

    return insights[:10]


# ─────────────────────────────────────────────
# BUSINESS RECOMMENDATIONS
# ─────────────────────────────────────────────
def generate_business_recommendations(df: pd.DataFrame, profile: dict) -> list[str]:
    recs = []

    if profile["missing_cells"] > 0:
        recs.append(
            f"Address the {profile['missing_cells']} missing values "
            f"({profile['missing_pct']}% of all cells) before drawing conclusions."
        )

    if profile["duplicate_rows"] > 0:
        recs.append(
            f"Investigate {profile['duplicate_rows']} duplicate rows — remove or explain them to avoid inflated totals."
        )

    if "sales" in df.columns and "profit" in df.columns:
        recs.append("Segment sales and profit by product, region, and channel to find the best-performing combinations.")
        recs.append("Set a minimum acceptable profit margin threshold and flag any rows below it automatically.")

    if "engagement_score" in df.columns and "renewal_probability" in df.columns:
        recs.append("Build a churn risk filter: surface members with low engagement AND low renewal probability.")
        recs.append("Run a targeted re-engagement campaign for the bottom quartile of engagement scores.")

    if "spend" in df.columns and "revenue" in df.columns:
        recs.append("Reallocate marketing budget toward the campaigns and sources with the highest ROAS.")
        recs.append("Set a minimum ROAS threshold (e.g. 2.0x) and pause any campaigns that fall below it.")

    if not recs:
        recs.append("Review the highest and lowest performing rows to identify what separates them.")
        recs.append("Fix any data quality issues before presenting this data to stakeholders.")

    return recs[:6]


# ─────────────────────────────────────────────
# SUMMARY TEXT
# ─────────────────────────────────────────────
def make_summary_text(df: pd.DataFrame, profile: dict, insights: list[str]) -> str:
    lines = [
        f"Dataset shape: {profile['rows']} rows × {profile['columns']} columns",
        f"Missing cells: {profile['missing_cells']} ({profile['missing_pct']}%)",
        f"Duplicate rows: {profile['duplicate_rows']}",
        f"Numeric columns: {', '.join(profile['numeric_columns']) or 'None'}",
        f"Categorical columns: {', '.join(profile['categorical_columns']) or 'None'}",
        "",
        "Numeric stats (mean / median / std / min / max):",
    ]
    for col, stats in profile.get("numeric_stats", {}).items():
        lines.append(
            f"  {col}: mean={stats['mean']}, median={stats['median']}, "
            f"std={stats['std']}, min={stats['min']}, max={stats['max']}"
        )
    lines.append("")
    lines.append("Key rule-based insights:")
    lines.extend([f"  - {ins}" for ins in insights])
    lines.append("")
    lines.append("First 5 rows sample:")
    lines.append(df.head(5).to_string(index=False))
    return "\n".join(lines)


# ─────────────────────────────────────────────
# PANDAS QUERY EXECUTOR
# ─────────────────────────────────────────────
def run_pandas_query(df: pd.DataFrame, query_code: str) -> str:
    try:
        result = run_safe_query(df, query_code)
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return "No rows matched that query."
            return result.to_string(index=True, max_rows=50)[:8000]
        if isinstance(result, pd.Series):
            if result.empty:
                return "No results."
            return result.to_string(max_rows=50)[:8000]
        return str(result)[:8000]
    except UnsafeQuery as e:
        return f"Blocked for safety: {e}."
    except Exception as e:
        return f"Query error: {e}"


# ─────────────────────────────────────────────
# CLAUDE API
# ─────────────────────────────────────────────
def _get_client():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or anthropic is None:
        return None, None
    return anthropic.Anthropic(api_key=api_key), api_key


def _reply_text(response) -> str:
    """Join the text parts of a reply (it can contain other block types)."""
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return text or "Claude could not answer that. Please try rewording the question."


@st.cache_resource
def _daily_usage() -> dict:
    return {"day": None, "count": 0}


def _question_allowed() -> bool:
    """Count this question and check it against the session and daily limits."""
    usage = _daily_usage()
    today = date.today()
    if usage["day"] != today:
        usage["day"], usage["count"] = today, 0
    asked = st.session_state.get("questions_asked", 0)
    if asked >= MAX_QUESTIONS_PER_SESSION or usage["count"] >= MAX_QUESTIONS_PER_DAY:
        return False
    st.session_state["questions_asked"] = asked + 1
    usage["count"] += 1
    return True


def ask_claude(
    summary_text: str,
    user_question: str,
    chat_history: list[dict],
    executive_mode: bool = False,
    df: pd.DataFrame = None,
) -> tuple[str, str | None]:
    client, api_key = _get_client()
    if client is None:
        return (
            "⚠️ **Claude AI is not active.**\n\n"
            "To enable it:\n"
            "- Install the package: `pip install anthropic`\n"
            "- Set your key: `export ANTHROPIC_API_KEY=your_key_here`\n\n"
            "The rule-based insights and recommendations above are still fully available.",
            None,
        )

    if not _question_allowed():
        return "⚠️ This demo has reached its question limit. Please try again later.", None

    user_question = user_question[:1000]
    summary_text = summary_text[:20000]

    # ── Executive summary mode ──
    if executive_mode:
        system = f"""You are a sharp, business-focused data analyst assistant.
Use the dataset summary below to write a concise executive summary.
Structure: brief intro, top 3 insights, data quality issues, 2-3 recommended next steps.
Write in plain English.

DATASET SUMMARY:
{summary_text}
"""
        try:
            response = client.messages.create(
                model=MODEL,
                thinking={"type": "disabled"},
                max_tokens=1500,
                system=system,
                messages=[{"role": "user", "content": "Give me the executive summary."}],
            )
            return _reply_text(response), None
        except Exception as e:
            return f"❌ Claude API error: {e}", None

    # ── Build schema for Claude ──
    schema_lines = ["Column name → dtype → sample values"]
    if df is not None:
        for col in df.columns:
            sample = df[col].dropna().head(3).tolist()
            schema_lines.append(f"  {col} ({df[col].dtype}): {sample}")
    schema_text = "\n".join(schema_lines)[:20000]

    # ── Step 1: Decide ANSWER or QUERY ──
    step1_system = f"""You are a data analyst assistant. The user has uploaded a dataset.
You have two tools available:
  A) Answer from the dataset summary (for general, statistical, or qualitative questions)
  B) Write a pandas query on the real dataframe `df` (for specific row/value lookups)

DATASET SUMMARY:
{summary_text}

DATAFRAME SCHEMA:
{schema_text}

Rules:
- If the question can be answered from the summary, reply with:
  ANSWER: <your answer here>
- If the question needs actual rows or specific values from the data, reply with ONLY:
  QUERY: <single-line pandas expression using `df`, e.g. df[df['profit'] < 5]>
- The pandas expression must be a single line that can be passed to eval().
- Do not use markdown, code blocks, or explanation — just ANSWER: or QUERY: followed by the content.
- Use simple read-only pandas methods such as groupby, agg, sort_values, head and str.contains.
  Do not use lambda, apply, query, eval, merge, list comprehensions or anything that reads or writes files.
- Column names are case-sensitive. Use the exact names from the schema.
"""

    try:
        step1 = client.messages.create(
            model=MODEL,
            thinking={"type": "disabled"},
            max_tokens=800,
            system=step1_system,
            messages=[{"role": "user", "content": user_question}],
        )
        step1_text = _reply_text(step1)
    except Exception as e:
        return f"❌ Claude API error (step 1): {e}", None

    # ── Direct answer ──
    if step1_text.startswith("ANSWER:"):
        return step1_text[len("ANSWER:"):].strip(), None

    # ── Pandas query path ──
    if step1_text.startswith("QUERY:") and df is not None:
        query_code = step1_text[len("QUERY:"):].strip()
        query_result = run_pandas_query(df, query_code)

        step2_system = f"""You are a data analyst assistant.
The user asked a question about their dataset.
A pandas query was run on the actual data and returned the result below.
Use the result to give a clear, plain-English answer.
Be specific — mention actual values, product names, counts, etc. from the result.
Do not just describe what the query does — answer the user's question directly.

DATASET SUMMARY:
{summary_text}
"""
        step2_user = (
            f"User question: {user_question}\n\n"
            f"Pandas query used: {query_code}\n\n"
            f"Query result:\n{query_result}\n\n"
            "Now answer the user's question in plain English based on the actual data above."
        )

        # Strip any extra keys from history before sending to API
        clean_history = [{"role": m["role"], "content": m["content"]} for m in chat_history[-10:]]

        try:
            step2 = client.messages.create(
                model=MODEL,
                thinking={"type": "disabled"},
                max_tokens=1500,
                system=step2_system,
                messages=clean_history + [{"role": "user", "content": step2_user}],
            )
            return _reply_text(step2), query_code
        except Exception as e:
            return f"❌ Claude API error (step 2): {e}", query_code

    return step1_text, None


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.title("📊 AI Dataset Analyst")
st.caption(f"Welcome back, **{auth_name}** · Upload a file · Profile the data · Visualise patterns · Chat with Claude")

with st.sidebar:
    # ── User info + logout ──
    user_role = st.session_state.get("user_role", "viewer")
    st.markdown(
        f"""
        <div style='background:#1A2E4A; padding:12px 14px; border-radius:8px; margin-bottom:12px;'>
            <p style='color:#CBD5E1; font-size:12px; margin:0'>Logged in as</p>
            <p style='color:white; font-weight:bold; font-size:15px; margin:0'>{auth_name}</p>
            <p style='color:#4F8BF9; font-size:11px; margin:0'>Role: {user_role.capitalize()}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    authenticator.logout("🚪 Logout", location="sidebar")
    st.divider()

    st.header("⬆️ Upload data")
    uploaded_file = st.file_uploader(
        "Choose a file to analyse",
        type=["csv", "xlsx", "xls", "db", "sqlite"],
        help="Supports CSV, Excel (.xlsx/.xls), and SQLite databases (.db/.sqlite)"
    )
    st.divider()
    st.header("🗂 Sample data")
    sample_name = st.selectbox(
        "No file to hand? Try one of these:",
        ["retail_sales.csv", "membership_events.csv", "marketing_performance.csv", "sample_database.db"],
        index=None,
        placeholder="Choose a sample",
        disabled=user_role == "viewer",
    )
    if uploaded_file is None and sample_name:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), sample_name), "rb") as f:
            uploaded_file = BytesIO(f.read())
        uploaded_file.name = sample_name
    st.divider()
    st.header("🤖 AI status")
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key and anthropic:
        st.success("Claude AI active ✓")
    else:
        st.warning("Claude AI not connected")
        st.caption("Set ANTHROPIC_API_KEY to enable live AI features.")

# ── Role-based upload restriction ──
if user_role == "viewer":
    st.warning(
        "👁 **Viewer access** — you can view results once an Analyst or Admin loads a file in this session. "
        "You cannot upload files yourself."
    )
    st.stop()

if uploaded_file is None:
    st.info("👈 Upload a file or choose sample data in the sidebar to get started.")
    st.stop()

if uploaded_file.name != st.session_state.last_file_name:
    st.session_state.chat_history = []
    st.session_state.chat_queries = {}
    st.session_state.last_file_name = uploaded_file.name
    st.session_state.sqlite_table = None
    st.session_state.sqlite_tmp_path = None

# ── SQLite: table selector ──
is_sqlite = uploaded_file.name.lower().endswith((".db", ".sqlite"))

if is_sqlite:
    try:
        tables, tmp_path = get_sqlite_tables(uploaded_file)
        st.session_state.sqlite_tmp_path = tmp_path
    except Exception as e:
        st.error(f"Could not read SQLite file: {e}")
        st.stop()

    if not tables:
        st.error("No tables found in this SQLite database.")
        st.stop()

    st.info(f"📦 SQLite database detected — {len(tables)} table(s) found.")
    selected_table = st.selectbox(
        "Choose a table to analyse:",
        options=tables,
        index=0,
        key="sqlite_table_selector",
    )

    try:
        df = load_sqlite_table(tmp_path, selected_table)
        st.success(f"Loaded table **{selected_table}** — {len(df):,} rows × {len(df.columns)} columns")
    except Exception as e:
        st.error(f"Could not load table '{selected_table}': {e}")
        st.stop()
else:
    try:
        df = load_file(uploaded_file)
    except Exception as e:
        st.error(str(e))
        st.stop()

profile = basic_profile(df)
insights = generate_rule_based_insights(df)
recommendations = generate_business_recommendations(df, profile)
summary_text = make_summary_text(df, profile, insights)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{profile['rows']:,}")
col2.metric("Columns", profile["columns"])
col3.metric("Missing Cells", f"{profile['missing_cells']:,}", f"{profile['missing_pct']}%")
col4.metric("Duplicate Rows", profile["duplicate_rows"])

st.divider()

# Build tab list based on role
_tab_labels = ["📋 Data Preview", "🔍 Data Quality", "💡 Insights", "📈 Charts",
               "🚨 Anomaly Detection", "🤖 Ask Claude", "📄 Export PDF"]
if user_role == "admin":
    _tab_labels.append("⚙️ Admin Panel")

_tabs = st.tabs(_tab_labels)
tab_preview  = _tabs[0]
tab_quality  = _tabs[1]
tab_insights = _tabs[2]
tab_charts   = _tabs[3]
tab_anomaly  = _tabs[4]
tab_ai       = _tabs[5]
tab_export   = _tabs[6]
tab_admin    = _tabs[7] if user_role == "admin" else None

# ─── TAB 1: Preview ───────────────────────────────────────────
with tab_preview:
    show_all = st.checkbox("Show all rows")
    st.dataframe(df if show_all else df.head(20), use_container_width=True)
    st.subheader("Column types")
    dtype_df = pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values})
    st.dataframe(dtype_df, use_container_width=True)

# ─── TAB 2: Data Quality ──────────────────────────────────────
with tab_quality:
    st.subheader("Missing values by column")
    missing_df = profile["missing_by_column"].reset_index()
    missing_df.columns = ["Column", "Missing Count"]
    missing_df["Missing %"] = (missing_df["Missing Count"] / len(df) * 100).round(1)
    st.dataframe(missing_df, use_container_width=True)

    if profile["numeric_stats"]:
        st.subheader("Numeric column statistics")
        stats_records = [{"Column": col, **stats} for col, stats in profile["numeric_stats"].items()]
        st.dataframe(pd.DataFrame(stats_records), use_container_width=True)

# ─── TAB 3: Insights ──────────────────────────────────────────
with tab_insights:
    st.subheader("🔎 Key insights")
    for ins in insights:
        st.write(f"- {ins}")

    st.divider()

    st.subheader("✅ Business recommendations")
    for rec in recommendations:
        st.write(f"- {rec}")

    st.divider()

    st.subheader("⚡ Quick answers for management")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        if st.button("What stands out most?"):
            st.write("**Top findings:**")
            for ins in insights[:3]:
                st.write(f"- {ins}")

    with col_b:
        if st.button("What should we fix first?"):
            quality_items = [x for x in insights if "missing" in x.lower() or "duplicate" in x.lower()]
            priority = quality_items if quality_items else recommendations[:2]
            st.write("**Priority actions:**")
            for item in priority:
                st.write(f"- {item}")

    with col_c:
        if st.button("What should management do next?"):
            st.write("**Recommended next steps:**")
            for rec in recommendations[:3]:
                st.write(f"- {rec}")

# ─── TAB 4: Charts ────────────────────────────────────────────
with tab_charts:
    numeric_cols = profile["numeric_columns"]
    cat_cols = profile["categorical_columns"]

    if numeric_cols:
        st.subheader("Histogram — numeric distribution")
        selected_num = st.selectbox("Pick a numeric column", numeric_cols, key="hist_sel")
        fig, ax = plt.subplots(figsize=(8, 4))
        df[selected_num].dropna().plot(kind="hist", bins=25, ax=ax, color="#4F8BF9", edgecolor="white")
        ax.set_title(f"Distribution of {selected_num}", fontsize=13)
        ax.set_xlabel(selected_num)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)

    if cat_cols:
        st.subheader("Bar chart — categorical breakdown")
        selected_cat = st.selectbox("Pick a categorical column", cat_cols, key="bar_sel")
        top_counts = df[selected_cat].astype(str).value_counts(dropna=False).head(10)
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        top_counts.plot(kind="bar", ax=ax2, color="#4F8BF9", edgecolor="white")
        ax2.set_title(f"Top values in {selected_cat}", fontsize=13)
        ax2.set_ylabel("Count")
        plt.xticks(rotation=30, ha="right")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        st.pyplot(fig2)

    if len(numeric_cols) >= 2:
        st.subheader("Correlation matrix")
        corr = df[numeric_cols].corr(numeric_only=True)
        st.dataframe(corr.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)

# ─── TAB 5: Anomaly Detection ─────────────────────────────────
with tab_anomaly:
    st.subheader("🚨 Anomaly & Outlier Detection")
    st.caption(
        "Automatically scans every numeric column using IQR, Z-Score, and business rules "
        "to surface suspicious values, impossible figures, and statistical outliers."
    )

    if st.button("🔍 Run Anomaly Scan"):
        with st.spinner("Scanning for anomalies..."):
            anomaly_results = run_anomaly_detection(df)
            st.session_state.anomaly_results = anomaly_results

    if "anomaly_results" not in st.session_state:
        st.info("Click **Run Anomaly Scan** to analyse your dataset.")
    else:
        r = st.session_state.anomaly_results

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Total Anomalies",    r.total_anomalies)
        a2.metric("Affected Rows",      r.affected_rows)
        a3.metric("Affected Columns",   r.affected_columns)
        a4.metric("🔴 High Severity",   r.severity_counts["High"])
        a5.metric("🟡 Medium Severity", r.severity_counts["Medium"])

        if r.total_anomalies == 0:
            st.success("✅ No anomalies detected — your dataset looks clean.")
        else:
            st.divider()

            severity_filter = st.multiselect(
                "Filter by severity",
                options=["High", "Medium", "Low"],
                default=["High", "Medium"],
            )
            method_filter = st.multiselect(
                "Filter by detection method",
                options=["Business Rule", "IQR", "Z-Score"],
                default=["Business Rule", "IQR", "Z-Score"],
            )

            filtered = [
                a for a in r.anomalies
                if a.severity in severity_filter and a.method in method_filter
            ]

            if filtered:
                st.subheader(f"Flagged anomalies ({len(filtered)} shown)")

                rows = []
                for a in filtered:
                    rows.append({
                        "Row": a.row_index,
                        "Column": a.column,
                        "Value": a.value,
                        "Method": a.method,
                        "Severity": a.severity,
                        "Reason": a.reason,
                    })

                anomaly_df = pd.DataFrame(rows)

                def colour_severity(val):
                    if val == "High":
                        return "background-color: #FEE2E2; color: #991B1B"
                    if val == "Medium":
                        return "background-color: #FEF9C3; color: #713F12"
                    return "background-color: #DCFCE7; color: #14532D"

                styled = anomaly_df.style.map(colour_severity, subset=["Severity"])
                st.dataframe(styled, use_container_width=True)

                st.divider()
                st.subheader("Anomalies by column")
                col_series = pd.Series(r.column_counts).sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(8, 3))
                col_series.plot(kind="bar", ax=ax, color="#EF4444", edgecolor="white")
                ax.set_ylabel("Anomaly count")
                ax.set_xlabel("")
                plt.xticks(rotation=30, ha="right")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                st.pyplot(fig)

                st.divider()
                st.subheader("Flagged rows (with anomaly count)")
                st.caption("These are the actual rows from your dataset that triggered at least one flag.")
                st.dataframe(r.flagged_df, use_container_width=True)

                csv_bytes = r.flagged_df.to_csv(index=True).encode("utf-8")
                st.download_button(
                    label="⬇️ Download flagged rows as CSV",
                    data=csv_bytes,
                    file_name=f"anomalies_{uploaded_file.name.rsplit('.', 1)[0]}.csv",
                    mime="text/csv",
                )

                st.divider()
                st.subheader("🤖 Ask Claude about these anomalies")
                anomaly_context = anomaly_summary_text(r)
                full_context = summary_text + "\n\n" + anomaly_context

                if st.button("What do these anomalies mean for the business?"):
                    with st.spinner("Claude is analysing..."):
                        answer, _ = ask_claude(
                            full_context,
                            "Based on the anomalies detected, what should the business investigate first and why?",
                            [], df=df,
                        )
                    st.write(answer)

                anomaly_question = st.text_input(
                    "Ask your own anomaly question:",
                    placeholder="e.g. Are the high-severity anomalies likely data errors or real events?",
                    key="anomaly_q",
                )
                if st.button("Ask Claude about anomalies ➜", key="ask_anomaly"):
                    if not anomaly_question.strip():
                        st.warning("Please type a question first.")
                    else:
                        with st.spinner("Claude is thinking..."):
                            answer, _ = ask_claude(full_context, anomaly_question, [], df=df)
                        st.write(answer)
            else:
                st.info("No anomalies match the selected filters.")

# ─── TAB 6: Ask Claude ────────────────────────────────────────
with tab_ai:
    st.subheader("🤖 Chat with Claude about your data")
    st.caption(
        "Claude can answer questions about the **actual data rows**, not just the summary. "
        "Ask about specific values, products, filters, comparisons, or trends."
    )
    if user_role == "viewer":
        st.warning("👁 **Viewer access** — Ask Claude is available to Analysts and Admins only.")
        st.stop()

    if st.button("📝 Generate executive summary"):
        with st.spinner("Claude is writing your summary..."):
            answer, _ = ask_claude(
                summary_text, "", st.session_state.chat_history,
                executive_mode=True, df=df
            )
        st.session_state.chat_history.append(
            {"role": "user", "content": "Give me an executive summary of this dataset."}
        )
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    st.divider()

    st.markdown("**💬 Try asking:**")
    starter_cols = st.columns(3)
    starters = [
        "Which column has missing values and how many?",
        "Which metric stands out most and why?",
        "Show me the top 5 rows by revenue.",
    ]
    for i, starter in enumerate(starters):
        with starter_cols[i]:
            if st.button(starter, key=f"starter_{i}"):
                with st.spinner("Claude is thinking..."):
                    answer, query_used = ask_claude(
                        summary_text, starter,
                        st.session_state.chat_history, df=df
                    )
                st.session_state.chat_history.append({"role": "user", "content": starter})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                if query_used:
                    idx = len(st.session_state.chat_history) - 1
                    st.session_state.chat_queries[idx] = query_used

    # Display chat history
    if st.session_state.chat_history:
        st.divider()
        for i, msg in enumerate(st.session_state.chat_history):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if st.session_state.chat_queries.get(i):
                    with st.expander("🔍 Pandas query used"):
                        st.code(st.session_state.chat_queries[i], language="python")

    st.divider()
    question = st.text_input(
        "Ask your own question:",
        placeholder="e.g. Which products had a profit margin below 20%?",
        key="user_question",
    )
    if st.button("Ask Claude ➜"):
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            with st.spinner("Claude is thinking..."):
                answer, query_used = ask_claude(
                    summary_text, question,
                    st.session_state.chat_history, df=df
                )
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            if query_used:
                idx = len(st.session_state.chat_history) - 1
                st.session_state.chat_queries[idx] = query_used
            st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑 Clear chat history"):
            st.session_state.chat_history = []
            st.session_state.chat_queries = {}
            st.rerun()

# ─── TAB 7: Export PDF ────────────────────────────────────────
with tab_export:
    st.subheader("📄 Export Report to PDF")
    st.write(
        "Download a branded PDF report containing the dataset overview, "
        "column stats, key insights, business recommendations, charts, and a data sample."
    )
    if user_role == "viewer":
        st.warning("👁 **Viewer access** — PDF export is available to Analysts and Admins only.")
        st.stop()

    include_ai = st.checkbox(
        "Include Claude AI executive summary in the PDF",
        value=bool(st.session_state.chat_history),
        help="If you have already generated an executive summary in the Ask Claude tab, it will be included.",
    )

    ai_summary_for_pdf = ""
    if include_ai:
        assistant_msgs = [
            m["content"] for m in st.session_state.chat_history if m["role"] == "assistant"
        ]
        if assistant_msgs:
            ai_summary_for_pdf = assistant_msgs[0]
            st.success("Claude summary found — will be included in the PDF.")
        else:
            st.info(
                "No Claude summary yet. Go to the **Ask Claude** tab and click "
                "'Generate executive summary' first, then come back here."
            )

    st.divider()

    if build_pdf_report is None:
        st.error("reportlab is not installed. Run:  pip install reportlab  then restart the app.")
    else:
        if st.button("📥 Generate & Download PDF"):
            with st.spinner("Building your PDF report..."):
                try:
                    pdf_bytes = build_pdf_report(
                        df=df,
                        profile=profile,
                        insights=insights,
                        recommendations=recommendations,
                        ai_summary=ai_summary_for_pdf,
                        file_name=uploaded_file.name,
                    )
                    st.download_button(
                        label="⬇️ Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"report_{uploaded_file.name.rsplit('.', 1)[0]}.pdf",
                        mime="application/pdf",
                    )
                    st.success("PDF ready — click the button above to download.")
                except Exception as e:
                    st.error(f"PDF generation failed: {e}")

# ─── ADMIN PANEL (admin role only) ────────────────────────────
if user_role == "admin" and tab_admin is not None:
    with tab_admin:
        st.subheader("⚙️ Admin Panel")
        st.caption("Manage users, view account details, and monitor access.")

        # ── User overview table ──
        st.markdown("### 👥 User Accounts")
        users_data = []
        for uname, uinfo in auth_config["credentials"]["usernames"].items():
            users_data.append({
                "Username":   uname,
                "Full Name":  uinfo.get("name", "—"),
                "Email":      uinfo.get("email", "—"),
                "Role":       uinfo.get("role", "viewer").capitalize(),
                "Status":     "✅ Active",
            })
        users_df = pd.DataFrame(users_data)

        # Colour-code roles
        def colour_role(val):
            if val == "Admin":
                return "background-color:#EDE9FE; color:#4C1D95"
            if val == "Analyst":
                return "background-color:#DBEAFE; color:#1E3A5F"
            return "background-color:#F3F4F6; color:#374151"

        styled_users = users_df.style.map(colour_role, subset=["Role"])
        st.dataframe(styled_users, use_container_width=True)

        st.divider()

        # ── How to add / remove users ──
        st.markdown("### ➕ Adding or Removing Users")
        st.info(
            "To add a new user, open **auth_config.yaml** and add a new block under `usernames:`\n\n"
            "```yaml\n"
            "    newusername:\n"
            "      name: Their Full Name\n"
            "      email: their@email.com\n"
            "      role: analyst\n"
            "      password: '<hashed_password>'\n"
            "```\n\n"
            "To generate a hashed password, run this in your terminal:\n\n"
            "```bash\n"
            "python3 -c \"import streamlit_authenticator as s; print(s.Hasher.hash('theirpassword'))\"\n"
            "```\n\n"
            "To remove a user, simply delete their block from the YAML file and restart the app."
        )

        st.divider()

        # ── Role permissions summary ──
        st.markdown("### 🔐 Role Permissions")
        perms = pd.DataFrame([
            {"Feature": "Upload files (CSV, Excel, SQLite)", "Admin": "✅", "Analyst": "✅", "Viewer": "❌"},
            {"Feature": "Data Preview & Quality tabs",       "Admin": "✅", "Analyst": "✅", "Viewer": "✅"},
            {"Feature": "Insights & Charts tabs",            "Admin": "✅", "Analyst": "✅", "Viewer": "✅"},
            {"Feature": "Anomaly Detection tab",             "Admin": "✅", "Analyst": "✅", "Viewer": "✅"},
            {"Feature": "Ask Claude (AI Q&A)",               "Admin": "✅", "Analyst": "✅", "Viewer": "❌"},
            {"Feature": "Export PDF report",                 "Admin": "✅", "Analyst": "✅", "Viewer": "❌"},
            {"Feature": "Admin Panel",                       "Admin": "✅", "Analyst": "❌", "Viewer": "❌"},
        ])

        def colour_tick(val):
            if val == "✅":
                return "color:#15803D; font-weight:bold"
            if val == "❌":
                return "color:#DC2626"
            return ""

        styled_perms = perms.style.map(colour_tick, subset=["Admin", "Analyst", "Viewer"])
        st.dataframe(styled_perms, use_container_width=True)

        st.divider()

        # ── Current session info ──
        st.markdown("### 📋 Current Session")
        col_s1, col_s2, col_s3 = st.columns(3)
        col_s1.metric("Logged In As", auth_name)
        col_s2.metric("Username",     auth_user)
        col_s3.metric("Role",         user_role.capitalize())