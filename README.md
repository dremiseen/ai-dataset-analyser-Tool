# AI Dataset Analyst

A web app that turns a spreadsheet or database into insights, charts and a PDF report, with a chat where you can ask Claude questions about the data. Built with Python, Streamlit, pandas and the Anthropic API.

## Features

- **Upload data** from CSV, Excel or SQLite
- **Data profile**: column types, missing values, duplicates and summary statistics
- **Insights and recommendations** from rule-based analysis, no API key needed
- **Charts**: histograms, bar charts and a correlation matrix
- **Anomaly detection** using IQR, Z-score and business rules, with severity levels
- **Ask Claude**: answers questions in plain English, running pandas queries when needed
- **PDF export** of the full report
- **Login with roles**: admin, analyst and viewer see different features

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app2.py
```

Demo logins:

| Username | Password | Role |
|---|---|---|
| admin | admin123 | Admin |
| analyst | analyst123 | Analyst |
| viewer | viewer123 | Viewer |

The demo logins work straight away. To use your own accounts, copy `auth_config.example.yaml` to `auth_config.yaml` and change the passwords and cookie key.

### Optional: turn on Claude

Copy `.env.example` to `.env` and add your own Anthropic API key. Everything except the AI answers works without one.

## Try it with the sample data

Choose one in the app's sidebar, or upload it yourself:

- `retail_sales.csv`
- `membership_events.csv`
- `marketing_performance.csv`
- `sample_database.db` (the same three tables in SQLite)

Some questions to ask:

- What are the biggest data quality issues?
- What business insight stands out first?
- What should a manager look at next?

## Project files

| File | Purpose |
|---|---|
| `app2.py` | The main app |
| `anomaly_detection.py` | Outlier and anomaly detection |
| `pdf_export.py` | PDF report builder |
| `safe_query.py` | Safety checks for AI-written queries |
| `app.py`, `app1.py` | Earlier versions, kept to show how the project developed |

## Security note

The chat feature runs pandas code written by the AI model. `safe_query.py` checks each query first and only allows read-only operations from an allowlist. The app also limits how many AI questions can be asked per session and per day.
