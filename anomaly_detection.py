"""
anomaly_detection.py — Outlier and anomaly detection for AI Dataset Analyst
Called from app2.py via:
    from anomaly_detection import run_anomaly_detection
    results = run_anomaly_detection(df)
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class AnomalyResult:
    """One flagged anomaly — a specific value in a specific row/column."""
    row_index: int
    column: str
    value: float | str
    method: str          # "IQR", "Z-Score", "Business Rule"
    reason: str          # human-readable explanation
    severity: str        # "High", "Medium", "Low"


@dataclass
class AnomalySummary:
    """Full output of the anomaly scan."""
    total_anomalies: int
    affected_rows: int
    affected_columns: int
    anomalies: list[AnomalyResult]
    column_counts: dict           # {col: count}
    severity_counts: dict         # {"High": n, "Medium": n, "Low": n}
    row_scores: pd.Series         # index=df index, value=anomaly count per row
    flagged_df: pd.DataFrame      # original rows that had at least one anomaly


# ── IQR detection ────────────────────────────────────────────────────────────

def _iqr_outliers(df: pd.DataFrame) -> list[AnomalyResult]:
    results = []
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 10:
            continue

        Q1  = series.quantile(0.25)
        Q3  = series.quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:
            continue

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        extreme_lower = Q1 - 3.0 * IQR
        extreme_upper = Q3 + 3.0 * IQR

        for idx in df.index:
            val = pd.to_numeric(df.at[idx, col], errors="coerce")
            if pd.isna(val):
                continue

            if val < extreme_lower or val > extreme_upper:
                severity = "High"
                direction = "far below" if val < extreme_lower else "far above"
            elif val < lower or val > upper:
                severity = "Medium"
                direction = "below" if val < lower else "above"
            else:
                continue

            results.append(AnomalyResult(
                row_index=idx,
                column=col,
                value=round(float(val), 4),
                method="IQR",
                reason=(
                    f"Value {val:,.4g} is {direction} the expected range "
                    f"[{lower:,.4g} – {upper:,.4g}] (IQR method)."
                ),
                severity=severity,
            ))

    return results


# ── Z-score detection ────────────────────────────────────────────────────────

def _zscore_outliers(df: pd.DataFrame, threshold: float = 3.0) -> list[AnomalyResult]:
    results = []
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        mean = series.mean()
        std  = series.std()
        if std == 0 or pd.isna(std):
            continue

        for idx in df.index:
            val = pd.to_numeric(df.at[idx, col], errors="coerce")
            if pd.isna(val):
                continue
            z = abs((val - mean) / std)
            if z >= threshold:
                severity = "High" if z >= 4.0 else "Medium"
                results.append(AnomalyResult(
                    row_index=idx,
                    column=col,
                    value=round(float(val), 4),
                    method="Z-Score",
                    reason=(
                        f"Z-score of {z:.2f} — value is {z:.1f} standard deviations "
                        f"from the mean ({mean:,.4g}). Threshold is {threshold}."
                    ),
                    severity=severity,
                ))

    return results


# ── Business rule checks ─────────────────────────────────────────────────────

def _business_rule_checks(df: pd.DataFrame) -> list[AnomalyResult]:
    results = []
    cols = [c.lower() for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    def orig(name):
        return col_map.get(name)

    # ── Negative values that should never be negative ──
    never_negative = ["sales", "revenue", "profit", "spend", "quantity",
                      "impressions", "clicks", "leads", "conversions",
                      "annual_revenue", "engagement_score"]
    for name in never_negative:
        if name in cols:
            c = orig(name)
            series = pd.to_numeric(df[c], errors="coerce")
            for idx in df.index:
                val = series.at[idx]
                if pd.notna(val) and val < 0:
                    results.append(AnomalyResult(
                        row_index=idx,
                        column=c,
                        value=round(float(val), 4),
                        method="Business Rule",
                        reason=f"'{c}' should never be negative — value is {val:,.4g}.",
                        severity="High",
                    ))

    # ── Profit > Sales (impossible margin) ──
    if "sales" in cols and "profit" in cols:
        s_col = orig("sales")
        p_col = orig("profit")
        sales  = pd.to_numeric(df[s_col], errors="coerce")
        profit = pd.to_numeric(df[p_col], errors="coerce")
        mask = (profit > sales) & sales.notna() & profit.notna() & (sales > 0)
        for idx in df.index[mask]:
            results.append(AnomalyResult(
                row_index=idx,
                column=p_col,
                value=round(float(profit.at[idx]), 4),
                method="Business Rule",
                reason=(
                    f"Profit ({profit.at[idx]:,.2f}) exceeds Sales ({sales.at[idx]:,.2f}) "
                    "— margin over 100% is not possible."
                ),
                severity="High",
            ))

    # ── Conversion rate > 100% ──
    if "conversion_rate" in cols:
        c = orig("conversion_rate")
        series = pd.to_numeric(df[c], errors="coerce")
        # handle both 0-1 and 0-100 scales
        scale = 100 if series.max() > 1 else 1
        for idx in df.index:
            val = series.at[idx]
            if pd.notna(val) and val > (1.0 if scale == 1 else 100.0):
                results.append(AnomalyResult(
                    row_index=idx,
                    column=c,
                    value=round(float(val), 4),
                    method="Business Rule",
                    reason=f"Conversion rate of {val} exceeds 100% — likely a data entry error.",
                    severity="High",
                ))

    # ── Zero spend but positive revenue (marketing) ──
    if "spend" in cols and "revenue" in cols:
        sp_col  = orig("spend")
        rev_col = orig("revenue")
        spend   = pd.to_numeric(df[sp_col], errors="coerce")
        revenue = pd.to_numeric(df[rev_col], errors="coerce")
        mask = (spend == 0) & (revenue > 0) & spend.notna() & revenue.notna()
        for idx in df.index[mask]:
            results.append(AnomalyResult(
                row_index=idx,
                column=sp_col,
                value=0,
                method="Business Rule",
                reason=(
                    f"Zero spend but revenue of {revenue.at[idx]:,.2f} — "
                    "either spend is missing or the attribution is wrong."
                ),
                severity="Medium",
            ))

    # ── Engagement score out of valid range (0–100) ──
    if "engagement_score" in cols:
        c = orig("engagement_score")
        series = pd.to_numeric(df[c], errors="coerce")
        for idx in df.index:
            val = series.at[idx]
            if pd.notna(val) and (val < 0 or val > 100):
                results.append(AnomalyResult(
                    row_index=idx,
                    column=c,
                    value=round(float(val), 4),
                    method="Business Rule",
                    reason=f"Engagement score {val} is outside the valid 0–100 range.",
                    severity="High",
                ))

    # ── Renewal probability out of 0–1 range ──
    if "renewal_probability" in cols:
        c = orig("renewal_probability")
        series = pd.to_numeric(df[c], errors="coerce")
        for idx in df.index:
            val = series.at[idx]
            if pd.notna(val) and (val < 0 or val > 1):
                results.append(AnomalyResult(
                    row_index=idx,
                    column=c,
                    value=round(float(val), 4),
                    method="Business Rule",
                    reason=f"Renewal probability {val} is outside the valid 0–1 range.",
                    severity="High",
                ))

    # ── Quantity = 0 on a sales row ──
    if "quantity" in cols and "sales" in cols:
        q_col = orig("quantity")
        s_col = orig("sales")
        qty   = pd.to_numeric(df[q_col], errors="coerce")
        sales = pd.to_numeric(df[s_col], errors="coerce")
        mask  = (qty == 0) & (sales > 0) & qty.notna() & sales.notna()
        for idx in df.index[mask]:
            results.append(AnomalyResult(
                row_index=idx,
                column=q_col,
                value=0,
                method="Business Rule",
                reason=(
                    f"Quantity is 0 but sales value is {sales.at[idx]:,.2f} — "
                    "quantity should be at least 1 if a sale occurred."
                ),
                severity="Medium",
            ))

    return results


# ── Deduplicate ───────────────────────────────────────────────────────────────

def _deduplicate(anomalies: list[AnomalyResult]) -> list[AnomalyResult]:
    """
    If IQR and Z-Score both flag the same row+column, keep only the
    higher-severity one (prefer Business Rule > High > Medium > Low).
    """
    severity_rank = {"High": 3, "Medium": 2, "Low": 1}
    method_rank   = {"Business Rule": 3, "IQR": 2, "Z-Score": 1}

    seen: dict[tuple, AnomalyResult] = {}
    for a in anomalies:
        key = (a.row_index, a.column)
        if key not in seen:
            seen[key] = a
        else:
            existing = seen[key]
            # prefer by severity first, then method
            if (severity_rank[a.severity], method_rank[a.method]) > \
               (severity_rank[existing.severity], method_rank[existing.method]):
                seen[key] = a
    return list(seen.values())


# ── Main entry point ──────────────────────────────────────────────────────────

def run_anomaly_detection(df: pd.DataFrame) -> AnomalySummary:
    """
    Run all anomaly checks and return a structured AnomalySummary.
    """
    all_anomalies: list[AnomalyResult] = []
    all_anomalies.extend(_iqr_outliers(df))
    all_anomalies.extend(_zscore_outliers(df))
    all_anomalies.extend(_business_rule_checks(df))
    all_anomalies = _deduplicate(all_anomalies)

    # Sort: severity desc, then row index asc
    severity_order = {"High": 0, "Medium": 1, "Low": 2}
    all_anomalies.sort(key=lambda a: (severity_order[a.severity], a.row_index))

    # Row scores — how many anomalies per row
    row_scores = pd.Series(0, index=df.index, dtype=int)
    for a in all_anomalies:
        row_scores[a.row_index] += 1

    # Column counts
    col_counts: dict[str, int] = {}
    for a in all_anomalies:
        col_counts[a.column] = col_counts.get(a.column, 0) + 1

    # Severity counts
    sev_counts = {"High": 0, "Medium": 0, "Low": 0}
    for a in all_anomalies:
        sev_counts[a.severity] += 1

    # Flagged rows dataframe
    flagged_indices = sorted({a.row_index for a in all_anomalies})
    flagged_df = df.loc[flagged_indices].copy() if flagged_indices else pd.DataFrame()
    if not flagged_df.empty:
        flagged_df.insert(0, "anomaly_count", row_scores[flagged_indices].values)

    return AnomalySummary(
        total_anomalies=len(all_anomalies),
        affected_rows=len(flagged_indices),
        affected_columns=len(col_counts),
        anomalies=all_anomalies,
        column_counts=col_counts,
        severity_counts=sev_counts,
        row_scores=row_scores,
        flagged_df=flagged_df,
    )


# ── Summary text for Claude ───────────────────────────────────────────────────

def anomaly_summary_text(summary: AnomalySummary) -> str:
    """
    Returns a plain-text description of anomalies to append to the Claude context.
    """
    if summary.total_anomalies == 0:
        return "Anomaly detection: no anomalies found."

    lines = [
        f"Anomaly detection results:",
        f"  Total anomalies flagged: {summary.total_anomalies}",
        f"  Affected rows: {summary.affected_rows}",
        f"  Affected columns: {summary.affected_columns}",
        f"  Severity breakdown: High={summary.severity_counts['High']}, "
        f"Medium={summary.severity_counts['Medium']}, Low={summary.severity_counts['Low']}",
        "",
        "Top anomalies (up to 10):",
    ]
    for a in summary.anomalies[:10]:
        lines.append(
            f"  [{a.severity}] Row {a.row_index}, '{a.column}': {a.reason}"
        )
    return "\n".join(lines)
