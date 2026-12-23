"""
pdf_export.py — PDF report generator for AI Dataset Analyst
Uses reportlab (Platypus) to produce a clean, multi-page report.
Called from app2.py via:
    from pdf_export import build_pdf_report
    pdf_bytes = build_pdf_report(df, profile, insights, recommendations, ai_summary)
"""

from io import BytesIO
from datetime import datetime

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — required inside Streamlit
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable,
    Image as RLImage,
)


# ── Colour palette ──────────────────────────────────────────────
DARK_BLUE   = colors.HexColor("#1A2E4A")
MID_BLUE    = colors.HexColor("#2C5F8A")
ACCENT      = colors.HexColor("#4F8BF9")
LIGHT_GREY  = colors.HexColor("#F5F7FA")
MID_GREY    = colors.HexColor("#9CA3AF")
WHITE       = colors.white
BLACK       = colors.HexColor("#1F2937")


# ── Style helpers ───────────────────────────────────────────────
def _build_styles():
    base = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "ReportTitle",
            fontName="Helvetica-Bold",
            fontSize=26,
            textColor=WHITE,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            fontName="Helvetica",
            fontSize=11,
            textColor=colors.HexColor("#CBD5E1"),
            alignment=TA_CENTER,
        ),
        "section": ParagraphStyle(
            "SectionHeader",
            fontName="Helvetica-Bold",
            fontSize=14,
            textColor=DARK_BLUE,
            spaceBefore=14,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="Helvetica",
            fontSize=10,
            textColor=BLACK,
            leading=15,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            fontName="Helvetica",
            fontSize=10,
            textColor=BLACK,
            leading=15,
            leftIndent=14,
            spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "Caption",
            fontName="Helvetica-Oblique",
            fontSize=8,
            textColor=MID_GREY,
            alignment=TA_CENTER,
        ),
        "kpi_label": ParagraphStyle(
            "KpiLabel",
            fontName="Helvetica",
            fontSize=8,
            textColor=MID_GREY,
            alignment=TA_CENTER,
        ),
        "kpi_value": ParagraphStyle(
            "KpiValue",
            fontName="Helvetica-Bold",
            fontSize=18,
            textColor=DARK_BLUE,
            alignment=TA_CENTER,
        ),
    }
    return styles


# ── Chart helpers ───────────────────────────────────────────────
def _make_histogram(df: pd.DataFrame, col: str, width_mm=80, height_mm=50) -> BytesIO:
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    df[col].dropna().plot(kind="hist", bins=20, ax=ax, color="#4F8BF9", edgecolor="white")
    ax.set_title(f"Distribution — {col}", fontsize=8, pad=4)
    ax.set_xlabel(col, fontsize=7)
    ax.tick_params(labelsize=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_bar_chart(df: pd.DataFrame, col: str, width_mm=80, height_mm=50) -> BytesIO:
    vc = df[col].astype(str).value_counts(dropna=False).head(8)
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    vc.plot(kind="bar", ax=ax, color="#4F8BF9", edgecolor="white")
    ax.set_title(f"Top values — {col}", fontsize=8, pad=4)
    ax.set_ylabel("Count", fontsize=7)
    ax.tick_params(labelsize=6)
    plt.xticks(rotation=30, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_corr_heatmap(df: pd.DataFrame, numeric_cols: list, width_mm=120, height_mm=80) -> BytesIO:
    corr = df[numeric_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    im = ax.imshow(corr.values, cmap="Blues", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right", fontsize=6)
    ax.set_yticklabels(corr.columns, fontsize=6)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=5, color="black")
    ax.set_title("Correlation Matrix", fontsize=8, pad=4)
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ── Header / Footer ─────────────────────────────────────────────
def _on_page(canvas, doc):
    """Draws a branded header bar and a footer on every page."""
    W, H = A4
    canvas.saveState()

    # Header bar (only page 1 gets a taller cover bar — handled separately)
    if doc.page > 1:
        canvas.setFillColor(DARK_BLUE)
        canvas.rect(0, H - 18 * mm, W, 18 * mm, fill=1, stroke=0)
        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(15 * mm, H - 11 * mm, "AI Dataset Analyst — Automated Report")
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(W - 15 * mm, H - 11 * mm, f"Page {doc.page}")

    # Footer line
    canvas.setStrokeColor(MID_GREY)
    canvas.setLineWidth(0.4)
    canvas.line(15 * mm, 12 * mm, W - 15 * mm, 12 * mm)
    canvas.setFillColor(MID_GREY)
    canvas.setFont("Helvetica", 7)
    canvas.drawString(15 * mm, 8 * mm, "Generated by AI Dataset Analyst")
    canvas.drawRightString(
        W - 15 * mm, 8 * mm,
        datetime.now().strftime("%d %B %Y, %H:%M")
    )
    canvas.restoreState()


# ── Main builder ────────────────────────────────────────────────
def build_pdf_report(
    df: pd.DataFrame,
    profile: dict,
    insights: list[str],
    recommendations: list[str],
    ai_summary: str = "",
    file_name: str = "dataset",
) -> bytes:
    """
    Build a PDF report and return it as bytes.

    Parameters
    ----------
    df               : the uploaded dataframe
    profile          : output of basic_profile()
    insights         : output of generate_rule_based_insights()
    recommendations  : output of generate_business_recommendations()
    ai_summary       : Claude's executive summary (empty string = skip section)
    file_name        : original uploaded file name (used in title)

    Returns
    -------
    bytes — the PDF file content, ready to pass to st.download_button()
    """
    buf = BytesIO()
    W, H = A4

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
    )

    S = _build_styles()
    story = []

    # ── Cover page ───────────────────────────────────────────────
    # We draw the cover banner in the story using a Table so it flows naturally
    cover_data = [[
        Paragraph("AI Dataset Analyst", S["title"]),
    ]]
    cover_table = Table(cover_data, colWidths=[W - 30 * mm])
    cover_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DARK_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 18),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(cover_table)
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(f"Dataset: {file_name}", S["subtitle"].clone(
        "sub2", textColor=DARK_BLUE, fontSize=11, alignment=TA_LEFT)))
    story.append(Paragraph(
        f"Report generated: {datetime.now().strftime('%d %B %Y at %H:%M')}",
        S["caption"],
    ))
    story.append(Spacer(1, 6 * mm))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    story.append(Spacer(1, 4 * mm))

    # ── KPI strip ────────────────────────────────────────────────
    story.append(Paragraph("Dataset Overview", S["section"]))

    kpi_items = [
        ("Rows", f"{profile['rows']:,}"),
        ("Columns", str(profile["columns"])),
        ("Missing Cells", f"{profile['missing_cells']:,}\n({profile['missing_pct']}%)"),
        ("Duplicate Rows", str(profile["duplicate_rows"])),
    ]

    kpi_cells = []
    for label, value in kpi_items:
        cell = [
            Paragraph(value, S["kpi_value"]),
            Paragraph(label, S["kpi_label"]),
        ]
        kpi_cells.append(cell)

    kpi_table = Table([kpi_cells], colWidths=[(W - 30 * mm) / 4] * 4)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), LIGHT_GREY),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("LINEAFTER",  (0, 0), (2, 0), 0.5, MID_GREY),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 5 * mm))

    # ── Column info ──────────────────────────────────────────────
    story.append(Paragraph("Column Summary", S["section"]))

    col_data = [["Column", "Type", "Missing", "Missing %"]]
    for col in df.columns:
        missing_n = int(df[col].isna().sum())
        missing_p = f"{missing_n / len(df) * 100:.1f}%"
        col_data.append([col, str(df[col].dtype), str(missing_n), missing_p])

    col_table = Table(col_data, colWidths=[70 * mm, 35 * mm, 30 * mm, 30 * mm])
    col_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  DARK_BLUE),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, LIGHT_GREY]),
        ("GRID",          (0, 0), (-1, -1), 0.3, MID_GREY),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]))
    story.append(col_table)
    story.append(Spacer(1, 5 * mm))

    # ── Numeric stats ────────────────────────────────────────────
    if profile.get("numeric_stats"):
        story.append(Paragraph("Numeric Column Statistics", S["section"]))

        stat_data = [["Column", "Mean", "Median", "Std Dev", "Min", "Max"]]
        for col, stats in profile["numeric_stats"].items():
            stat_data.append([
                col,
                f"{stats['mean']:,.2f}",
                f"{stats['median']:,.2f}",
                f"{stats['std']:,.2f}",
                f"{stats['min']:,.2f}",
                f"{stats['max']:,.2f}",
            ])

        col_w = (W - 30 * mm) / 6
        stat_table = Table(stat_data, colWidths=[col_w * 1.6] + [col_w * 0.88] * 5)
        stat_table.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  MID_BLUE),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, LIGHT_GREY]),
            ("GRID",          (0, 0), (-1, -1), 0.3, MID_GREY),
            ("ALIGN",         (1, 0), (-1, -1), "RIGHT"),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ]))
        story.append(stat_table)
        story.append(Spacer(1, 5 * mm))

    # ── Key insights ─────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Key Insights", S["section"]))
    for ins in insights:
        story.append(Paragraph(f"• {ins}", S["bullet"]))
    story.append(Spacer(1, 5 * mm))

    # ── Recommendations ──────────────────────────────────────────
    story.append(Paragraph("Business Recommendations", S["section"]))
    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", S["bullet"]))
    story.append(Spacer(1, 5 * mm))

    # ── AI Summary ───────────────────────────────────────────────
    if ai_summary and ai_summary.strip():
        story.append(HRFlowable(width="100%", thickness=0.5, color=ACCENT))
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("AI Executive Summary (Claude)", S["section"]))
        # Split into paragraphs on newlines
        for para in ai_summary.split("\n"):
            para = para.strip()
            if para:
                story.append(Paragraph(para, S["body"]))
        story.append(Spacer(1, 5 * mm))

    # ── Charts ───────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Data Visualisations", S["section"]))
    story.append(Spacer(1, 3 * mm))

    numeric_cols  = profile.get("numeric_columns", [])
    cat_cols      = profile.get("categorical_columns", [])
    chart_w_mm    = 85
    chart_h_mm    = 55

    # Pair charts side-by-side where possible
    chart_buffers = []

    # Histograms for first 4 numeric cols
    for col in numeric_cols[:4]:
        buf_img = _make_histogram(df, col, chart_w_mm, chart_h_mm)
        chart_buffers.append((buf_img, f"Histogram — {col}"))

    # Bar charts for first 2 categorical cols
    for col in cat_cols[:2]:
        buf_img = _make_bar_chart(df, col, chart_w_mm, chart_h_mm)
        chart_buffers.append((buf_img, f"Bar chart — {col}"))

    # Lay out charts in 2-column grid
    cell_w = (W - 30 * mm) / 2
    for i in range(0, len(chart_buffers), 2):
        # Left cell always exists
        left_buf, left_caption = chart_buffers[i]
        left_img = RLImage(left_buf, width=cell_w - 6 * mm, height=chart_h_mm * mm)

        # Right cell only exists if there is a second chart in this pair
        if (i + 1) < len(chart_buffers):
            right_buf, right_caption = chart_buffers[i + 1]
            right_img = RLImage(right_buf, width=cell_w - 6 * mm, height=chart_h_mm * mm)
            right_cap = Paragraph(right_caption, S["caption"])
        else:
            right_img = Paragraph("", S["caption"])
            right_cap = Paragraph("", S["caption"])

        chart_table = Table([
            [left_img,                             right_img],
            [Paragraph(left_caption, S["caption"]), right_cap],
        ], colWidths=[cell_w, cell_w])
        chart_table.setStyle(TableStyle([
            ("VALIGN",  (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN",   (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(chart_table)
        story.append(Spacer(1, 4 * mm))

    # Correlation heatmap (if 2+ numeric cols)
    if len(numeric_cols) >= 2:
        story.append(Paragraph("Correlation Matrix", S["section"]))
        heatmap_buf = _make_corr_heatmap(df, numeric_cols, 140, 90)
        heatmap_img = RLImage(heatmap_buf, width=140 * mm, height=90 * mm)
        story.append(heatmap_img)
        story.append(Spacer(1, 3 * mm))

    # ── Data sample (first 10 rows) ──────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Data Sample (First 10 Rows)", S["section"]))

    sample = df.head(10)
    sample_data = [list(sample.columns)] + sample.astype(str).values.tolist()

    # Limit columns shown to avoid overflow — truncate to 8 cols max
    MAX_COLS = 8
    if len(sample_data[0]) > MAX_COLS:
        sample_data = [row[:MAX_COLS] + ["..."] for row in sample_data]

    n_cols = len(sample_data[0])
    col_w = (W - 30 * mm) / n_cols

    sample_table = Table(sample_data, colWidths=[col_w] * n_cols, repeatRows=1)
    sample_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  DARK_BLUE),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, LIGHT_GREY]),
        ("GRID",          (0, 0), (-1, -1), 0.3, MID_GREY),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("WORDWRAP",      (0, 0), (-1, -1), True),
    ]))
    story.append(sample_table)

    # ── Build ────────────────────────────────────────────────────
    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return buf.getvalue()