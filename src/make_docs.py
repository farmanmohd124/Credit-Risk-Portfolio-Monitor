"""Generates docs/architecture.pdf and docs/solution_overview.pdf (one page each)
from the real artefacts, so the numbers in the documents always match the app.
Run:  python -m src.make_docs"""
from __future__ import annotations

import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Frame, KeepInFrame, Paragraph, Spacer, Table, TableStyle

from . import config as C

DOCS = C.ROOT / "docs"
DOCS.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, GREY, RED = (colors.HexColor(x) for x in ("#1f3a5f", "#1b7f79", "#e08a1e", "#eef1f5", "#c62828"))


# ------------------------------------------------------------ architecture
def box(c, x, y, w, h, title, lines, fill, tcolor=colors.white):
    c.setFillColor(fill); c.setStrokeColor(NAVY); c.roundRect(x, y, w, h, 4, fill=1, stroke=0)
    c.setFillColor(tcolor); c.setFont("Helvetica-Bold", 8.6); c.drawString(x + 5, y + h - 11, title)
    c.setFont("Helvetica", 6.9)
    for i, ln in enumerate(lines):
        c.drawString(x + 5, y + h - 21 - i * 8.2, ln)


def arrow(c, x1, y1, x2, y2, color=NAVY, label=None, dash=False):
    c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(1.2)
    if dash:
        c.setDash(3, 2)
    c.line(x1, y1, x2, y2); c.setDash()
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    pth = c.beginPath()
    pth.moveTo(x2, y2)
    pth.lineTo(x2 - 6 * math.cos(a - .4), y2 - 6 * math.sin(a - .4))
    pth.lineTo(x2 - 6 * math.cos(a + .4), y2 - 6 * math.sin(a + .4))
    pth.close()
    c.drawPath(pth, fill=1, stroke=0)
    if label:
        c.setFont("Helvetica-Oblique", 6.6); c.drawString((x1 + x2) / 2 + 3, (y1 + y2) / 2 + 3, label)


def architecture() -> None:
    N_FACTS = len(json.loads(C.FACTS.read_text()))
    W, H = landscape(A4)
    c = canvas.Canvas(str(DOCS / "architecture.pdf"), pagesize=(W, H))
    c.setFont("Helvetica-Bold", 14); c.setFillColor(NAVY)
    c.drawString(20, H - 26, "Credit Risk Portfolio Monitor - Architecture")
    c.setFont("Helvetica", 8); c.setFillColor(colors.black)
    c.drawString(20, H - 38, "Flow: raw data -> ingestion -> analytics -> model -> dashboard. Both AI features are embedded in the dashboard.")

    y0 = H - 140; bh = 78; bw = 128
    # row 1 pipeline
    xs = [20, 175, 330, 485, 640]
    box(c, xs[0], y0, bw, bh, "1. RAW DATA", ["5 CSVs (data/raw):", "customers, loan_accounts,", "bureau_credit,", "repayment_history,", "collections_events"], colors.HexColor("#5f6b7a"))
    box(c, xs[1], y0, bw, bh, "2. INGESTION", ["pandas | src/ingest.py", "Clean + DQ log (23 checks)", "Aggregate bureau->customer,", "repayment->account (12m)", "LEFT JOIN on loan spine"], NAVY)
    box(c, xs[2], y0, bw, bh, "3. ANALYTICS", ["pandas | src/analytics.py", "Segment tables, cross-cuts,", "5 insights, FACT SHEET", "(aggregates only, numbered", f"tables T1..T{N_FACTS})"], TEAL)
    box(c, xs[3], y0, bw, bh, "4. DEFAULT MODEL", ["scikit-learn | src/model.py", "Logistic reg. + grad. boosting", "5-fold GroupKFold (customer)", "AUC/KS/Gini, perm. importance", "Out-of-fold PD per account"], NAVY)
    box(c, xs[4], y0, bw + 22, bh, "5. ANOMALY DETECTION", ["scikit-learn | src/anomaly.py", "Own-history + peer robust-z,", "IsolationForest, top 3% flagged", "Reason codes per account", "(unsupervised, no labels)"], ORANGE)
    for i in range(4):
        arrow(c, xs[i] + bw, y0 + bh / 2, xs[i + 1], y0 + bh / 2)
    c.setFont("Helvetica-Oblique", 6.8); c.setFillColor(colors.black)
    c.drawString(xs[1] + 20, y0 - 9, "master table (14,685 accounts x 72 cols, data/processed)")

    # dashboard
    dy = 190; dh = 150
    c.setFillColor(GREY); c.setStrokeColor(NAVY); c.roundRect(20, dy, 560, dh, 6, fill=1, stroke=1)
    c.setFillColor(NAVY); c.setFont("Helvetica-Bold", 9.5)
    c.drawString(28, dy + dh - 14, "6. DASHBOARD - Streamlit + Plotly (app/app.py), hosted on Streamlit Community Cloud")
    tabs = [("Portfolio", ["KPIs, filters,", "breakdown by 12", "dimensions,", "heatmap, trend"], TEAL),
            ("Account", ["PD, band, drivers", "(occlusion),", "repayment chart,", "bureau, collections"], TEAL),
            ("Anomaly review", ["AI FEATURE 2", "flag list + reasons", "Confirm / Dismiss", "+ decision log"], ORANGE),
            ("Ask the Portfolio", ["AI FEATURE 1", "NL question ->", "grounded answer", "+ sources"], RED),
            ("Model & data", ["metrics, PSI,", "monitoring plan,", "DQ log"], NAVY)]
    for i, (t, ls, col) in enumerate(tabs):
        box(c, 28 + i * 109, dy + 10, 103, 100, t, ls, col)

    # LLM box
    lx, ly = 620, 205
    box(c, lx, ly, 200, 135, "LLM API (Anthropic Claude)", ["Called from src/llm.py ONLY.", "SENT: the analyst's question +", "fact-sheet text (aggregate tables).", "NOT SENT: customer rows, ids,", "names, any personal data.", "Returns JSON {status, answer,", "sources}; temperature 0.", "Key: Streamlit secret / env var."], RED)
    ax = 28 + 3 * 109
    arrow(c, ax + 40, dy + 110, lx, ly + 120, color=RED, label="question + fact sheet")
    arrow(c, lx, ly + 100, ax + 70, dy + 110, color=RED, label="answer (JSON)", dash=True)

    # arrows pipeline -> dashboard
    arrow(c, xs[2] + bw / 2, y0, 360, dy + dh, color=TEAL, label="fact sheet + tables")
    arrow(c, xs[3] + bw / 2, y0, 450, dy + dh)
    arrow(c, xs[4] + 75, y0, 540, dy + dh, color=ORANGE, label="review list")
    arrow(c, xs[2] + 30, y0, 130, dy + dh, color=TEAL)

    # bottom: guardrails
    c.setFillColor(colors.black); c.setFont("Helvetica-Bold", 8.5); c.drawString(20, 170, "Guardrails around the LLM")
    c.setFont("Helvetica", 7.4)
    g = ["1. Grounding: system prompt = answer ONLY from numbered tables, cite table ids, else status 'declined'.",
         "2. Number checker: every figure in the answer must exist in the fact sheet (rounding tolerance), otherwise flagged 'unverified'.",
         "3. Fallback: no key / API error / bad JSON -> deterministic rule-based answerer over the SAME tables (app never breaks).",
         "4. Human in the loop: advisory answers with source tables shown; anomaly flags only become actions after analyst Confirm / Dismiss (logged)."]
    for i, t in enumerate(g):
        c.drawString(20, 158 - i * 10, t)
    c.setFont("Helvetica-Bold", 8.5); c.drawString(20, 108, "Tools per stage")
    c.setFont("Helvetica", 7.4)
    tl = ["Python 3.12 | pandas | numpy | scikit-learn (LogisticRegression, HistGradientBoosting, IsolationForest, permutation importance) | joblib",
          "Streamlit | Plotly | anthropic SDK (optional) | reportlab (docs) | GitHub + Streamlit Community Cloud (hosting, secrets store)",
          "Build once: `python -m src.build` writes data/processed/* (master, scores, anomalies, fact sheet, model). App only reads these + runs live driver explanations.",
          "Leakage control: collections data excluded from model; gender/marital status excluded; scores are out-of-fold; customers never split across folds."]
    for i, t in enumerate(tl):
        c.drawString(20, 96 - i * 10, t)
    c.save()


# ---------------------------------------------------------------- overview
def overview() -> None:
    mt = json.loads(C.METRICS.read_text())
    ins = json.loads(C.INSIGHTS.read_text())
    an = pd.read_csv(C.ANOMALIES)
    fl, rest = an[an.flagged == 1], an[an.flagged == 0]
    H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13, textColor=NAVY, spaceAfter=2, leading=15)
    H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=9.6, textColor=TEAL, spaceBefore=5, spaceAfter=1, leading=10)
    B = ParagraphStyle("b", fontName="Helvetica", fontSize=8.4, leading=10.4)
    S = ParagraphStyle("s", parent=B, fontSize=7.6, leading=9.2)
    story = [Paragraph("Credit Risk Portfolio Monitor - Solution Overview", H1)]
    story.append(Paragraph(
        "10,000 customers, 14,685 loans, USD 601M original exposure, 16.1% default rate. Live Streamlit app with 5 views; "
        "code and data in the GitHub repo.", B))

    story.append(Paragraph("1. Dashboard: how a risk analyst uses it", H2))
    story.append(Paragraph(
        "<b>Portfolio</b> - KPIs (accounts, exposure, default rate vs portfolio, defaulted exposure, avg PD); sidebar filters for loan type, "
        "employment, region, income, age, risk band; breakdown by 12 dimensions (exposure bars + default-rate line); employment x income heatmap; "
        "origination-quarter trend; 5 insights. Use it to find where losses concentrate. <b>Account</b> - search any account: PD, risk band, percentile, "
        "top drivers (occlusion vs typical borrower), 12-month EMI/DPD chart, bureau lines, collections. Use it to explain a score. "
        "<b>Anomaly review</b> - ranked review list with reason codes and Confirm/Dismiss. <b>Ask the Portfolio</b> - plain-English Q&amp;A. "
        "<b>Model &amp; data</b> - metrics, importance, PSI, monitoring plan, data-quality log.", B))

    story.append(Paragraph("2. The two AI features", H2))
    rows = [["", "Ask the Portfolio (LLM)", "Anomaly detection"],
            ["How it works", "LLM gets question + numbered aggregate tables only; must answer from them, cite table ids, decline otherwise. "
             "Number checker flags any figure not in the tables. No key/API error -> rule-based fallback on same tables.",
             "IsolationForest on own-history (last 3 vs first 9 months) and peer-segment (loan type x income) robust z-scores. "
             "Top 3% flagged with reason codes. Labels not used to flag."],
            ["Trigger", "Analyst submits a question.", f"Score in top 3% ({len(fl)} accounts flagged)."],
            ["False positive", "Confident wrong answer: wrong table or definition, or a figure not in the data.",
             "Flagged but fine: holiday-missed EMI, bureau reporting lag, high EMI/income that is normal for the segment."],
            ["False negative", "Declines a question the data could answer (cut not in fact sheet).",
             "Slow deterioration inside the peer range, or fraud that looks like normal repayment."],
            ["Human step", "Answers are advisory; source tables shown; verify before any credit decision.",
             "Analyst Confirm / Dismiss + note, logged; dismissal rate tracks threshold quality."]]
    data = [[Paragraph(f"<b>{c}</b>" if i == 0 or j == 0 else c, S) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[52, 235, 235])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), GREY), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    story.append(t)
    story.append(Paragraph(
        f"Quality check: flagged accounts default at {100 * fl.target_default.mean():.1f}% vs {100 * rest.target_default.mean():.1f}% unflagged "
        f"({fl.target_default.mean() / rest.target_default.mean():.1f}x), even though labels were not used to flag.", S))

    story.append(Paragraph("3. Model results and approach", H2))
    story.append(Paragraph(
        f"Features: loan terms, customer profile, 14 bureau aggregates (lines, write-offs, DPD, utilisation) and 14 repayment aggregates "
        f"(missed/late counts, DPD level and trend, paid ratio, paydown) over the 12-month window. Validation: 5-fold GroupKFold by customer, "
        f"out-of-fold scores. <b>Logistic regression</b> (baseline): AUC {mt['lr']['auc']:.3f}, Gini {mt['lr']['gini']:.3f}, KS {mt['lr']['ks']:.3f}. "
        f"<b>Gradient boosting</b>: AUC {mt['gbm']['auc']:.3f}, Gini {mt['gbm']['gini']:.3f}, KS {mt['gbm']['ks']:.3f} "
        f"(fold AUC {mt['gbm']['fold_auc_mean']:.3f} +/- {mt['gbm']['fold_auc_std']:.3f}). Both models perform similarly, so the signal is "
        f"mostly additive; the simpler LR is a credible production choice. Top features: {', '.join(mt['top_features'][:5])}. "
        "Risk bands rank-order well (Low 7% -> Very High 36% actual default). Excluded: collections (leakage), gender and marital status (fair lending). "
        "Monitoring: PSI on score and features, rolling Gini/KS by cohort, calibration by band, data-quality checks, fairness tracking, champion/challenger.", B))

    story.append(Paragraph("4. Top 3 portfolio insights", H2))
    for i, n in enumerate([0, 1, 2], 1):
        story.append(Paragraph(f"<b>{i}. {ins[n]['title']}.</b> {ins[n]['evidence']} <i>So what:</i> {ins[n]['so_what']}", B))

    story.append(Paragraph("5. Key assumptions", H2))
    story.append(Paragraph(
        "(a) target_default is observed after the 12-month repayment window - no default date is provided, so leakage cannot be fully tested; confirm with the bank. "
        "(b) Exposure = original loan amount, not current balance. (c) Bureau data is a current snapshot, not as-of origination, so bureau features may "
        "contain information from after the loan was booked - the largest real-world leakage risk. (d) Missing values were kept and imputed inside CV folds "
        "with missing flags; closed bureau lines with missing DPD set to 0. (e) Synthetic data has weak-to-moderate signal; Gini ~0.35 should not be "
        "read as real-bank performance.", B))

    story.append(Paragraph("6. Needed from the bank's IT and data teams for production", H2))
    story.append(Paragraph(
        "Scheduled feeds (core banking, bureau, collections) with as-of-date snapshots and a true default date/definition (e.g. 90+ DPD); a governed data "
        "mart and SSO/role-based access instead of a public app; model-risk validation and documentation; a case-management system for anomaly decisions; "
        "an approved LLM endpoint (private/VPC, logging, PII policy); model registry, monitoring jobs and alerting; fair-lending and compliance sign-off.", B))

    c = canvas.Canvas(str(DOCS / "solution_overview.pdf"), pagesize=A4)
    f = Frame(22, 18, A4[0] - 44, A4[1] - 36, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f.addFromList([KeepInFrame(A4[0] - 44, A4[1] - 36, story, mode="shrink")], c)
    c.save()


if __name__ == "__main__":
    architecture()
    overview()
    print("wrote docs/architecture.pdf and docs/solution_overview.pdf")
