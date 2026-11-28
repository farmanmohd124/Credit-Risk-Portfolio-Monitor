"""Credit Risk Portfolio Monitor - Streamlit dashboard.

Tabs: Portfolio | Account | Anomaly review (AI #2) | Ask the Portfolio (AI #1) | Model & data
Run:  streamlit run app/app.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import analytics, anomaly, config as C, formatting, ingest, llm, model, monitor  # noqa: E402

st.set_page_config(page_title="Credit Risk Portfolio Monitor", page_icon="📊", layout="wide")

BAND_COLORS = {"Low": "#2e7d32", "Medium": "#f9a825", "High": "#ef6c00", "Very High": "#c62828"}
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#117C83", "#4564A1", "#D38B32", "#7458A6", "#3A8E69"]

st.markdown("""
<style>
:root {
  --ink: #17283f;
  --muted: #6b7b90;
  --teal: #117c83;
  --line: #e2e8ef;
  --canvas: #f3f6fa;
  --font-ui: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}

.stApp, [data-testid="stAppViewContainer"] { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(243, 246, 250, .88); }
[data-testid="stMainBlockContainer"] { max-width: 1540px; padding-top: 2rem; padding-bottom: 4rem; }
html, body, [class*="st-"] { font-family: var(--font-ui); }
h1, h2, h3 { font-family: var(--font-ui); color: var(--ink); letter-spacing: -.035em; }
h1 { font-size: clamp(2rem, 3vw, 2.7rem) !important; font-weight: 800 !important; margin: .15rem 0 .35rem !important; }
h2 { font-size: 1.55rem !important; font-weight: 750 !important; margin-top: 1.5rem !important; }
h3 { font-size: 1.15rem !important; font-weight: 700 !important; }
p, [data-testid="stCaptionContainer"] { color: var(--muted); }

.page-hero {
  position: relative; display: flex; align-items: center; justify-content: space-between;
  gap: 2rem; overflow: hidden; margin: .25rem 0 1.4rem; padding: 1.65rem 2rem;
  border: 1px solid rgba(255,255,255,.12); border-radius: 20px;
  background: radial-gradient(circle at 82% 10%, rgba(52, 164, 157, .28), transparent 30%),
              linear-gradient(112deg, #10243a 0%, #173c54 62%, #17656a 100%);
  box-shadow: 0 14px 32px rgba(17, 44, 66, .15);
}
.hero-copy { position: relative; z-index: 1; flex: 1; min-width: 0; }
.hero-eyebrow {
  display: inline-flex; align-items: center; gap: .55rem; margin-bottom: .55rem;
  color: #87d9ce; font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
}
.hero-eyebrow span {
  width: 8px; height: 8px; border-radius: 50%; background: #70d2c3;
  box-shadow: 0 0 0 4px rgba(112, 210, 195, .16);
}
.page-hero h1 { color: #fff !important; font-size: clamp(1.4rem, 1.95vw, 1.8rem) !important; margin: 0 !important; }
.page-hero p { color: #cad7e2 !important; font-size: .95rem; margin: .45rem 0 0; }
.hero-side {
  position: relative; z-index: 1; flex: 0 0 auto;
  display: flex; flex-direction: column; align-items: flex-end; gap: .7rem;
}
.hero-status {
  display: flex; align-items: center; gap: .7rem; padding: .65rem .9rem;
  border: 1px solid rgba(217, 240, 240, .22); border-radius: 14px;
  background: rgba(8, 29, 47, .28); color: #f3fbfa; backdrop-filter: blur(8px);
}
.hero-status-dot { width: 9px; height: 9px; flex: 0 0 auto; border-radius: 50%; background: #69d6a5; }
.hero-status-copy { display: flex; flex-direction: column; gap: .08rem; }
.hero-status-copy small { color: #a9c5d3; font-size: .62rem; font-weight: 700; letter-spacing: .1em; }
.hero-status-copy strong { color: #fff; font-size: .86rem; font-weight: 650; }
.hero-stat { color: #c3d4df; font-size: .78rem; }
.hero-stat strong { color: #fff; font-weight: 700; }

[data-testid="stSidebar"] {
  width: 18rem !important; min-width: 18rem !important;
  background: #10243a; border-right: 1px solid #20384f;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label { color: #d7e1ed !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #fff !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #9eb0c4 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: #1a324b; border-color: #38536d; color: #f0f5fa;
}
[data-testid="stSidebar"] [data-baseweb="select"] * { color: #eaf2f8 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] input::placeholder { color: #b7c8d8 !important; opacity: 1; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #b7c8d8; }
[data-testid="stSidebar"] [data-baseweb="tag"] { background: #117c83; }

[data-testid="stTabs"] [role="tablist"] { gap: .35rem; border-bottom: 1px solid var(--line); }
[data-testid="stTabs"] button[role="tab"] {
  color: #718198; font-weight: 650; height: 3.2rem; padding: 0 1rem;
  border-bottom-width: 3px; border-bottom-color: transparent;
}
[data-testid="stTabs"] button[role="tab"]:hover { color: var(--teal); }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--teal); border-bottom-color: var(--teal);
}

[data-testid="stMetric"] {
  background: #fff; border: 1px solid var(--line); border-radius: 16px;
  padding: 1rem 1.15rem; box-shadow: 0 4px 14px rgba(20, 42, 66, .045);
  min-height: 112px;
}
[data-testid="stMainBlockContainer"] [data-testid="stMetric"] { padding: .8rem .55rem; }
[data-testid="stMetricLabel"] p {
  color: #6b7b90 !important; font-size: .72rem; font-weight: 650; line-height: 1.25;
  white-space: normal; overflow-wrap: anywhere;
}
[data-testid="stMetricValue"] {
  color: var(--ink); font-family: var(--font-ui); font-size: clamp(1rem, 1.25vw, 1.18rem) !important;
  font-weight: 750; line-height: 1.2; white-space: nowrap;
}
[data-testid="stMainBlockContainer"] [data-testid="stMetricValue"] > div {
  font-size: clamp(.95rem, 1.1vw, 1.05rem) !important;
  overflow: visible !important; text-overflow: clip !important;
}
[data-testid="stMetricDelta"] {
  font-size: .66rem !important; white-space: normal !important; overflow: visible; text-overflow: clip;
}

[data-testid="stExpander"] {
  background: #fff; border: 1px solid var(--line); border-radius: 14px;
  box-shadow: 0 3px 12px rgba(20, 42, 66, .035); overflow: hidden;
}
[data-testid="stExpander"] summary { color: var(--ink); font-weight: 650; }
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stPlotlyChart"] {
  border-radius: 14px; overflow: hidden;
}
[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid var(--line); padding: .35rem; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
  background: #fff; border-color: #d6e0e9; border-radius: 10px;
}
[data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {
  border-color: var(--teal); box-shadow: 0 0 0 2px rgba(17, 124, 131, .13);
}
[data-testid="stForm"] {
  padding: .45rem; border: 1px solid #d5e0e9; border-radius: 16px;
  background: #fff; box-shadow: 0 7px 22px rgba(20, 42, 66, .06);
}
[data-testid="stForm"] [data-testid="stTextInput"] { margin: 0; }
[data-testid="stForm"] [data-testid="stTextInput"] input {
  min-height: 48px; border: 0 !important; background: transparent !important;
  box-shadow: none !important; font-size: .98rem;
}
[data-testid="stForm"] [data-testid="stTextInput"] input::placeholder { color: #8a9aad; opacity: 1; }
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button {
  min-width: 76px !important; width: 100%; min-height: 48px;
  border-radius: 11px; padding: 0 1.1rem; white-space: nowrap;
  background: #117c83 !important; border: 1px solid #117c83 !important;
  color: #fff !important; font-weight: 700;
}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button * {
  color: #fff !important; white-space: nowrap !important;
}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] p {
  width: max-content; min-width: max-content; margin: 0;
}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover {
  background: #0c646b !important; border-color: #0c646b !important;
}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
  border-radius: 10px; font-weight: 650; transition: transform .15s ease, box-shadow .15s ease;
}
[data-testid="stButton"] button[kind="primary"] {
  background: var(--teal); border-color: var(--teal); color: #fff;
  box-shadow: 0 5px 12px rgba(17, 124, 131, .2);
}
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
  transform: translateY(-1px); box-shadow: 0 6px 16px rgba(20, 42, 66, .12);
}
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: var(--line); }

@media (max-width: 760px) {
  [data-testid="stMainBlockContainer"] { padding: 1.25rem 1rem 3rem; }
  [data-testid="stMetric"] { padding: .8rem; min-height: 94px; }
  [data-testid="stTabs"] button[role="tab"] { padding: 0 .55rem; font-size: .83rem; }
  .page-hero { align-items: flex-start; flex-direction: column; padding: 1.35rem; }
  .hero-side { align-items: flex-start; }
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
def ensure_artifacts() -> None:
    if not (C.MASTER.exists() and C.FACTS.exists() and C.MODEL.exists() and C.ANOMALIES.exists()):
        from src import build
        with st.spinner("First run: building data, model and anomaly list (about 1 minute)..."):
            build.main()


@st.cache_data(show_spinner=False)
def load_all():
    master = ingest.load_master()
    scores = pd.read_csv(C.SCORES)
    d = master.merge(scores[["account_id", "pd_gbm", "pd_lr", "risk_band", "score_rank_pct"]],
                     on="account_id", how="left")
    anom = pd.read_csv(C.ANOMALIES)
    facts = json.loads(C.FACTS.read_text())
    metrics = json.loads(C.METRICS.read_text())
    imp = pd.read_csv(C.IMPORTANCE)
    lrc = pd.read_csv(C.PROC / "lr_coefficients.csv")
    insights = json.loads(C.INSIGHTS.read_text())
    dq = pd.read_csv(C.DQ_LOG)
    return d, anom, facts, metrics, imp, lrc, insights, dq


@st.cache_data(show_spinner=False)
def load_raw_detail():
    rep = pd.read_csv(C.RAW / "repayment_history.csv")
    bur = pd.read_csv(C.RAW / "bureau_credit.csv")
    col = pd.read_csv(C.RAW / "collections_events.csv")
    return rep, bur, col


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(C.MODEL)


def get_llm_config() -> tuple[str | None, str, str | None, str | None]:
    for env_key, provider in [
        ("LLM_API_KEY", "groq"),
        ("GROQ_API_KEY", "groq"),
        ("ANTHROPIC_API_KEY", "anthropic"),
    ]:
        if os.getenv(env_key):
            model = (
                os.getenv("GROQ_MODEL") or os.getenv("LLM_MODEL")
                if provider == "groq" else os.getenv("LLM_MODEL")
            )
            return os.getenv(env_key), provider, os.getenv("LLM_BASE_URL"), model

    secret_files = [Path.home() / ".streamlit" / "secrets.toml", C.ROOT / ".streamlit" / "secrets.toml"]
    if any(path.is_file() for path in secret_files):
        for secret_key, provider in [
            ("LLM_API_KEY", "groq"),
            ("GROQ_API_KEY", "groq"),
            ("ANTHROPIC_API_KEY", "anthropic"),
        ]:
            if st.secrets.get(secret_key):
                model = (
                    st.secrets.get("GROQ_MODEL") or st.secrets.get("LLM_MODEL")
                    if provider == "groq" else st.secrets.get("LLM_MODEL")
                )
                return (
                    st.secrets[secret_key],
                    provider,
                    st.secrets.get("LLM_BASE_URL"),
                    model,
                )
    model = os.getenv("GROQ_MODEL") or os.getenv("LLM_MODEL")
    return None, "groq", os.getenv("LLM_BASE_URL"), model


def load_decisions() -> pd.DataFrame:
    if C.DECISIONS.exists():
        return pd.read_csv(C.DECISIONS)
    return pd.DataFrame(columns=["timestamp", "account_id", "decision", "reviewer", "note", "anomaly_score"])


def save_decision(account_id: str, decision: str, reviewer: str, note: str, score: float) -> None:
    row = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"), "account_id": account_id,
                         "decision": decision, "reviewer": reviewer or "analyst", "note": note,
                         "anomaly_score": score}])
    cur = load_decisions()
    all_ = pd.concat([cur, row], ignore_index=True).drop_duplicates("account_id", keep="last")
    try:
        all_.to_csv(C.DECISIONS, index=False)
    except OSError:
        pass                                              # read-only hosting: session copy still works
    st.session_state["decisions"] = all_


ensure_artifacts()
D, ANOM, FACTS, METRICS, IMP, LRC, INSIGHTS, DQ = load_all()
REP, BUR, COL = load_raw_detail()
if "decisions" not in st.session_state:
    st.session_state["decisions"] = load_decisions()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Filters")
st.sidebar.caption("Apply to the Portfolio tab")
def _ms(label: str, col: str, order: list[str] | None = None):
    opts = order or sorted(D[col].dropna().unique().tolist())
    return st.sidebar.multiselect(label, opts, default=[], key=f"sidebar_{col}")
f_loan = _ms("Loan type", "loan_type")
f_emp = _ms("Employment type", "employment_type")
f_reg = _ms("Region", "region")
f_inc = _ms("Income band", "income_band", ingest.INCOME_ORDER)
f_age = _ms("Age band", "age_band", ingest.AGE_ORDER)
f_band = _ms("Model risk band", "risk_band", ["Low", "Medium", "High", "Very High"])
F = D.copy()
for col, sel in [("loan_type", f_loan), ("employment_type", f_emp), ("region", f_reg),
                 ("income_band", f_inc), ("age_band", f_age), ("risk_band", f_band)]:
    if sel:
        F = F[F[col].isin(sel)]
st.sidebar.metric("Accounts in view", f"{len(F):,} / {len(D):,}")
key, provider, base_url, configured_model = get_llm_config()
st.sidebar.divider()
assistant_status = "Ready" if key else "Rule-based fallback"
st.sidebar.caption(f"AI assistant: {assistant_status}")

st.markdown(f"""
<section class="page-hero">
  <div class="hero-copy">
    <div class="hero-eyebrow"><span></span> Credit risk / portfolio intelligence</div>
    <h1>Credit Risk Portfolio Monitor</h1>
    <p>Portfolio health, model signals, and analyst review in one place.</p>
  </div>
  <div class="hero-side">
    <div class="hero-status"><span class="hero-status-dot"></span>
      <div class="hero-status-copy"><small>DASHBOARD</small>
        <strong>{"AI assistant ready" if key else "Rule-based assistant"}</strong>
      </div>
    </div>
    <div class="hero-stat"><strong>{len(D):,}</strong> accounts &nbsp;·&nbsp;
      <strong>${D.loan_amount.sum() / 1e6:,.1f}M</strong> exposure</div>
  </div>
</section>
""", unsafe_allow_html=True)
tabs = st.tabs(["Portfolio", "Account", "Anomaly review", "AI assistant", "Model & data"])

# ===================================================================== 1
with tabs[0]:
    if F.empty:
        st.warning("No accounts match the selected filters.")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Accounts", f"{len(F):,}")
        k2.metric("Exposure (orig. USD)", f"${F.loan_amount.sum() / 1e6:,.1f}M")
        k3.metric("Default rate", f"{100 * F.target_default.mean():.1f}%",
                  delta=f"{100 * (F.target_default.mean() - D.target_default.mean()):+.1f} pp",
                  delta_color="inverse", help="Change relative to the full portfolio.")
        k4.metric("Defaulted exposure", f"${F.loc[F.target_default == 1].loan_amount.sum() / 1e6:,.1f}M")
        k5.metric("Avg model PD", f"{100 * F.pd_gbm.mean():.1f}%")

        st.subheader("Collections recovery")
        filtered_collections = COL[COL.account_id.isin(F.account_id)]
        recovery, covered = st.columns(2)
        recovery.metric("Total recovered", f"${filtered_collections.amount_recovered.sum():,.2f}")
        covered.metric("Accounts covered", f"{filtered_collections.account_id.nunique():,}")

        c1, c2 = st.columns([3, 2])
        with c1:
            dim_label = st.selectbox("Break down by", [v[1] for v in analytics.DIMENSIONS.values()], index=0)
            dim_col = [v[0] for v in analytics.DIMENSIONS.values() if v[1] == dim_label][0]
            st.caption("Bars = share of exposure; line = default rate. Click a legend item to hide it.")
            seg = analytics.segment_table(F, dim_col)
            seg[dim_col] = seg[dim_col].astype(str)
            fig = px.bar(seg, x=dim_col, y="exposure_usd", hover_data=["accounts", "defaults", "default_rate_pct"],
                         labels={"exposure_usd": "Exposure (USD)", dim_col: dim_label})
            fig.add_scatter(x=seg[dim_col], y=seg.default_rate_pct, name="Default rate %", yaxis="y2",
                            mode="lines+markers", line=dict(color="#c62828"))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Default rate %", rangemode="tozero"),
                              height=380, margin=dict(t=20, b=20), legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Show table"):
                st.dataframe(seg, use_container_width=True, hide_index=True)
        with c2:
            band = (F.groupby("risk_band").agg(accounts=("account_id", "size"), exposure=("loan_amount", "sum"),
                                               actual_default_rate=("target_default", "mean")).reset_index())
            fig2 = px.pie(band, names="risk_band", values="exposure", hole=0.5, color="risk_band",
                          color_discrete_map=BAND_COLORS, title="Exposure by model risk band")
            fig2.update_layout(height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig2, use_container_width=True)
            band["actual_default_rate"] = (100 * band.actual_default_rate).round(1)
            st.dataframe(band.rename(columns={"actual_default_rate": "actual default %"}), hide_index=True,
                         use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.subheader("Cross-cut heatmap")
            r_ax = st.selectbox("Rows", ["employment_type", "loan_type", "region", "age_band"], 0)
            c_ax = st.selectbox("Columns", ["income_band", "employment_type", "loan_type", "city_tier"], 0)
            if r_ax != c_ax:
                ct = analytics.cross_table(F, r_ax, c_ax, min_n=1)
                piv = ct.pivot(index=r_ax, columns=c_ax, values="default_rate_pct")
                if c_ax == "income_band":
                    piv = piv[[c for c in ingest.INCOME_ORDER if c in piv.columns]]
                cnt = ct.pivot(index=r_ax, columns=c_ax, values="accounts").reindex(index=piv.index, columns=piv.columns)
                fig3 = px.imshow(piv, text_auto=".1f", color_continuous_scale="RdYlGn_r", aspect="auto",
                                 labels=dict(color="Default %"))
                fig3.update_layout(height=340, margin=dict(t=10, b=10))
                st.plotly_chart(fig3, use_container_width=True)
                st.caption("Cells with fewer than ~50 accounts are noisy. Cell counts:")
                st.dataframe(cnt.fillna(0).astype(int), use_container_width=True)
            else:
                st.info("Choose different row and column dimensions.")
        with c4:
            st.subheader("Trend by origination quarter")
            tr = analytics.monthly_trend(F)
            fig4 = px.line(tr, x="quarter", y="default_rate_pct", markers=True,
                           labels={"default_rate_pct": "Default rate %", "quarter": "Origination quarter"})
            fig4.update_layout(height=340, margin=dict(t=10, b=10), yaxis=dict(rangemode="tozero"))
            st.plotly_chart(fig4, use_container_width=True)
            st.caption("Default rate by when the loan was originated (cohort view, not calendar-time performance).")

        st.subheader("Key insights")
        for i, ins in enumerate(INSIGHTS, 1):
            with st.expander(f"{i}. {ins['title']}", expanded=(i <= 2)):
                st.markdown(f"**Evidence:** {ins['evidence']}")
                st.markdown(f"**So what:** {ins['so_what']}")

# ===================================================================== 2
with tabs[1]:
    st.subheader("Account view: risk score and key drivers")
    top_ids = D.sort_values("pd_gbm", ascending=False).account_id.head(200).tolist()
    colA, colB = st.columns([1, 2])
    typed = colA.text_input("Enter an account id (e.g. ACC200001)", value="")
    picked = colA.selectbox("...or pick from the 200 highest-risk accounts", top_ids)
    acc_id = typed.strip().upper() if typed.strip() else picked
    row = D[D.account_id == acc_id]
    if row.empty:
        st.error(f"Account '{acc_id}' not found.")
    else:
        r = row.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model PD (gradient boosting)", f"{100 * r.pd_gbm:.1f}%")
        m2.metric("Risk band", r.risk_band)
        m3.metric("Risk percentile", formatting.ordinal(round(100 * r.score_rank_pct)))
        m4.metric("Actual outcome", "Defaulted" if r.target_default == 1 else "Performing")
        st.caption(f"Baseline logistic regression PD: {100 * r.pd_lr:.1f}%. Scores are out-of-fold (the model "
                   "never saw this account's label when scoring it).")
        left, right = st.columns(2)
        with left:
            st.markdown("**Key drivers** (change in PD if the feature were set to the portfolio-typical value; "
                        "red = pushes risk up)")
            drv = model.local_drivers(load_model(), row)
            drv["label"] = drv.feature + " = " + drv.account_value.map(
                lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v))
            drv["direction"] = drv.impact_on_pd.map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
            fig = px.bar(drv.iloc[::-1], x="impact_on_pd", y="label", orientation="h", color="direction",
                         color_discrete_map={"Raises risk": "#c62828", "Lowers risk": "#2e7d32"},
                         labels={"impact_on_pd": "Impact on PD (pp as fraction)", "label": ""})
            fig.update_layout(height=360, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("**Loan & customer**")
            info = {"Customer": r.customer_id, "Loan type / purpose": f"{r.loan_type} / {r.loan_purpose}",
                    "Loan amount": f"${r.loan_amount:,.0f}", "Rate": "n/a (missing)" if pd.isna(r.interest_rate_pct)
                    else f"{r.interest_rate_pct:.2f}%", "Tenure": f"{int(r.tenure_months)} months",
                    "Originated": str(r.origination_date.date()), "Channel": r.disbursal_channel,
                    "Employment": f"{r.employment_type} ({r.occupation_sector})",
                    "Annual income": f"${r.annual_income:,.0f}", "Age": int(r.age), "Region": r.region,
                    "Bureau lines / write-offs": f"{int(r.bu_n_lines)} / {int(r.bu_n_writeoff)}",
                    "Missed / late EMIs (12m)": f"{int(r.rp_n_missed)} / {int(r.rp_n_late)}"}
            st.table(pd.DataFrame({"value": info}))
            a = ANOM[ANOM.account_id == acc_id]
            if not a.empty and a.iloc[0].flagged == 1:
                st.warning(f"Flagged by anomaly detection (score {a.iloc[0].anomaly_score:.0f}): {a.iloc[0].reasons}")
        rep = REP[REP.account_id == acc_id].sort_values("payment_month")
        figr = px.bar(rep, x="payment_month", y=["emi_due", "emi_paid"], barmode="group",
                      labels={"value": "USD", "payment_month": "Month since origination"},
                      title="Monthly EMI due vs paid")
        figr.add_scatter(x=rep.payment_month, y=rep.days_past_due, name="Days past due", yaxis="y2",
                         mode="lines+markers", line=dict(color="#c62828"))
        figr.update_layout(yaxis2=dict(overlaying="y", side="right", title="DPD"), height=330,
                           margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(figr, use_container_width=True)
        with st.expander("External bureau lines for this customer"):
            st.dataframe(BUR[BUR.customer_id == r.customer_id], hide_index=True, use_container_width=True)
        with st.expander("Collections events on this account"):
            ce = COL[COL.account_id == acc_id]
            if len(ce):
                st.dataframe(ce, hide_index=True, use_container_width=True)
            else:
                st.caption("None.")

# ===================================================================== 3
with tabs[2]:
    st.subheader("Anomaly review (AI feature 2)")
    with st.expander("How this feature works - trigger, false positive, false negative, human step", expanded=False):
        st.markdown(f"""
**What triggers it.** An unsupervised Isolation Forest scores every account on how unusual its repayment and bureau
pattern is, comparing (a) the account's last 3 months against its own first 9 months and (b) the account against
peers of the same loan type x income band (robust z-scores). The top {anomaly.FLAG_RATE:.0%} most unusual accounts
are flagged. Labels are **not** used, so flags are independent of the default model.

**False positive.** A flagged account that is fine - e.g. one large payment missed because of a bank holiday or
a one-off bureau reporting lag, or a high EMI-to-income ratio that is normal for a high-net-worth borrower.
Cost: wasted analyst minutes.

**False negative.** An unflagged account that goes bad - e.g. a slow, steady deterioration that stays inside the
peer range, or fraud that looks like normal repayment. Cost: missed early warning. That is why the list
complements the default model rather than replacing it.

**Human-in-the-loop.** Nothing happens automatically. The analyst reads the reason codes, then records
**Confirm** (escalate to collections / credit review) or **Dismiss** (false positive) with a note. Decisions are
logged with time and reviewer so dismissal rates can be tracked and the threshold tuned.
""")
    sm = anomaly.validation_summary(ANOM)
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Flagged accounts", f"{sm['n_flagged']:,}")
    a2.metric("Default rate - flagged", f"{100 * sm['default_rate_flagged']:.1f}%")
    a3.metric("Default rate - not flagged", f"{100 * sm['default_rate_unflagged']:.1f}%")
    dec = st.session_state["decisions"]
    a4.metric("Reviewed so far", f"{len(dec):,}")
    st.caption("Flag quality check (labels used ONLY here, never to flag): flagged accounts default about "
               f"{sm['default_rate_flagged'] / sm['default_rate_unflagged']:.1f}x as often.")

    fl = ANOM[ANOM.flagged == 1].copy()
    f1, f2, f3 = st.columns(3)
    lens_sel = f1.multiselect("Pattern type", sorted(fl.lens.unique()), default=[], key="anomaly_lens_filter")
    lt_sel = f2.multiselect("Loan type", sorted(fl.loan_type.unique()), default=[],
                            key="anomaly_loan_type_filter")
    status_sel = f3.selectbox("Review status", ["Pending", "Reviewed", "All"])
    if lens_sel:
        fl = fl[fl.lens.isin(lens_sel)]
    if lt_sel:
        fl = fl[fl.loan_type.isin(lt_sel)]
    done = set(dec.account_id) if len(dec) else set()
    if status_sel == "Pending":
        fl = fl[~fl.account_id.isin(done)]
    elif status_sel == "Reviewed":
        fl = fl[fl.account_id.isin(done)]
    st.write(f"**{len(fl):,}** accounts in the review list (highest anomaly score first)")
    show = fl[["account_id", "loan_type", "anomaly_score", "lens", "pd_gbm", "reasons"]].rename(
        columns={"pd_gbm": "model PD"})
    show["model PD"] = (100 * show["model PD"]).round(1)
    st.dataframe(show.head(300), hide_index=True, use_container_width=True, height=300)

    if len(fl):
        sel = st.selectbox("Select an account to review", fl.account_id.head(300).tolist())
        r = ANOM[ANOM.account_id == sel].iloc[0]
        st.markdown(f"**Why flagged ({r.lens}), anomaly score {r.anomaly_score:.0f}/100:**")
        for part in str(r.reasons).split(" | "):
            st.markdown(f"- {part}")
        st.caption(f"Context: model PD {100 * r.pd_gbm:.1f}% ({r.risk_band}); {int(r.rp_n_missed)} missed EMIs; "
                   f"worst bureau DPD {r.bu_max_dpd if pd.notna(r.bu_max_dpd) else 'n/a'}; "
                   f"{int(r.bu_n_writeoff)} bureau write-offs.")
        rp = REP[REP.account_id == sel].sort_values("payment_month")
        figa = px.line(rp, x="payment_month", y="days_past_due", markers=True,
                       labels={"days_past_due": "Days past due", "payment_month": "Month"})
        figa.update_layout(height=220, margin=dict(t=10, b=10))
        st.plotly_chart(figa, use_container_width=True)
        d1, d2 = st.columns([1, 2])
        reviewer = d1.text_input("Reviewer name", value="")
        note = d2.text_input("Note (optional)", value="")
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("✅ Confirm anomaly", type="primary"):
            save_decision(sel, "Confirmed", reviewer, note, float(r.anomaly_score))
            st.success(f"{sel} confirmed and logged.")
            st.rerun()
        if b2.button("❌ Dismiss (false positive)"):
            save_decision(sel, "Dismissed", reviewer, note, float(r.anomaly_score))
            st.info(f"{sel} dismissed and logged.")
            st.rerun()
    dec = st.session_state["decisions"]
    if len(dec):
        st.markdown("**Decision log**")
        st.dataframe(dec.sort_values("timestamp", ascending=False), hide_index=True, use_container_width=True)
        n_dis = (dec.decision == "Dismissed").mean()
        st.caption(f"Dismissal rate so far: {100 * n_dis:.0f}% (a rising rate is a signal to raise the threshold).")
        st.download_button("Download decision log (CSV)", dec.to_csv(index=False), "review_decisions.csv", "text/csv")
        st.caption("Note: on free hosting the log may reset when the app restarts - download it to keep it. "
                   "In production this writes to a case-management database.")

# ===================================================================== 4
with tabs[3]:
    st.subheader("AI assistant: Ask the Portfolio")
    mode = "AI assistant" if key else "Rule-based fallback (no API key set)"
    st.caption(f"Current mode: {mode}")
    with st.expander("How this feature works - trigger, false positive, false negative, human step"):
        st.markdown("""
**What triggers it.** An analyst types a question. The app sends the question plus a *fact sheet* of pre-computed
aggregate tables (no customer-level rows, no personal data) to the LLM, which must answer only from those tables,
cite them, and decline otherwise. A checker then confirms every figure in the answer exists in the tables.

**False positive.** The assistant answers confidently but wrongly - e.g. it picks the wrong table, compares
different definitions, or phrases a figure that is not in the tables. Mitigation: table citations, the figure
checker (unverified numbers are flagged), temperature 0.

**False negative.** The assistant declines a question the data *can* answer, e.g. because the question names a cut
that is not in the fact sheet (like a three-way cross-tab). The analyst can then use the Portfolio tab filters.

**Human-in-the-loop.** The answer is advisory: the analyst sees the source tables and can open the data sent to the
model. Anything used in a credit decision should be checked against the dashboard table cited.
""")
    st.markdown("**Try a question**")
    examples = ["Highest default rate by loan type", "Default rate by income band",
                "Lowest default rate by region", "Highest-risk employment + income group",
                "Mortgage exposure", "Why do young people default?"]
    ex_cols = st.columns(3)
    for i, ex in enumerate(examples):
        if ex_cols[i % 3].button(ex, key=f"ex{i}"):
            st.session_state["q"] = ex
    with st.form("assistant_question_form", border=True):
        question_col, submit_col = st.columns([12, 2])
        q = question_col.text_input(
            "Your question",
            key="q",
            label_visibility="collapsed",
            placeholder="Ask about default rates, exposure, or compare segments...",
        )
        submitted = submit_col.form_submit_button("Ask", type="primary", help="Send your question")
    st.caption("Type naturally. Press Enter or choose Ask to send; answers use portfolio data only.")
    if submitted and q.strip():
        with st.spinner("Thinking..."):
            res = llm.ask(q, FACTS, api_key=key, model=configured_model, provider=provider,
                          base_url=base_url)
        if res["status"] == "declined":
            st.warning(res["answer"])
        else:
            st.success(res["answer"])
        ids = llm.fact_index(FACTS)
        inv = {v: k for k, v in ids.items()}
        src = ", ".join(f"{s} ({inv.get(s, '?')})" for s in res.get("sources", [])) or "none"
        st.caption(f"Answered by: **{res['mode']}** | Sources: {src}")
        if res.get("note"):
            st.info(res["note"])
        if res.get("unverified"):
            st.error("Figures in this answer could not be matched to the data tables: "
                     + ", ".join(res["unverified"]) + ". Treat with caution.")
        elif res["status"] == "answer":
            st.caption("✔ Every figure in the answer was matched to the data tables.")
        for s in res.get("sources", []):
            nm = inv.get(s)
            if nm in FACTS:
                with st.expander(f"Source table {s}: {nm}"):
                    st.dataframe(pd.DataFrame(FACTS[nm]["rows"]), hide_index=True, use_container_width=True)
# ===================================================================== 5
with tabs[4]:
    st.subheader("Default model")
    m_lr, m_gb = METRICS["lr"], METRICS["gbm"]
    mt = pd.DataFrame([{"Model": "Logistic regression (baseline)", "AUC": m_lr["auc"], "Gini": m_lr["gini"], "KS": m_lr["ks"],
                        "Fold AUC (mean ± sd)": f"{m_lr['fold_auc_mean']:.3f} ± {m_lr['fold_auc_std']:.3f}"},
                       {"Model": "Gradient boosting", "AUC": m_gb["auc"], "Gini": m_gb["gini"], "KS": m_gb["ks"],
                        "Fold AUC (mean ± sd)": f"{m_gb['fold_auc_mean']:.3f} ± {m_gb['fold_auc_std']:.3f}"}])
    st.dataframe(mt, hide_index=True, use_container_width=True)
    st.caption(f"{METRICS['validation']}. {METRICS['n_accounts']:,} accounts, default rate "
               f"{100 * METRICS['default_rate']:.1f}%. Signal in this synthetic data is moderate: Gini ≈ 0.35, "
               "which is typical of application + early-behaviour models.")
    cA, cB = st.columns(2)
    with cA:
        st.markdown("**Feature importance** (permutation, AUC drop on customer-grouped hold-out)")
        ip = IMP.head(15).iloc[::-1]
        figi = px.bar(ip, x="auc_drop", y="feature", orientation="h", error_x="std")
        figi.update_layout(height=420, margin=dict(t=10, b=10))
        st.plotly_chart(figi, use_container_width=True)
    with cB:
        st.markdown("**Rank ordering by risk band** (actual default rate)")
        rb = D.groupby("risk_band").agg(accounts=("account_id", "size"), predicted=("pd_gbm", "mean"),
                                        actual=("target_default", "mean")).reindex(
            ["Low", "Medium", "High", "Very High"]).reset_index()
        rb["predicted"], rb["actual"] = (100 * rb.predicted).round(1), (100 * rb.actual).round(1)
        figb = px.bar(rb, x="risk_band", y=["predicted", "actual"], barmode="group",
                      labels={"value": "Default %", "risk_band": ""})
        figb.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(figb, use_container_width=True)
        st.dataframe(rb, hide_index=True, use_container_width=True)
    with st.expander("Logistic regression coefficients (odds ratios; numeric features standardised)"):
        st.dataframe(LRC.head(25).round(3), hide_index=True, use_container_width=True)

    st.subheader("Post-deployment monitoring")
    st.markdown("""
- **Population stability (PSI)** on the score and top features, monthly: < 0.10 stable, 0.10-0.25 watch, > 0.25 investigate.
- **Performance** once outcomes mature: rolling AUC / KS / Gini on each origination cohort vs the development value; alert if Gini falls more than 5 points.
- **Calibration**: predicted vs actual default by risk band; recalibrate (or retrain) if the gap exceeds a set tolerance.
- **Data quality**: missing-rate and range checks on every input feed (the same checks as the DQ log below).
- **Fairness / compliance**: track approval and default rates by protected groups; gender and marital status are excluded from the model.
- **Governance**: champion/challenger, versioned models, human override logged, scheduled review.
""")
    psi_cols = ["pd_gbm", "annual_income", "loan_amount", "rp_mean_dpd", "bu_max_dpd", "interest_rate_pct", "emi_to_income"]
    pt = monitor.psi_table(D, psi_cols)
    st.markdown("**Live example: PSI, loans originated 2018-2021 vs 2022-2023**")
    st.dataframe(pt, hide_index=True, use_container_width=True)

    st.subheader("Data quality log")
    st.caption("Every issue found during ingestion and the decision taken (no rows were dropped).")
    st.dataframe(DQ, hide_index=True, use_container_width=True)
