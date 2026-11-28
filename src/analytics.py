"""Stage 2 - portfolio analytics: segment tables, insights and the 'fact sheet'
that grounds the LLM assistant (every number the LLM may quote lives here)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .ingest import AGE_ORDER, INCOME_ORDER

T = C.TARGET

DIMENSIONS = {  # key -> (column, human label)
    "loan_type": ("loan_type", "Loan type"),
    "employment_type": ("employment_type", "Employment type"),
    "income_band": ("income_band", "Income band"),
    "region": ("region", "Region"),
    "age_band": ("age_band", "Age band"),
    "city_tier": ("city_tier", "City tier"),
    "disbursal_channel": ("disbursal_channel", "Disbursal channel"),
    "housing_type": ("housing_type", "Housing type"),
    "education_level": ("education_level", "Education"),
    "occupation_sector": ("occupation_sector", "Occupation sector"),
    "gender": ("gender", "Gender"),
    "origination_year": ("origination_year", "Origination year"),
}
ORDERS = {"income_band": INCOME_ORDER, "age_band": AGE_ORDER}


def segment_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True)
    t = g.agg(accounts=(T, "size"), defaults=(T, "sum"), exposure_usd=("loan_amount", "sum"),
              avg_loan_usd=("loan_amount", "mean")).reset_index()
    t["default_rate_pct"] = (100 * t.defaults / t.accounts).round(2)
    total_exp = df.loan_amount.sum()
    t["share_of_exposure_pct"] = (100 * t.exposure_usd / total_exp).round(2)
    defaulted_exp = df.loc[df[T] == 1].groupby(by, observed=True).loan_amount.sum().rename("defaulted_exposure_usd")
    t = t.merge(defaulted_exp.reset_index(), on=by, how="left").fillna({"defaulted_exposure_usd": 0})
    t["exposure_usd"] = t.exposure_usd.round(0)
    t["avg_loan_usd"] = t.avg_loan_usd.round(0)
    t["defaulted_exposure_usd"] = t.defaulted_exposure_usd.round(0)
    if isinstance(by, str) and by in ORDERS:
        t[by] = pd.Categorical(t[by], ORDERS[by], ordered=True)
        t = t.sort_values(by)
        t[by] = t[by].astype(str)
    return t.reset_index(drop=True)


def cross_table(df: pd.DataFrame, row: str, col: str, min_n: int = 1) -> pd.DataFrame:
    t = df.groupby([row, col], observed=True).agg(accounts=(T, "size"), default_rate_pct=(T, "mean")).reset_index()
    t["default_rate_pct"] = (100 * t.default_rate_pct).round(2)
    return t[t.accounts >= min_n]


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    t = df.assign(quarter=df.origination_date.dt.to_period("Q").astype(str))
    return segment_table(t, "quarter")


# ------------------------------------------------------------- fact sheet
def _records(t: pd.DataFrame) -> list[dict]:
    return json.loads(t.to_json(orient="records"))


def build_facts(df: pd.DataFrame, scores: pd.DataFrame, anomalies: pd.DataFrame, metrics: dict,
                importance: pd.DataFrame, collections: pd.DataFrame) -> dict:
    d = df.merge(scores[["account_id", "pd_gbm", "risk_band"]], on="account_id", how="left")
    facts: dict = {}
    facts["portfolio_overall"] = {
        "description": "Whole portfolio headline numbers (one row).",
        "rows": [{"accounts": int(len(d)), "customers": int(d.customer_id.nunique()),
                  "defaults": int(d[T].sum()), "default_rate_pct": round(100 * d[T].mean(), 2),
                  "total_exposure_usd": round(float(d.loan_amount.sum())),
                  "defaulted_exposure_usd": round(float(d.loc[d[T] == 1].loan_amount.sum())),
                  "avg_loan_usd": round(float(d.loan_amount.mean())),
                  "origination_period": f"{d.origination_date.min().date()} to {d.origination_date.max().date()}"}]}
    for key, (col, label) in DIMENSIONS.items():
        facts[f"by_{key}"] = {"description": f"Accounts, defaults, default rate and exposure by {label.lower()}.",
                              "rows": _records(segment_table(d, col))}
    facts["by_risk_band"] = {
        "description": "Model risk band (out-of-fold predicted PD) with actual default rate - shows model rank-ordering.",
        "rows": _records(segment_table(d, "risk_band").set_index("risk_band")
                         .loc[["Low", "Medium", "High", "Very High"]].reset_index())}
    for r, c in [("employment_type", "income_band"), ("loan_type", "employment_type"),
                 ("region", "employment_type"), ("loan_type", "income_band")]:
        facts[f"cross_{r}_x_{c}"] = {
            "description": f"Cross-cut: accounts and default rate by {r} x {c}.",
            "rows": _records(cross_table(d, r, c))}
    facts["by_missed_payments_12m"] = {
        "description": "Default rate by number of missed EMI payments in the 12-month repayment window.",
        "rows": _records(segment_table(d.assign(missed_payments=d.rp_n_missed.clip(upper=3).astype(int)
                                                .map(lambda x: "3+" if x >= 3 else str(x))), "missed_payments"))}
    facts["by_bureau_writeoffs"] = {
        "description": "Default rate by number of written-off external credit lines in the customer's bureau file.",
        "rows": _records(segment_table(d.assign(bureau_writeoffs=d.bu_n_writeoff.clip(upper=2).astype(int)
                                                .map(lambda x: "2+" if x >= 2 else str(x))), "bureau_writeoffs"))}
    facts["trend_by_origination_quarter"] = {
        "description": "Default rate by quarter of loan origination.", "rows": _records(monthly_trend(d))}

    # collections
    k = collections.copy()
    k["action_type"] = k.action_type.replace({"SMS-Email": "SMS/Email Notice"})
    ka = k.groupby("action_type").agg(events=("collection_event_id", "size"),
                                      amount_recovered_usd=("amount_recovered", "sum"),
                                      payment_received_events=("outcome", lambda s: int((s == "Payment Received").sum()))
                                      ).reset_index()
    ka["amount_recovered_usd"] = ka.amount_recovered_usd.round(2)
    facts["collections_by_action"] = {"description": "Collections events, recoveries by action type.",
                                      "rows": _records(ka)}
    facts["collections_summary"] = {
        "description": "Total recovered amount and distinct accounts covered by collections events.",
        "rows": [{"total_recovered_usd": round(float(k.amount_recovered.sum()), 2),
                  "accounts_covered": int(k.account_id.nunique())}]}
    cov = d.assign(has_collections=np.where(d.co_n_events > 0, "Yes", "No"))
    facts["by_collections_coverage"] = {
        "description": "Accounts with vs without any collections event, and their default rate.",
        "rows": _records(segment_table(cov, "has_collections"))}

    # model + anomalies
    facts["model_performance"] = {
        "description": "Default model validation (5-fold grouped out-of-fold). Gini = 2*AUC-1.",
        "rows": [{"model": "Logistic regression (baseline)", **{k_: metrics["lr"][k_] for k_ in ("auc", "gini", "ks")}},
                 {"model": "Gradient boosting", **{k_: metrics["gbm"][k_] for k_ in ("auc", "gini", "ks")}}]}
    facts["top_model_features"] = {
        "description": "Permutation importance (AUC drop when the feature is shuffled) for the gradient boosting model.",
        "rows": _records(importance.head(10).round(4))}
    fl, rest = anomalies[anomalies.flagged == 1], anomalies[anomalies.flagged == 0]
    facts["anomaly_summary"] = {
        "description": "Anomaly detection: flagged accounts and their default rate vs unflagged.",
        "rows": [{"flagged_accounts": int(len(fl)), "flag_rate_pct": round(100 * len(fl) / len(anomalies), 2),
                  "default_rate_flagged_pct": round(100 * fl[T].mean(), 2),
                  "default_rate_unflagged_pct": round(100 * rest[T].mean(), 2)}]}
    return facts


# ---------------------------------------------------------------- insights
def build_insights(facts: dict) -> list[dict]:
    def rows(k): return pd.DataFrame(facts[k]["rows"])
    ov = facts["portfolio_overall"]["rows"][0]
    out = []

    inc = rows("by_income_band").set_index("income_band")
    lo, hi = inc.loc["<30k"], inc.loc["120k+"]
    out.append({
        "title": "Income is the strongest segmentation lever",
        "evidence": (f"Default rate falls from {lo.default_rate_pct:.1f}% (<30k income) to "
                     f"{hi.default_rate_pct:.1f}% (120k+), a {lo.default_rate_pct / hi.default_rate_pct:.1f}x spread, "
                     f"against a {ov['default_rate_pct']:.1f}% portfolio average."),
        "so_what": (f"The <30k band is only {100 * lo.accounts / ov['accounts']:.1f}% of accounts, so a tighter "
                    "income-based cap or pricing floor cuts losses with little volume loss; the 30-60k band "
                    f"({100 * inc.loc['30-60k'].accounts / ov['accounts']:.1f}%) is where most excess defaults actually sit.")})

    lt = rows("by_loan_type").set_index("loan_type")
    m = lt.loc["Mortgage"]
    out.append({
        "title": "Mortgages are the concentration risk",
        "evidence": (f"Mortgages default at {m.default_rate_pct:.1f}% (next highest "
                     f"{lt.drop('Mortgage').default_rate_pct.max():.1f}%) and hold {m.share_of_exposure_pct:.0f}% of "
                     f"portfolio exposure from only {100 * m.accounts / ov['accounts']:.0f}% of accounts."),
        "so_what": ("Secured does not mean safe here: defaulted mortgage exposure is the largest loss pool. "
                    "Review LTV/underwriting and collateral recovery for mortgages before adjusting any other product.")})

    ct = rows("cross_employment_type_x_income_band")
    ct = ct[ct.accounts >= 50].sort_values("default_rate_pct", ascending=False)
    top = ct.iloc[0]
    sal = ct[(ct.employment_type == "Salaried") & (ct.income_band == top.income_band)]
    sal_txt = f" vs {sal.iloc[0].default_rate_pct:.1f}% for Salaried in the same band" if len(sal) else ""
    ct2 = rows("cross_loan_type_x_employment_type")
    mu = ct2[(ct2.loan_type == "Mortgage") & (ct2.employment_type == "Unemployed")]
    mu_txt = (f" Unemployed mortgage borrowers reach {mu.iloc[0].default_rate_pct:.1f}% "
              f"({int(mu.iloc[0].accounts)} accounts).") if len(mu) else ""
    out.append({
        "title": "Cross-cut: employment risk persists after controlling for income",
        "evidence": (f"Highest-risk cell with >=50 accounts: {top.employment_type} in {top.income_band} at "
                     f"{top.default_rate_pct:.1f}% ({int(top.accounts)} accounts){sal_txt}.{mu_txt}"),
        "so_what": ("Unemployed-status borrowers are risky even at mid incomes, so income alone is not enough. "
                    "Use an employment x income grid for policy rules, with the strictest limits for "
                    "Unemployed on mortgages.")})

    ag = rows("by_age_band").set_index("age_band")
    out.append({
        "title": "Young borrowers default roughly twice as often as older ones",
        "evidence": (f"18-25: {ag.loc['18-25'].default_rate_pct:.1f}% vs 56+: {ag.loc['56+'].default_rate_pct:.1f}%; "
                     f"18-25 is {100 * ag.loc['18-25'].accounts / ov['accounts']:.0f}% of accounts."),
        "so_what": ("Thin-file young borrowers need lower starting limits and graduated limit increases. Age is a "
                    "sensitive attribute: confirm with compliance before using it directly in decisions.")})

    mp = rows("by_missed_payments_12m").set_index("missed_payments")
    bw = rows("by_bureau_writeoffs").set_index("bureau_writeoffs")
    rg, ch, ci = rows("by_region"), rows("by_disbursal_channel"), rows("by_city_tier")
    spread = max(x.default_rate_pct.max() - x.default_rate_pct.min() for x in (rg, ch, ci))
    out.append({
        "title": "Behaviour beats geography: missed payments and bureau write-offs carry the signal",
        "evidence": (f"0 missed EMIs -> {mp.loc['0'].default_rate_pct:.1f}% default; 3+ missed -> "
                     f"{mp.loc['3+'].default_rate_pct:.1f}%. Bureau write-offs 0 -> {bw.loc['0'].default_rate_pct:.1f}%, "
                     f"2+ -> {bw.loc['2+'].default_rate_pct:.1f}%. Region, channel and city tier all stay within "
                     f"{spread:.1f} percentage points of each other."),
        "so_what": ("Put early-warning triggers on the first missed EMI and on bureau write-offs; do not spend "
                    "effort on region, channel or city-tier strategies, since the data shows no meaningful differences there.")})
    return out
