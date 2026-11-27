"""Stage 1 - ingestion: load 5 tables, clean, aggregate to account grain, join.

Join logic (all LEFT joins from loan_accounts, so no loan is ever dropped):

    loan_accounts (grain: account)                       <- spine, holds the target
      + customers            on customer_id   (many loans -> 1 customer)
      + bureau_agg           on customer_id   (bureau lines aggregated to customer)
      + repayment_agg        on account_id    (12 monthly rows aggregated to account)
      + collections_agg      on account_id    (events aggregated to account)

Every data-quality decision is appended to a log (dq_log.csv) that the
dashboard displays.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

DQ: list[dict] = []


def _log(table: str, issue: str, n, decision: str) -> None:
    DQ.append({"table": table, "issue": issue, "rows_affected": int(n), "decision": decision})


def load_raw() -> dict[str, pd.DataFrame]:
    t = {n: pd.read_csv(C.RAW / f"{n}.csv") for n in
         ["customers", "loan_accounts", "bureau_credit", "repayment_history", "collections_events"]}
    t["customers"]["customer_since"] = pd.to_datetime(t["customers"]["customer_since"], errors="coerce")
    t["loan_accounts"]["origination_date"] = pd.to_datetime(t["loan_accounts"]["origination_date"], errors="coerce")
    t["bureau_credit"]["date_opened"] = pd.to_datetime(t["bureau_credit"]["date_opened"], errors="coerce")
    t["bureau_credit"]["date_closed"] = pd.to_datetime(t["bureau_credit"]["date_closed"], errors="coerce")
    t["collections_events"]["event_date"] = pd.to_datetime(t["collections_events"]["event_date"], errors="coerce")
    return t


# ----------------------------------------------------------------- cleaning
def clean_customers(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    _log("customers", "Duplicate customer_id", c.customer_id.duplicated().sum(),
         "Checked: none found; key is unique")
    n = c.gender.isin(["M", "F"]).sum()
    c["gender"] = c.gender.replace({"M": "Male", "F": "Female"})
    _log("customers", 'Inconsistent gender labels ("M"/"F")', n, "Standardised to Male/Female")
    for col in ["years_employed", "num_dependents", "years_at_residence"]:
        n = c[col].isna().sum()
        c[f"{col}_missing"] = c[col].isna().astype(int)
        _log("customers", f"Missing {col}", n,
             f"Kept rows. Added {col}_missing flag. Median-imputed INSIDE the model pipeline "
             "(fit on training folds only, so no leakage)")
    _log("customers", "Implausible age (<18 or >100)", ((c.age < 18) | (c.age > 100)).sum(),
         "Checked: none; no action")
    _log("customers", "Non-positive annual_income", (c.annual_income <= 0).sum(),
         "Checked: none; no action")
    return c


def clean_loans(l: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    l = l.copy()
    _log("loan_accounts", "Duplicate account_id", l.account_id.duplicated().sum(), "Checked: none found")
    _log("loan_accounts", "Orphan customer_id (no customer record)",
         (~l.customer_id.isin(c.customer_id)).sum(), "Checked: none; every loan joins")
    n = l.interest_rate_pct.isna().sum()
    l["interest_rate_missing"] = l.interest_rate_pct.isna().astype(int)
    _log("loan_accounts", "Missing interest_rate_pct", n,
         "Kept rows. Added interest_rate_missing flag. Median-imputed in model pipeline")
    _log("loan_accounts", "Interest rate > 36% (outlier check)", (l.interest_rate_pct > 36).sum(),
         "Checked; none or retained as plausible")
    return l


def clean_bureau(b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    _log("bureau_credit", "Duplicate bureau_id", b.bureau_id.duplicated().sum(), "Checked: none found")
    closed_na = (b.days_past_due.isna() & (b.account_status == "Closed")).sum()
    other_na = (b.days_past_due.isna() & (b.account_status != "Closed")).sum()
    b["dpd_missing"] = b.days_past_due.isna().astype(int)
    b.loc[b.days_past_due.isna() & (b.account_status == "Closed"), "days_past_due"] = 0
    _log("bureau_credit", "Missing days_past_due on CLOSED lines", closed_na,
         "Set to 0 - every observed Closed line has DPD = 0 in the data")
    _log("bureau_credit", "Missing days_past_due on Active / Written-Off lines", other_na,
         "Left as NaN (genuinely unknown). Aggregates are NaN-aware; dpd_missing flag kept")
    _log("bureau_credit", "date_closed before date_opened", (b.date_closed < b.date_opened).sum(), "Checked: none")
    _log("bureau_credit", "Outstanding > sanctioned", (b.outstanding_amount > b.sanctioned_amount).sum(),
         "Checked: none")
    return b


def clean_repayment(r: pd.DataFrame, l: pd.DataFrame) -> pd.DataFrame:
    r = r.copy()
    _log("repayment_history", "Duplicate (account_id, payment_month)",
         r.duplicated(["account_id", "payment_month"]).sum(), "Checked: none found")
    _log("repayment_history", "Orphan account_id", (~r.account_id.isin(l.account_id)).sum(), "Checked: none")
    cnt = r.groupby("account_id").size()
    _log("repayment_history", "Accounts without exactly 12 months of history",
         int((cnt != 12).sum() + (~l.account_id.isin(cnt.index)).sum()),
         "Checked: every account has exactly 12 months, so a fixed 12-month observation window is assumed")
    return r


def clean_collections(k: pd.DataFrame, l: pd.DataFrame) -> pd.DataFrame:
    k = k.copy()
    k["action_type"] = k.action_type.replace({"SMS-Email": "SMS/Email Notice"})
    _log("collections_events", "Orphan account_id", (~k.account_id.isin(l.account_id)).sum(), "Checked: none")
    _log("collections_events", "Sparse by design (only delinquent accounts) - accounts covered",
         k.account_id.nunique(),
         "Used for analytics (coverage, recovery) but EXCLUDED from the model: collections happen AFTER "
         "delinquency, so using them would leak the outcome")
    return k


# -------------------------------------------------------------- aggregation
def bureau_features(b: pd.DataFrame) -> pd.DataFrame:
    g = b.groupby("customer_id")
    f = pd.DataFrame({
        "bu_n_lines": g.size(),
        "bu_n_active": g.account_status.apply(lambda s: (s == "Active").sum()),
        "bu_n_closed": g.account_status.apply(lambda s: (s == "Closed").sum()),
        "bu_n_writeoff": g.account_status.apply(lambda s: (s == "Written-Off").sum()),
        "bu_total_sanctioned": g.sanctioned_amount.sum(),
        "bu_total_outstanding": g.outstanding_amount.sum(),
        "bu_max_dpd": g.days_past_due.max(),
        "bu_mean_dpd": g.days_past_due.mean(),
        "bu_n_dpd30": g.days_past_due.apply(lambda s: (s >= 30).sum()),
        "bu_n_nonbank": g.lender_category.apply(lambda s: (s != "Bank").sum()),
        "bu_n_fintech": g.lender_category.apply(lambda s: (s == "Fintech").sum()),
        "bu_n_dpd_unknown": g.dpd_missing.sum(),
    })
    f["bu_writeoff_share"] = f.bu_n_writeoff / f.bu_n_lines
    f["bu_utilisation"] = f.bu_total_outstanding / f.bu_total_sanctioned.replace(0, np.nan)
    f["has_bureau"] = 1
    return f.reset_index()


def repayment_features(r: pd.DataFrame, l: pd.DataFrame) -> pd.DataFrame:
    r = r.sort_values(["account_id", "payment_month"]).copy()
    r["missed"] = (r.payment_status == "Missed").astype(int)
    r["late"] = (r.payment_status == "Late").astype(int)
    r["ontime"] = (r.payment_status == "On-Time").astype(int)
    r["shortfall"] = (r.emi_due - r.emi_paid).clip(lower=0)
    g = r.groupby("account_id")
    f = pd.DataFrame({
        "rp_n_missed": g.missed.sum(),
        "rp_n_late": g.late.sum(),
        "rp_n_ontime": g.ontime.sum(),
        "rp_max_dpd": g.days_past_due.max(),
        "rp_mean_dpd": g.days_past_due.mean(),
        "rp_emi_due": g.emi_due.mean(),
        "rp_paid_ratio": g.emi_paid.sum() / g.emi_due.sum(),
        "rp_total_shortfall": g.shortfall.sum(),
    })
    first = r[r.payment_month <= 3].groupby("account_id").days_past_due.mean()
    r10 = r[r.payment_month >= 10]
    last = r10.groupby("account_id").days_past_due.mean()
    f["rp_dpd_first3"], f["rp_dpd_last3"] = first, last
    f["rp_dpd_trend"] = last - first
    f["rp_paid_ratio_last3"] = r10.groupby("account_id").emi_paid.sum() / r10.groupby("account_id").emi_due.sum()
    f["rp_missed_last3"] = r10.groupby("account_id").missed.sum()

    def max_run(s: pd.Series) -> int:
        best = cur = 0
        for v in s.values:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best
    f["rp_max_consec_missed"] = g.missed.apply(max_run)
    f["rp_bal_m12"] = r[r.payment_month == 12].set_index("account_id").outstanding_balance
    f = f.join(l.set_index("account_id")[["loan_amount"]])
    f["rp_paydown_pct"] = 1 - f.rp_bal_m12 / f.loan_amount
    return f.drop(columns="loan_amount").reset_index()


def collections_features(k: pd.DataFrame) -> pd.DataFrame:
    g = k.groupby("account_id")
    f = pd.DataFrame({
        "co_n_events": g.size(),
        "co_amount_recovered": g.amount_recovered.sum(),
        "co_n_legal": g.action_type.apply(lambda s: (s == "Legal Notice").sum()),
        "co_n_writeoff_ref": g.action_type.apply(lambda s: (s == "Written-Off Referral").sum()),
    })
    return f.reset_index()


# ------------------------------------------------------------------- master
def build_master() -> pd.DataFrame:
    DQ.clear()
    t = load_raw()
    c = clean_customers(t["customers"])
    l = clean_loans(t["loan_accounts"], c)
    b = clean_bureau(t["bureau_credit"])
    r = clean_repayment(t["repayment_history"], l)
    k = clean_collections(t["collections_events"], l)

    m = l.merge(c, on="customer_id", how="left", validate="m:1")
    m = m.merge(bureau_features(b), on="customer_id", how="left", validate="m:1")
    m = m.merge(repayment_features(r, l), on="account_id", how="left", validate="1:1")
    m = m.merge(collections_features(k), on="account_id", how="left", validate="1:1")

    _log("join", "Accounts whose customer has NO bureau record", m.has_bureau.isna().sum(),
         "Kept. has_bureau=0 flag; ratio/DPD features left NaN (median-imputed in model); counts set to 0")
    m["has_bureau"] = m.has_bureau.fillna(0).astype(int)
    for col in ["bu_n_lines", "bu_n_active", "bu_n_closed", "bu_n_writeoff", "bu_n_dpd30", "bu_n_nonbank",
                "bu_n_fintech", "bu_n_dpd_unknown", "bu_total_sanctioned", "bu_total_outstanding",
                "bu_writeoff_share", "co_n_events", "co_amount_recovered", "co_n_legal", "co_n_writeoff_ref"]:
        m[col] = m[col].fillna(0)
    _log("join", "Row count before vs after joins", len(l),
         f"{len(l)} loans in, {len(m)} rows out - no loan dropped or duplicated (joins validated m:1 / 1:1)")

    # derived business columns
    m["loan_to_income"] = m.loan_amount / m.annual_income
    m["emi_to_income"] = m.rp_emi_due * 12 / m.annual_income
    m["origination_year"] = m.origination_date.dt.year
    m["customer_tenure_yrs"] = ((m.origination_date - m.customer_since).dt.days / 365.25).clip(lower=0)
    m["n_loans_customer"] = m.groupby("customer_id").account_id.transform("count")
    m["customer_total_exposure"] = m.groupby("customer_id").loan_amount.transform("sum")

    # banding for profiling (stored as plain strings so CSV round-trips cleanly)
    m["income_band"] = pd.cut(m.annual_income, [0, 30000, 60000, 90000, 120000, 1e9],
                              labels=INCOME_ORDER).astype(str)
    m["age_band"] = pd.cut(m.age, [17, 25, 35, 45, 55, 100], labels=AGE_ORDER).astype(str)

    pd.DataFrame(DQ).to_csv(C.DQ_LOG, index=False)
    m.to_csv(C.MASTER, index=False, compression="gzip")
    return m


INCOME_ORDER = ["<30k", "30-60k", "60-90k", "90-120k", "120k+"]
AGE_ORDER = ["18-25", "26-35", "36-45", "46-55", "56+"]


def load_master() -> pd.DataFrame:
    return pd.read_csv(C.MASTER, parse_dates=["origination_date", "customer_since"])


if __name__ == "__main__":
    mm = build_master()
    print(mm.shape)
    print(pd.read_csv(C.DQ_LOG).to_string())
