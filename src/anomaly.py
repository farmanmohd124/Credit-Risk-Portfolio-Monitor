"""AI feature 2 - anomaly detection with reason codes.

Unsupervised (labels are NOT used to flag), so it can catch patterns the
default model has never seen. Two lenses are combined:

1. OWN HISTORY  - last 3 months vs the same account's first 9 months
   (DPD jump, payment-ratio drop, balance stalling).
2. PEER SEGMENT - robust z-score (median / MAD) against accounts of the same
   loan_type x income_band (falls back to loan_type if the cell has < 30 accounts)
   for repayment and bureau measures.

An IsolationForest on the standardised feature vector ranks accounts by how
multivariate-unusual they are. The top FLAG_RATE of accounts are flagged for
human review; reason codes are the strongest single-feature deviations,
so the analyst always sees WHY an account was flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import config as C

FLAG_RATE = 0.03          # top 3% most unusual accounts go to the review list
MIN_PEER = 30

# feature -> (label, risky direction: +1 means higher is worse, -1 means lower is worse)
PEER_FEATURES = {
    "rp_mean_dpd": ("average days-past-due over 12 months", +1),
    "rp_paid_ratio": ("share of EMI actually paid", -1),
    "rp_total_shortfall": ("total EMI shortfall", +1),
    "bu_max_dpd": ("worst external days-past-due (bureau)", +1),
    "bu_utilisation": ("bureau credit utilisation", +1),
    "bu_writeoff_share": ("share of bureau lines written off", +1),
    "bu_total_outstanding": ("total outstanding at other lenders", +1),
    "emi_to_income": ("EMI burden vs income", +1),
}
OWN_FEATURES = {
    "own_dpd_shift": ("DPD in months 10-12 vs own first 9 months (z)", +1),
    "own_pay_drop": ("payment ratio drop vs own first 9 months", +1),
    "own_stall_months": ("months where balance did not fall", +1),
}


def own_history_features(r: pd.DataFrame) -> pd.DataFrame:
    r = r.sort_values(["account_id", "payment_month"]).copy()
    r["ratio"] = r.emi_paid / r.emi_due.replace(0, np.nan)
    base, rec = r[r.payment_month <= 9], r[r.payment_month >= 10]
    gb, gr = base.groupby("account_id"), rec.groupby("account_id")
    f = pd.DataFrame({
        "base_dpd_mean": gb.days_past_due.mean(), "base_dpd_std": gb.days_past_due.std(),
        "rec_dpd_mean": gr.days_past_due.mean(),
        "base_ratio": gb.ratio.mean(), "rec_ratio": gr.ratio.mean()})
    # floor of 5 days on the std so a perfectly clean history does not explode the z-score
    f["own_dpd_shift"] = (f.rec_dpd_mean - f.base_dpd_mean) / f.base_dpd_std.fillna(0).clip(lower=5)
    f["own_pay_drop"] = f.base_ratio - f.rec_ratio
    r["bal_prev"] = r.groupby("account_id").outstanding_balance.shift(1)
    r["stall"] = (r.outstanding_balance >= r.bal_prev - 0.01).astype(float).where(r.bal_prev.notna())
    f["own_stall_months"] = r.groupby("account_id").stall.sum()
    return f[list(OWN_FEATURES)].reset_index()


def _robust_z(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index, columns=cols, dtype=float)
    size = df.groupby(by)[cols[0]].transform("size")
    seg = pd.Series(np.where(size >= MIN_PEER, df[by[0]] + " | " + df[by[1]], df[by[0]]), index=df.index)
    for c in cols:
        med = df.groupby(seg)[c].transform("median")
        mad = (df[c] - med).abs().groupby(seg).transform("median") * 1.4826
        # if MAD is 0 (very skewed, mostly-zero columns) use std as the scale
        sd = df.groupby(seg)[c].transform("std")
        scale = mad.where(mad > 1e-9, sd).replace(0, np.nan)
        out[c] = ((df[c] - med) / scale).fillna(0)
    return out


def _fmt(v: float, name: str) -> str:
    if name in ("rp_paid_ratio", "bu_utilisation", "bu_writeoff_share", "own_pay_drop", "emi_to_income"):
        return f"{v:.0%}"
    if name in ("bu_total_outstanding", "rp_total_shortfall"):
        return f"${v:,.0f}"
    return f"{v:,.1f}"


def detect(master: pd.DataFrame, repayment: pd.DataFrame, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    own = own_history_features(repayment)
    d = master.merge(own, on="account_id", how="left")
    d["peer_seg_1"] = d.loan_type
    d["peer_seg_2"] = d.income_band.astype(str)
    cols = list(PEER_FEATURES)
    z = _robust_z(d.assign(**{c: d[c] for c in cols}), cols, ["peer_seg_1", "peer_seg_2"])
    # direction-adjust so positive = riskier
    for c, (_, sign) in PEER_FEATURES.items():
        z[c] = z[c] * sign
    own_cols = list(OWN_FEATURES)
    zown = d[own_cols].copy()
    zown["own_dpd_shift"] = zown.own_dpd_shift.fillna(0)
    zown["own_pay_drop"] = zown.own_pay_drop.fillna(0) / 0.15          # 15 pp drop ~ 1 unit
    zown["own_stall_months"] = (zown.own_stall_months.fillna(0) - 0.5) / 1.0

    X = pd.concat([z.clip(-8, 8), zown.clip(-8, 8)], axis=1)
    Xs = StandardScaler().fit_transform(X.fillna(0))
    iso = IsolationForest(n_estimators=300, contamination=FLAG_RATE, random_state=C.RANDOM_STATE, n_jobs=1)
    iso.fit(Xs)
    raw = -iso.score_samples(Xs)                         # higher = more anomalous
    d["anomaly_score"] = (pd.Series(raw).rank(pct=True) * 100).round(1).values
    d["flagged"] = (d.anomaly_score >= 100 * (1 - FLAG_RATE)).astype(int)

    reasons, lens = [], []
    all_z = pd.concat([z, zown], axis=1)
    labels = {**{k: v[0] for k, v in PEER_FEATURES.items()}, **{k: v[0] for k, v in OWN_FEATURES.items()}}
    for i in range(len(d)):
        row = all_z.iloc[i]
        top = row[row > 2.5].sort_values(ascending=False).head(3)
        txt, kinds = [], set()
        for name, val in top.items():
            if name in OWN_FEATURES:
                kinds.add("Own history")
                v = d.at[i, name]
                txt.append(f"{labels[name]}: {_fmt(v, name)}")
            else:
                kinds.add("Peer segment")
                v = d.at[i, name]
                peer_med = d.loc[(d.peer_seg_1 == d.at[i, "peer_seg_1"]), name].median()
                txt.append(f"{labels[name]}: {_fmt(v, name)} vs peer median {_fmt(peer_med, name)} "
                           f"({val:.1f} robust SD worse)")
        reasons.append(" | ".join(txt) if txt else "Unusual combination of several mild deviations")
        lens.append(" + ".join(sorted(kinds)) if kinds else "Multivariate")
    d["reasons"], d["lens"] = reasons, lens

    keep = ["account_id", "customer_id", "loan_type", "employment_type", "income_band", "loan_amount",
            "anomaly_score", "flagged", "lens", "reasons", "rp_n_missed", "rp_mean_dpd", "bu_max_dpd",
            "bu_n_writeoff", "own_dpd_shift", "own_pay_drop", "own_stall_months", C.TARGET]
    out = d[keep].copy()
    if scores is not None:
        out = out.merge(scores[["account_id", "pd_gbm", "risk_band"]], on="account_id", how="left")
    out = out.sort_values("anomaly_score", ascending=False)
    out.to_csv(C.ANOMALIES, index=False, compression="gzip")
    return out


def validation_summary(out: pd.DataFrame) -> dict:
    """Not used for flagging - only to tell the analyst whether flags are worth reviewing."""
    fl, rest = out[out.flagged == 1], out[out.flagged == 0]
    return {"n_flagged": int(len(fl)), "flag_rate": round(len(fl) / len(out), 4),
            "default_rate_flagged": round(float(fl[C.TARGET].mean()), 4),
            "default_rate_unflagged": round(float(rest[C.TARGET].mean()), 4)}
