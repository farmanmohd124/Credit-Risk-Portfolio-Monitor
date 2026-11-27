"""Stage 3 - default model.

* Baseline: logistic regression (scaled, one-hot, median-imputed).
* Challenger: HistGradientBoostingClassifier (shallow, regularised).
* Validation: 5-fold GroupKFold grouped by customer_id (a customer with several
  loans never appears in both train and test), giving an out-of-fold (OOF)
  score for EVERY account. The dashboard shows OOF scores, so no account is
  ever scored by a model that saw its own label.
* Metrics: AUC, Gini (= 2*AUC - 1), KS (max gap between cumulative good/bad).
* Importance: permutation importance (AUC drop) on a customer-grouped hold-out.

Excluded on purpose:
  - collections_* columns (post-delinquency -> leakage)
  - gender and marital_status (protected attributes - fair-lending practice)
  - IDs / dates / banding helper columns
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

CAT = ["loan_type", "loan_purpose", "disbursal_channel", "education_level", "employment_type",
       "occupation_sector", "region", "city_tier", "housing_type"]
NUM = [
    # loan
    "loan_amount", "interest_rate_pct", "interest_rate_missing", "tenure_months", "collateral_flag",
    "loan_to_income", "emi_to_income", "origination_year",
    # customer
    "age", "annual_income", "years_employed", "years_employed_missing", "num_dependents",
    "years_at_residence", "customer_tenure_yrs", "n_loans_customer", "customer_total_exposure",
    # bureau
    "has_bureau", "bu_n_lines", "bu_n_active", "bu_n_closed", "bu_n_writeoff", "bu_writeoff_share",
    "bu_total_sanctioned", "bu_total_outstanding", "bu_utilisation", "bu_max_dpd", "bu_mean_dpd",
    "bu_n_dpd30", "bu_n_nonbank", "bu_n_fintech",
    # repayment (12-month window)
    "rp_n_missed", "rp_n_late", "rp_n_ontime", "rp_max_dpd", "rp_mean_dpd", "rp_paid_ratio",
    "rp_total_shortfall", "rp_dpd_first3", "rp_dpd_last3", "rp_dpd_trend", "rp_paid_ratio_last3",
    "rp_missed_last3", "rp_max_consec_missed", "rp_paydown_pct",
]
FEATURES = NUM + CAT


# ----------------------------------------------------------------- metrics
def ks_stat(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    bad = np.cumsum(y) / max(y.sum(), 1)
    good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(bad - good)))


def metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": round(float(auc), 4), "gini": round(float(2 * auc - 1), 4), "ks": round(ks_stat(y, p), 4)}


# ---------------------------------------------------------------- pipelines
def _prep(scale: bool) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])


def make_lr() -> Pipeline:
    return Pipeline([("prep", _prep(True)),
                     ("clf", LogisticRegression(C=0.3, max_iter=2000, class_weight=None))])


def make_gbm() -> Pipeline:
    return Pipeline([("prep", _prep(False)),
                     ("clf", HistGradientBoostingClassifier(
                         learning_rate=0.05, max_iter=250, max_depth=3, min_samples_leaf=60,
                         l2_regularization=2.0, random_state=C.RANDOM_STATE))])


def reference_row(df: pd.DataFrame) -> dict:
    """'Typical' account (median / mode) used for local driver explanations."""
    ref = {c: float(df[c].median()) for c in NUM}
    ref.update({c: df[c].mode().iloc[0] for c in CAT})
    return ref


# ------------------------------------------------------------------- train
def train_all(df: pd.DataFrame) -> dict:
    X, y, groups = df[FEATURES], df[C.TARGET].values, df.customer_id.values
    oof = {"lr": np.zeros(len(df)), "gbm": np.zeros(len(df))}
    fold_auc = {"lr": [], "gbm": []}
    for tr, te in GroupKFold(n_splits=C.N_FOLDS).split(X, y, groups):
        for name, maker in (("lr", make_lr), ("gbm", make_gbm)):
            mdl = maker().fit(X.iloc[tr], y[tr])
            oof[name][te] = mdl.predict_proba(X.iloc[te])[:, 1]
            fold_auc[name].append(roc_auc_score(y[te], oof[name][te]))

    res = {"n_accounts": int(len(df)), "default_rate": round(float(y.mean()), 4),
           "validation": f"{C.N_FOLDS}-fold GroupKFold by customer_id (out-of-fold scores)"}
    for name in ("lr", "gbm"):
        res[name] = metrics(y, oof[name])
        res[name]["fold_auc_mean"] = round(float(np.mean(fold_auc[name])), 4)
        res[name]["fold_auc_std"] = round(float(np.std(fold_auc[name])), 4)

    # final models on all data (for deployment / local explanations)
    lr = make_lr().fit(X, y)
    gbm = make_gbm().fit(X, y)
    ref = reference_row(df)
    joblib.dump({"pipe": lr, "ref": ref}, C.LR_MODEL)
    joblib.dump({"pipe": gbm, "ref": ref}, C.MODEL)

    # permutation importance on a customer-grouped hold-out
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=C.RANDOM_STATE)
                  .split(X, y, groups))
    g_ho = make_gbm().fit(X.iloc[tr], y[tr])
    pi = permutation_importance(g_ho, X.iloc[te], y[te], scoring="roc_auc", n_repeats=5,
                                random_state=C.RANDOM_STATE, n_jobs=1)
    imp = (pd.DataFrame({"feature": FEATURES, "auc_drop": pi.importances_mean, "std": pi.importances_std})
           .sort_values("auc_drop", ascending=False))
    imp.to_csv(C.IMPORTANCE, index=False)

    # logistic regression odds ratios (standardised numerics => comparable)
    names = lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names],
                          "coef": lr.named_steps["clf"].coef_[0]})
    coefs["odds_ratio"] = np.exp(coefs.coef)
    coefs.reindex(coefs.coef.abs().sort_values(ascending=False).index).to_csv(
        C.PROC / "lr_coefficients.csv", index=False)

    res["holdout_auc_gbm"] = round(float(roc_auc_score(y[te], g_ho.predict_proba(X.iloc[te])[:, 1])), 4)
    res["top_features"] = imp.head(8).feature.tolist()
    C.METRICS.write_text(json.dumps(res, indent=2))

    # scores table
    pd_gbm = oof["gbm"]
    sc = df[["account_id", "customer_id"]].copy()
    sc["pd_gbm"] = pd_gbm
    sc["pd_lr"] = oof["lr"]
    sc["risk_band"] = risk_band(pd_gbm)
    sc["score_rank_pct"] = pd.Series(pd_gbm).rank(pct=True).values
    sc.to_csv(C.SCORES, index=False, compression="gzip")
    return res


BAND_EDGES = [0, 0.10, 0.18, 0.28, 1.01]
BAND_LABELS = ["Low", "Medium", "High", "Very High"]


def risk_band(p) -> pd.Series:
    return pd.cut(pd.Series(p), BAND_EDGES, labels=BAND_LABELS, right=False).astype(str)


# ------------------------------------------------- local explanation (live)
def local_drivers(bundle: dict, row: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Occlusion attribution: how much does the predicted PD change if each
    feature is replaced with the portfolio's typical value? Positive = pushes
    this account's risk UP. Works for any sklearn pipeline (no extra libs)."""
    pipe, ref = bundle["pipe"], bundle["ref"]
    base = float(pipe.predict_proba(row[FEATURES])[:, 1][0])
    variants = []
    for f in FEATURES:
        v = row[FEATURES].copy()
        v[f] = ref[f]
        variants.append(v)
    probs = pipe.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
    out = pd.DataFrame({"feature": FEATURES,
                        "account_value": [row[f].iloc[0] for f in FEATURES],
                        "typical_value": [ref[f] for f in FEATURES],
                        "impact_on_pd": base - probs})
    out["abs"] = out.impact_on_pd.abs()
    return out.sort_values("abs", ascending=False).head(top).drop(columns="abs").reset_index(drop=True)
