"""Post-deployment monitoring helpers (shown on the Model tab)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. <0.10 stable, 0.10-0.25 watch, >0.25 investigate / retrain."""
    edges = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected.dropna(), edges)[0] / max(expected.notna().sum(), 1)
    a = np.histogram(actual.dropna(), edges)[0] / max(actual.notna().sum(), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(df: pd.DataFrame, cols: list[str], split_year: int = 2022) -> pd.DataFrame:
    base, new = df[df.origination_year < split_year], df[df.origination_year >= split_year]
    rows = [{"feature": c, "psi": round(psi(base[c], new[c]), 4)} for c in cols]
    t = pd.DataFrame(rows).sort_values("psi", ascending=False)
    t["status"] = pd.cut(t.psi, [-1, 0.10, 0.25, 99], labels=["Stable", "Watch", "Investigate"]).astype(str)
    return t.reset_index(drop=True)
