"""One command to build every artefact the dashboard needs:  python -m src.build"""
from __future__ import annotations

import json

import pandas as pd

from . import analytics, anomaly, config as C, ingest, model


def main() -> None:
    print("1/5 ingestion ...")
    master = ingest.build_master()
    print(f"    master table: {master.shape[0]:,} accounts x {master.shape[1]} columns")
    print("2/5 model (5-fold grouped CV, LR + gradient boosting) ...")
    metrics = model.train_all(master)
    print(f"    LR  : {metrics['lr']}\n    GBM : {metrics['gbm']}")
    scores = pd.read_csv(C.SCORES)
    print("3/5 anomaly detection ...")
    repay = pd.read_csv(C.RAW / "repayment_history.csv")
    out = anomaly.detect(master, repay, scores)
    summ = anomaly.validation_summary(out)
    print(f"    {summ}")
    print("4/5 analytics + fact sheet ...")
    coll = pd.read_csv(C.RAW / "collections_events.csv")
    imp = pd.read_csv(C.IMPORTANCE)
    facts = analytics.build_facts(master, scores, out, metrics, imp, coll)
    C.FACTS.write_text(json.dumps(facts))
    insights = analytics.build_insights(facts)
    C.INSIGHTS.write_text(json.dumps(insights, indent=2))
    print("5/5 done. Artefacts in", C.PROC)
    for i in insights:
        print("   -", i["title"])


if __name__ == "__main__":
    main()
