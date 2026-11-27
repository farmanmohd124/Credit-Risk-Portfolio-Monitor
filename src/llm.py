"""AI feature 1 - "Ask the Portfolio".

Design (how hallucination is prevented):
  1. The LLM never sees raw customer rows. It only receives the FACT SHEET:
     pre-computed aggregate tables (numbered T1, T2, ...) produced by analytics.py.
  2. The system prompt forces: answer ONLY from the tables, quote exact figures,
     cite table ids, and return status="declined" when the tables cannot answer.
  3. A post-check extracts every number from the answer and verifies it exists in
     the fact sheet (tolerance for rounding). Unmatched numbers are shown to the
     analyst as a warning ("unverified figures").
  4. No API key / API error -> deterministic rule-based answerer that reads the
     same tables, so the feature still works and is still grounded.

Data sent to the LLM: the question text + fact-sheet text (aggregates only, no PII).
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd
from openai import OpenAI

GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"


def model_for_provider(provider: str) -> str:
    if provider == "groq":
        return os.getenv("GROQ_MODEL") or os.getenv("LLM_MODEL") or GROQ_DEFAULT_MODEL
    return os.getenv("LLM_MODEL", "claude-sonnet-5-5")


def base_url_for_provider(provider: str, configured_base_url: str | None = None) -> str | None:
    if provider != "groq":
        return None
    base_url = (configured_base_url or os.getenv("LLM_BASE_URL") or GROQ_DEFAULT_BASE_URL).rstrip("/")
    endpoint_suffix = "/chat/completions"
    if base_url.endswith(endpoint_suffix):
        base_url = base_url[:-len(endpoint_suffix)]
    return base_url


SYSTEM_PROMPT = """You are the data assistant inside a credit-risk monitoring dashboard.
You are given FACT TABLES (each with an id such as T3 and a name). They are the ONLY source of truth.

Rules:
1. Answer ONLY using numbers that appear in the fact tables. Never estimate, extrapolate, or use outside knowledge.
2. Quote exact figures (default rates in %, counts, USD amounts) and name the table(s) used, e.g. "(source: T2 by_loan_type)".
3. If the tables cannot answer the question (not in the data, causal 'why' questions, forecasts, individual
   customers, opinions, or anything unrelated to this portfolio), set status to "declined" and say briefly what
   the data does cover.
4. Keep the answer to 1-4 short sentences in plain English. A tiny comparison is fine. No markdown tables.
5. Do not do arithmetic that is not already in a table, except simple comparisons of two quoted numbers.
6. Default = loan flagged target_default=1. Exposure = sum of original loan amounts (USD), not current balance.

Reply with ONLY a JSON object:
{"status": "answer" | "declined", "answer": "<text>", "sources": ["T2", ...]}"""


# ------------------------------------------------------------- fact helpers
def fact_index(facts: dict) -> dict[str, str]:
    """name -> 'T#' id, in a stable order."""
    return {name: f"T{i + 1}" for i, name in enumerate(facts)}


def facts_to_text(facts: dict) -> str:
    ids = fact_index(facts)
    parts = []
    for name, tbl in facts.items():
        df = pd.DataFrame(tbl["rows"])
        parts.append(f"[{ids[name]}] {name} - {tbl['description']}\n{df.to_csv(index=False)}")
    return "\n".join(parts)


_NUM = re.compile(r"(?<![A-Za-z])\$?(\d[\d,]*\.?\d*)\s*([MmKkBb]\b)?")


def _numbers(text: str) -> list[float]:
    vals = []
    for m in _NUM.finditer(text):
        s = m.group(1).replace(",", "")
        if not s or s == ".":
            continue
        try:
            v = float(s)
        except ValueError:
            continue
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get((m.group(2) or "").lower(), 1)
        vals.append(v * mult)
    return vals


def verify_numbers(answer: str, facts_text: str) -> list[str]:
    """Return figures in the answer that cannot be traced to the fact sheet."""
    # reference numbers come from CSV text: split on plain digits (no thousands separators there)
    ref = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", facts_text)] + [50.0, 30e3, 60e3, 90e3, 120e3]   # 50 = min-cell rule; others = income-band labels
    bad = []
    body = re.sub(r"\bT\d+\b", "", answer)               # ignore table ids
    for m in _NUM.finditer(body):
        raw = m.group(0).strip()
        s = m.group(1).replace(",", "")
        try:
            v = float(s) * {"k": 1e3, "m": 1e6, "b": 1e9}.get((m.group(2) or "").lower(), 1)
        except ValueError:
            continue
        if v < 10 and "." not in s:                      # tiny integers: "top 3", "2 groups"
            continue
        tol = max(0.051, abs(v) * 0.006)                 # rounding tolerance (0.6% for $M style rounding)
        if not any(abs(v - r) <= tol for r in ref):
            bad.append(raw)
    return sorted(set(bad))


# ------------------------------------------------------------ LLM caller
def _call_llm(question: str, facts_text: str, api_key: str, model: str, client=None,
              provider: str = "anthropic", base_url: str | None = None) -> str:
    prompt = f"FACT TABLES:\n{facts_text}\n\nQUESTION: {question}"
    if provider == "groq":
        if client is None:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url_for_provider(provider, base_url),
                timeout=30,
            )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=500,
            temperature=0,
        )
        return response.choices[0].message.content or ""

    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model, max_tokens=500, temperature=0, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _error_detail(error: Exception, api_key: str) -> str:
    detail = str(error) or type(error).__name__
    if api_key:
        detail = detail.replace(api_key, "[redacted]")
    return detail.replace("\n", " ")[:240]


# ------------------------------------------------ rule-based fallback
DIM_KEYWORDS = [  # (regex, table name) - word boundaries avoid e.g. "least" matching "east"
    (r"loan type|product|\bmortgages?\b|auto loan|credit card|personal loan|business loan", "by_loan_type"),
    (r"employment|\bemployed\b|\bjobs?\b|salaried|self[- ]employed|\bcontract\b|unemployed", "by_employment_type"),
    (r"\bincome", "by_income_band"),
    (r"\bregions?\b|\bnorth\b|\bsouth\b|\beast\b|\bwest\b|\bcentral\b", "by_region"),
    (r"\bage\b|\bages\b|age band|\byoung|\bolder\b|\belderly", "by_age_band"),
    (r"city tier|\btier\b", "by_city_tier"),
    (r"channel|\bbranch\b|\bonline\b|\bmobile\b|\bdsa\b|\bpartner", "by_disbursal_channel"),
    (r"housing|\brent(ed|ers?)?\b|\bowned\b|\bmortgaged\b", "by_housing_type"),
    (r"education|degree", "by_education_level"),
    (r"\bsectors?\b|industry|occupation", "by_occupation_sector"),
    (r"gender|\bmale\b|\bfemale\b", "by_gender"),
    (r"\byears?\b|\bvintage", "by_origination_year"),
    (r"risk bands?|model band", "by_risk_band"),
    (r"\bmissed\b", "by_missed_payments_12m"),
    (r"write-?offs?|written", "by_bureau_writeoffs"),
]
OFF_TOPIC = r"weather|stock price|forecast|next year|next month|will .* default|\bwhy\b|\bcause|president|recipe|joke|who is|\bceo\b|customer cust\d+|cust\d{4,}"
COL_FOR_TABLE = {"by_loan_type": "loan_type", "by_employment_type": "employment_type",
                 "by_income_band": "income_band", "by_region": "region", "by_age_band": "age_band",
                 "by_city_tier": "city_tier", "by_disbursal_channel": "disbursal_channel",
                 "by_housing_type": "housing_type", "by_education_level": "education_level",
                 "by_occupation_sector": "occupation_sector", "by_gender": "gender",
                 "by_origination_year": "origination_year", "by_risk_band": "risk_band",
                 "by_missed_payments_12m": "missed_payments", "by_bureau_writeoffs": "bureau_writeoffs"}
CROSS = {("by_employment_type", "by_income_band"): "cross_employment_type_x_income_band",
         ("by_loan_type", "by_employment_type"): "cross_loan_type_x_employment_type",
         ("by_region", "by_employment_type"): "cross_region_x_employment_type",
         ("by_loan_type", "by_income_band"): "cross_loan_type_x_income_band"}


def _metric(q: str) -> tuple[str, str]:
    if re.search(r"how many|number of|count|volume", q) and not re.search(r"default rate|rate", q):
        return "accounts", "number of accounts"
    if re.search(r"exposure|amount|outstanding|biggest portfolio|largest portfolio", q):
        return "exposure_usd", "exposure"
    return "default_rate_pct", "default rate"


def _fmt(metric: str, v: float) -> str:
    if metric == "default_rate_pct":
        return f"{v:.2f}%"
    if metric == "exposure_usd":
        return f"${v:,.0f}"
    return f"{v:,.0f}"


def rule_based_answer(question: str, facts: dict) -> dict:
    q = question.lower()
    ids = fact_index(facts)
    if re.search(OFF_TOPIC, q):
        return _decline(facts)
    if ("collections_summary" in facts
            and re.search(r"\bcollections?\b|\brecovered\b|\brecovery\b", q)
            and re.search(r"\bhow much\b|\btotal\b|\bamount\b|\brecovered\b|\brecovery\b", q)):
        table = "collections_summary"
        row = facts[table]["rows"][0]
        return {"status": "answer", "mode": "rules", "sources": [ids[table]],
                "answer": (f"Collections recovered ${row['total_recovered_usd']:,.2f} across "
                           f"{row['accounts_covered']:,} accounts (source: {ids[table]} {table}).")}
    hits = []
    for rx, tbl in DIM_KEYWORDS:
        if tbl in facts and re.search(rx, q) and tbl not in hits:
            hits.append(tbl)
    # drop generic single-word false positives when a more specific table matched
    if not hits:
        if re.search(r"overall|portfolio|total|how many accounts|default rate", q) and "portfolio_overall" in facts:
            r = facts["portfolio_overall"]["rows"][0]
            return {"status": "answer", "mode": "rules", "sources": [ids["portfolio_overall"]],
                    "answer": (f"The portfolio has {r['accounts']:,} loan accounts across {r['customers']:,} customers, "
                               f"{r['defaults']:,} defaults ({r['default_rate_pct']:.2f}%), and total exposure of "
                               f"${r['total_exposure_usd']:,.0f} (source: {ids['portfolio_overall']} portfolio_overall).")}
        return _decline(facts)

    metric, mlabel = _metric(q)
    lowest = bool(re.search(r"lowest|least|smallest|best|safest|minimum", q))
    highest = bool(re.search(r"highest|most|largest|biggest|worst|riskiest|maximum|top", q))

    # two dimensions -> cross table
    if len(hits) >= 2:
        for a in hits:
            for b in hits:
                key = CROSS.get((a, b))
                if key and key in facts:
                    t = pd.DataFrame(facts[key]["rows"])
                    t = t[t.accounts >= 50] if "accounts" in t else t
                    ca, cb = COL_FOR_TABLE[a], COL_FOR_TABLE[b]
                    col = "default_rate_pct" if metric != "accounts" else "accounts"
                    r = t.sort_values(col, ascending=lowest and not highest).iloc[0]
                    word = "lowest" if lowest and not highest else "highest"
                    return {"status": "answer", "mode": "rules", "sources": [ids[key]],
                            "answer": (f"The {word} {('default rate' if col != 'accounts' else 'account count')} "
                                       f"(cells with 50+ accounts) is {r[ca]} x {r[cb]}: "
                                       f"{_fmt(col, r[col])} across {int(r.accounts):,} accounts "
                                       f"(source: {ids[key]} {key}).")}
        hits = hits[:1]

    name = hits[0]
    t = pd.DataFrame(facts[name]["rows"])
    col = COL_FOR_TABLE[name]
    label = col.replace("_", " ")
    if highest or lowest:
        r = t.sort_values(metric, ascending=lowest and not highest).iloc[0]
        word = "lowest" if lowest and not highest else "highest"
        extra = (f" ({int(r.defaults):,} defaults out of {int(r.accounts):,} accounts)"
                 if metric == "default_rate_pct" else "")
        return {"status": "answer", "mode": "rules", "sources": [ids[name]],
                "answer": (f"{r[col]} has the {word} {mlabel} by {label}: {_fmt(metric, r[metric])}{extra} "
                           f"(source: {ids[name]} {name}).")}
    lines = "; ".join(f"{r[col]} {_fmt(metric, r[metric])}" for _, r in t.iterrows())
    return {"status": "answer", "mode": "rules", "sources": [ids[name]],
            "answer": f"{mlabel.capitalize()} by {label}: {lines} (source: {ids[name]} {name})."}


def _decline(facts: dict) -> dict:
    return {"status": "declined", "mode": "rules", "sources": [],
            "answer": ("I can't answer that from this portfolio data. I can answer questions about default rates, "
                       "account counts and exposure by loan type, employment, income, region, age, city tier, channel, "
                       "housing, education, sector or year; cross-cuts such as employment x income; model risk bands; "
                       "missed payments; bureau write-offs; collections; and the anomaly review list.")}


# ------------------------------------------------------------------ public
def ask(question: str, facts: dict, api_key: str | None = None, model: str | None = None,
        client=None, provider: str | None = None, base_url: str | None = None) -> dict:
    """Return {status, answer, sources, mode, unverified, note}."""
    question = (question or "").strip()
    if not question:
        return {"status": "declined", "answer": "Please type a question.", "sources": [], "mode": "none",
                "unverified": []}
    facts_text = facts_to_text(facts)
    ids = fact_index(facts)
    provider = provider or (
        "groq" if (os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"))
        and api_key is None and client is None else "anthropic"
    )
    if provider == "groq":
        key = api_key or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    else:
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if key or client is not None:
        try:
            raw = _call_llm(question, facts_text, key or "", model or model_for_provider(provider),
                            client=client, provider=provider, base_url=base_url)
            res = _parse_json(raw)
            res.setdefault("sources", [])
            res["mode"] = "llm"
            res["unverified"] = verify_numbers(res.get("answer", ""), facts_text) if res.get("status") == "answer" else []
            res["note"] = ""
            return res
        except Exception as e:  # network / auth / parse failure -> degrade gracefully
            res = rule_based_answer(question, facts)
            res["note"] = (
                f"LLM unavailable ({_error_detail(e, key or '')}); "
                "answered by the rule-based fallback instead."
            )
            res["unverified"] = verify_numbers(res["answer"], facts_text) if res["status"] == "answer" else []
            return res
    res = rule_based_answer(question, facts)
    res["note"] = "No LLM API key configured - using the rule-based fallback over the same data tables."
    res["unverified"] = verify_numbers(res["answer"], facts_text) if res["status"] == "answer" else []
    return res
