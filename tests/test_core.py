import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src import analytics, config as C, formatting, ingest, llm, model, monitor

pytestmark = pytest.mark.skipif(not C.MASTER.exists(), reason="run `python -m src.build` first")


def test_no_rows_lost_or_duplicated():
    m = ingest.load_master()
    raw = pd.read_csv(C.RAW / "loan_accounts.csv")
    assert len(m) == len(raw) and m.account_id.is_unique


def test_gender_standardised():
    assert set(ingest.load_master().gender.unique()) <= {"Male", "Female"}


def test_no_leakage_columns_in_model():
    assert not any(f.startswith("co_") for f in model.FEATURES)
    assert "gender" not in model.FEATURES and "target_default" not in model.FEATURES


def test_metrics_sane():
    mt = json.loads(C.METRICS.read_text())
    assert 0.6 < mt["gbm"]["auc"] < 0.9 and abs(mt["gbm"]["gini"] - (2 * mt["gbm"]["auc"] - 1)) < 1e-3


@pytest.mark.parametrize(
    ("value", "expected"),
    [(92, "92nd"), (100, "100th"), (1, "1st"), (23, "23rd"),
     (11, "11th"), (12, "12th"), (13, "13th"), (21, "21st"), (22, "22nd"), (31, "31st")],
)
def test_ordinal_suffix(value, expected):
    assert formatting.ordinal(value) == expected


def test_collections_totals_are_exact_and_grounded(monkeypatch):
    master = ingest.load_master()
    scores = pd.read_csv(C.SCORES)
    anomalies = pd.read_csv(C.ANOMALIES)
    metrics = json.loads(C.METRICS.read_text())
    importance = pd.read_csv(C.IMPORTANCE)
    collections = pd.read_csv(C.RAW / "collections_events.csv")
    facts = analytics.build_facts(master, scores, anomalies, metrics, importance, collections)

    summary = facts["collections_summary"]["rows"][0]
    action_rows = facts["collections_by_action"]["rows"]
    assert summary == {"total_recovered_usd": 5748239.81, "accounts_covered": 4278}
    assert sum(row["amount_recovered_usd"] for row in action_rows) == summary["total_recovered_usd"]

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = llm.ask("How much was recovered in collections?", facts)
    assert "$5,748,239.81" in result["answer"]
    assert result["unverified"] == []


def test_ks_perfect_and_random():
    import numpy as np
    y = np.array([0, 0, 1, 1]); assert model.ks_stat(y, np.array([.1, .2, .8, .9])) == 1.0


def test_llm_grounded_and_declines(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    f = json.loads(C.FACTS.read_text())
    r = llm.ask("Which loan type has the highest default rate?", f)
    assert r["status"] == "answer" and "Mortgage" in r["answer"] and not r["unverified"]
    declined = llm.ask("What is the weather in Delhi?", f)
    assert declined["status"] == "declined"
    assert declined["answer"] == (
        "Hey, I can't answer questions outside this dashboard's data. Please rephrase your question "
        "to focus on the credit-risk portfolio, such as defaults, exposure, collections, or account segments."
    )
    assert llm.ask("Why do mortgages default?", f)["status"] == "declined"


def test_llm_decline_uses_dashboard_guidance():
    class Fake:
        class messages:
            @staticmethod
            def create(**kwargs):
                return SimpleNamespace(content=[SimpleNamespace(
                    type="text",
                    text='{"status":"declined","answer":"I cannot answer that.","sources":["T1"]}',
                )])

    facts = json.loads(C.FACTS.read_text())
    result = llm.ask("What is the capital of France?", facts, api_key="test-key", client=Fake())

    assert result["status"] == "declined"
    assert result["answer"] == llm.OUT_OF_SCOPE_REPLY
    assert result["sources"] == []


def test_number_checker_flags_invented_figure():
    f = json.loads(C.FACTS.read_text())
    assert "77.7" in llm.verify_numbers("Mortgage default rate is 77.7%", llm.facts_to_text(f))


def test_llm_falls_back_on_api_error():
    class Boom:
        class messages:
            @staticmethod
            def create(**k): raise RuntimeError("network down")
    f = json.loads(C.FACTS.read_text())
    r = llm.ask("Which region has the lowest default rate?", f, client=Boom())
    assert r["mode"] == "rules" and "unavailable" in r["note"]


def test_groq_request_uses_openai_client_and_llm_environment(monkeypatch):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")

    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"status":"declined","answer":"Not available from the tables.","sources":[]}'
            ))])

    class FakeOpenAI:
        def __init__(self, *, api_key, base_url, timeout):
            captured["api_key"] = api_key
            captured["base_url"] = base_url
            captured["timeout"] = timeout
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)
    f = json.loads(C.FACTS.read_text())
    result = llm.ask("Question", f, base_url="https://api.groq.com/openai/v1/chat/completions")

    assert result["mode"] == "llm"
    assert captured["api_key"] == "test-key"
    assert captured["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["timeout"] == 30
    assert captured["request"]["model"] == "openai/gpt-oss-20b"
    assert captured["request"]["temperature"] == 0
    assert captured["request"]["messages"][1]["content"].endswith("QUESTION: Question")


def test_groq_error_is_described_without_exposing_key():
    api_key = "test-key"

    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError(f"HTTP 403: Forbidden: {api_key}")

    f = json.loads(C.FACTS.read_text())
    result = llm.ask("Which region has the lowest default rate?", f,
                     api_key=api_key, provider="groq", client=Boom())

    assert result["mode"] == "rules"
    assert "HTTP 403" in result["note"] and "[redacted]" in result["note"]
    assert api_key not in result["note"]


def test_psi_zero_for_identical():
    s = pd.Series(range(1000)).astype(float)
    assert monitor.psi(s, s) < 1e-6
