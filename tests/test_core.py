import io
import json
import urllib.error

import pandas as pd
import pytest

from src import config as C, ingest, llm, model, monitor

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


def test_ks_perfect_and_random():
    import numpy as np
    y = np.array([0, 0, 1, 1]); assert model.ks_stat(y, np.array([.1, .2, .8, .9])) == 1.0


def test_llm_grounded_and_declines(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    f = json.loads(C.FACTS.read_text())
    r = llm.ask("Which loan type has the highest default rate?", f)
    assert r["status"] == "answer" and "Mortgage" in r["answer"] and not r["unverified"]
    assert llm.ask("What is the weather in Delhi?", f)["status"] == "declined"
    assert llm.ask("Why do mortgages default?", f)["status"] == "declined"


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


def test_groq_request_uses_chat_completions(monkeypatch):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content":
                '{"status":"declined","answer":"Not available from the tables.","sources":[]}'}}]}).encode()

    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["authorization"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    f = json.loads(C.FACTS.read_text())
    result = llm.ask("Question", f, api_key="test-key", provider="groq")

    assert result["mode"] == "llm"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-key"
    assert captured["body"]["model"] == llm.GROQ_DEFAULT_MODEL


def test_groq_http_error_is_described_without_exposing_key(monkeypatch):
    api_key = "test-key"

    def reject_request(request, timeout):
        body = json.dumps({"error": {"message": f"Invalid credential: {api_key}"}}).encode()
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", None, io.BytesIO(body))

    monkeypatch.setattr("urllib.request.urlopen", reject_request)
    f = json.loads(C.FACTS.read_text())
    result = llm.ask("Which region has the lowest default rate?", f,
                     api_key=api_key, provider="groq")

    assert result["mode"] == "rules"
    assert "HTTP 401" in result["note"] and "[redacted]" in result["note"]
    assert api_key not in result["note"]


def test_psi_zero_for_identical():
    s = pd.Series(range(1000)).astype(float)
    assert monitor.psi(s, s) < 1e-6
