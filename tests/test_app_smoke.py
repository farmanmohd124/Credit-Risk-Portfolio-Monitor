"""Smoke test: executes app/app.py top-to-bottom against lightweight stand-ins for
streamlit and plotly, so data/logic errors are caught without a browser.
(Run `streamlit run app/app.py` for the real visual check.)"""
import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class W:
    """Generic widget stand-in: context manager + sensible widget return values."""
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def multiselect(self, label, options=None, default=None, **k): return []
    def selectbox(self, label, options=None, index=0, **k): return list(options)[index]
    def text_input(self, *a, **k): return k.get("value", "")
    def button(self, *a, **k): return False
    def __getattr__(self, name):
        return lambda *a, **k: W()
    def __iter__(self): return iter([])


def _install_stubs():
    st = types.ModuleType("streamlit")
    w = W()
    st.__getattr__ = lambda n: getattr(w, n)
    st.sidebar = W()
    st.session_state = {}
    st.secrets = {}
    st.cache_data = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]
    st.cache_resource = st.cache_data
    st.columns = lambda spec: [W() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs = lambda labels: [W() for _ in labels]
    for n in ("multiselect", "selectbox", "text_input", "button"):
        setattr(st, n, getattr(w, n))
    sys.modules["streamlit"] = st
    px = types.ModuleType("plotly.express")
    px.__getattr__ = lambda n: (lambda *a, **k: W())
    pl = types.ModuleType("plotly")
    pl.express = px
    sys.modules["plotly"], sys.modules["plotly.express"] = pl, px


def test_app_runs():
    _install_stubs()
    runpy.run_path(str(ROOT / "app" / "app.py"), run_name="__main__")
