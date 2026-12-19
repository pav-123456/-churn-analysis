from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_runs_and_scorer_reacts():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    risk = lambda: float([m.value for m in at.metric if m.label == "Churn probability"][0].strip("%"))
    before = risk()
    [s for s in at.selectbox if s.label == "Contract"][0].select("Two year").run()
    assert not at.exception and risk() < before
