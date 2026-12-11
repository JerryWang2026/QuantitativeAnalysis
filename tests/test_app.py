"""Smoke tests for the Streamlit UI using the offline demo source."""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from pathlib import Path  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "src" / "qa_data" / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["source"] = "demo"
    at.run()
    return at


def _button(at, key):
    return next(b for b in at.button if b.key == key)


def test_stock_tab_renders_with_custom_params(app):
    assert not app.exception
    app.text_input(key="stock_symbol").input("000001").run()
    app.number_input(key="macd_fast").set_value(8).run()
    assert not app.exception
    assert any("平安银行" in m.value for m in app.markdown)


def test_backtest_and_screen(app):
    _button(app, "bt_run").click().run()
    assert not app.exception
    assert app.session_state.bt["best"] != "buy_and_hold"
    assert any("解读" in m.value for m in app.markdown)
    assert any("不构成任何投资建议" in c.value for c in app.caption)
    _button(app, "sc_run").click().run()
    assert not app.exception
    assert app.selectbox(key="sc_rule").value == app.session_state.bt["best"]
    assert "picks" in app.session_state


def test_add_custom_rule(app):
    app.selectbox(key="new_kind").set_value("rsi").run()
    app.number_input(key="new_low").set_value(25).run()
    _button(app, "add_rule").click().run()
    assert not app.exception
    assert app.session_state.rules[-1]["name"] == "rsi_14_25_70"


def test_stock_tab_fuzzy_search(app):
    app.text_input(key="stock_symbol").input("茅台").run()
    assert not app.exception
    assert any("贵州茅台" in m.value for m in app.markdown)
    app.text_input(key="stock_symbol").input("平安").run()
    assert not app.exception
    pick = app.selectbox(key="stock_pick_平安")
    assert len(pick.options) == 2
    pick.set_value(pick.options[1]).run()
    assert not app.exception
