"""App-Rauchtests: Standard, jedes Preset, jeder Regler an seinen Grenzen (einzeln und alle zusammen), Permalink, PDF."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import mzh_constants as C
import mzh_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
ARTEN = ("slider", "select_slider", "selectbox", "radio")


def _app(params=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_loads_and_shows_the_headline():
    at = _app()
    assert at.title[0].value and len(at.metric) == len(C.SIMS_WERTE) + 3
    assert any("Kernfrage" in m.value for m in at.markdown)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
@pytest.mark.parametrize("seite", ["lo", "hi"])
def test_each_control_at_its_edges(key, seite):
    at = _app()
    spec = P.SETTING_SPECS[key]
    _regler(at, key).set_value(getattr(spec, seite)).run()
    assert not at.exception, (key, seite, [str(e) for e in at.exception])


@pytest.mark.parametrize("seite", ["lo", "hi"])
def test_all_controls_at_once(seite):
    at = _app()
    for key, spec in P.SETTING_SPECS.items():
        _regler(at, key).set_value(getattr(spec, seite))
    at.run()
    assert not at.exception, [str(e) for e in at.exception]


def test_permalink_sets_the_controls():
    at = _app({"s": "256", "k": "5", "m": "5000", "g": "pur", "p": "2", "z": "11"})
    assert _regler(at, "sims_wahl").value == 256 and _regler(at, "schritte_wahl").value == 5 and _regler(at, "marke_wahl").value == 5000
    assert _regler(at, "gegner_wahl").value == "pur" and _regler(at, "partie_wahl").value == 2 and _regler(at, "zug_slider").value == 11


def test_pdf_is_created_only_on_click():
    at = _app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert not at.exception and at.get("download_button")
