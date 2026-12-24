"""Presets: vollständig, gültig, Standard-Preset = Standardeinstellungen; Permalink begrenzt und rastet ein."""

import mzh_constants as C
import mzh_presets as P


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed():
    for preset in C.PRESETS.values():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert spec.optionen is None or wert in spec.optionen


def test_default_preset_is_empty_and_first():
    assert next(iter(C.PRESETS)) == "Fertig trainiert (Voreinstellung)" and C.PRESETS["Fertig trainiert (Voreinstellung)"] == {}


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_begrenzt_und_rastet_ein():
    s = P.SETTING_SPECS
    assert P.begrenze(s["sims_wahl"], "100") == 64 and P.begrenze(s["sims_wahl"], "1000") == 256
    assert P.begrenze(s["zug_slider"], "99") == C.ZUG_MAX and P.begrenze(s["zug_slider"], "-1") == 0
    assert P.begrenze(s["schritte_wahl"], "2") == 1 and P.begrenze(s["schritte_wahl"], "9") == 5
    assert P.begrenze(s["marke_wahl"], "1000000") == C.MARKEN[-1]
    assert P.begrenze(s["gegner_wahl"], "pur") == "pur" and P.begrenze(s["gegner_wahl"], "x") is None
    assert P.begrenze(s["partie_wahl"], "abc") is None
