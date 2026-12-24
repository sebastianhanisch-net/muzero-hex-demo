"""Verdikte an von Hand gesetzten Werten: jeder Zweig, jede Schwelle und jede Zahl im Text."""

import pytest

import mzh_evaluation as ev


def test_feld_name():
    assert ev.feld_name(0) == "a1" and ev.feld_name(4) == "e1" and ev.feld_name(5) == "a2" and ev.feld_name(24) == "e5"


@pytest.mark.parametrize("ja,sieger_modell,art", [(0.9, 0, "success"), (0.4, 0, "warning"), (0.9, 1, "warning"), (0.4, 1, "warning")])
def test_verdict_modell_partie_zu_ende(ja, sieger_modell, art):
    a, text = ev.verdict_modell(True, ja, 0, sieger_modell, 0.123, 3)
    assert a == art and "Nach 3 Zügen" in text and "**zu Ende**, Rot hat gewonnen" in text and "12,3 %" in text
    assert ("richtig erkannt" in text) == (ja > 0.5) and ("**nicht erkannt**" in text) == (ja <= 0.5)
    assert ("**richtig**." in text) == (sieger_modell == 0) and ("**falsch**" in text) == (sieger_modell == 1)


@pytest.mark.parametrize("p,art,wort", [(0.2, "success", "kein Fehlalarm"), (0.5, "success", "kein Fehlalarm"), (0.51, "warning", "Fehlalarm")])
def test_verdict_modell_partie_laeuft(p, art, wort):
    a, text = ev.verdict_modell(False, p, None, 0, 0.0, 1)
    assert a == art and "Nach einem Zug" in text and "**noch**" in text and f"**{wort}**" in text and "0,0 %" in text


def _paare(*werte):
    return [list(w) for w in werte]


def test_verdict_kurve_abstand_schrumpft_in_jedem_schritt():
    art, text = ev.verdict_kurve([5000, 10000, 40000], _paare([98, 99, 100, 97], [85, 88, 90, 84], [54, 55, 53, 56]))
    assert art == "info" and "braucht MuZero ohne Regeln im Modell mehr Partien" in text and "in jedem Schritt" in text
    assert "nach 5\u00a0000 Partien 98,5 %" in text and "nach 40\u00a0000 Partien 54,5 %" in text


def test_verdict_kurve_schrumpft_aber_nicht_in_jedem_schritt():
    _, text = ev.verdict_kurve([1, 2, 3], _paare([90] * 4, [95] * 4, [55] * 4))
    assert "schrumpft" in text and "in jedem Schritt" not in text


@pytest.mark.parametrize("punkte", [_paare([59] * 4, [55] * 4), _paare([70] * 4, [75] * 4)])
def test_verdict_kurve_ohne_muster(punkte):
    art, text = ev.verdict_kurve([1, 2], punkte)
    assert art == "info" and "zeigt sich hier nicht" in text and "mehr Partien.**" not in text


@pytest.mark.parametrize("punkte,art,teil", [([60, 56, 70, 58], "warning", "AlphaZero ist hier"), ([40, 44, 30, 20], "success", "MuZero ist hier"),
                                             ([53, 55, 54, 56], "info", "kein"), ([55, 60, 60, 60], "info", "kein")])
def test_verdict_duell(punkte, art, teil):
    a, text = ev.verdict_duell(64, 40000, punkte)
    assert a == art and "40\u00a0000" in text and "**64**" in text
    assert (teil in text) or (teil == "kein" and "nicht." in text)


@pytest.mark.parametrize("az,mz,teil", [([90, 92], [40, 45], "AlphaZero ist deutlich weiter"), ([40, 45], [90, 92], "MuZero ist deutlich weiter"),
                                        ([90, 92], [85, 95], "besteht nicht"), ([90, 92], [80, 70], "besteht nicht")])
def test_verdict_uct(az, mz, teil):
    art, text = ev.verdict_uct(5000, az, mz, "UCT stark")
    assert art == "info" and teil in text and "UCT stark" in text and "5\u00a0000" in text


def test_hand_beispiel_von_hand():
    zeilen = ev.hand_beispiel()
    assert [z["Partie zu Ende"] for z in zeilen] == ["nein"] * 3 + ["ja"] * 3
    # Die Partie endet mit Zug 3, den Spieler A macht: ab A-Sicht +1, B-Sicht −1, abwechselnd weiter
    assert [z["Zielbewertung"] for z in zeilen] == ["+1", "−1", "+1", "−1", "+1", "−1"]
    assert [z["am Zug"] for z in zeilen][:3] == ["Spieler A", "Spieler B", "Spieler A"]


@pytest.mark.parametrize("az,mz,art,wort", [([60.0, 55.0], [70.0, 51.0], "info", "alle vier Netze vorn"), ([40.0, 45.0], [30.0, 49.0], "warning", "stärker als alle vier Netze"),
                                            ([60.0, 55.0], [30.0, 49.0], "info", "nicht alle vier Netze über 50 %")])
def test_verdict_zeit(az, mz, art, wort):
    a, text = ev.verdict_zeit(40000, 64, {"az": [80.0, 81.0], "mz": [70.0, 71.0]}, {"az": (900, az), "mz": (800, mz)})
    assert a == art and wort in text and "900" in text and "800" in text and "80,0 / 81,0" in text


def test_verdict_uct_nennt_die_werte_bei_gleicher_zeit():
    zeit = {"az": (900, [41.0, 42.0]), "mz": (800, [31.0, 32.0])}
    _, text = ev.verdict_uct(5000, [80.0, 81.0], [70.0, 71.0], "UCT stark", zeit)
    assert "41,0 / 42,0" in text and "31,0 / 32,0" in text
    assert "gleicher Rechenzeit" not in ev.verdict_uct(5000, [80.0, 81.0], [70.0, 71.0], "UCT pur")[1]

