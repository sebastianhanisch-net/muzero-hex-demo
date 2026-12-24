"""Jede Zahl in README und App: aus mzh_daten.json bzw. den Konstanten nachgerechnet, mit den erwarteten Werten fest im Test.
Nach einer neuen Messung schlägt dieser Test an, bis README und Test nachgezogen sind."""

from pathlib import Path

import pytest

import mzh_constants as C
import mzh_daten as D
import mzh_netz
import mzh_suche

ORDNER = Path(__file__).resolve().parent.parent
README = (ORDNER / "README.md").read_text(encoding="utf-8").replace("\u00a0", " ")
APP = (ORDNER / "app.py").read_text(encoding="utf-8")

DUELL = {5000: ("96,9", "96,8", "97,1"), 10000: ("87,8", "88,0", "88,5"), 20000: ("67,9", "68,9", "67,9"), 30000: ("61,9", "59,0", "58,2"), 40000: ("55,5", "54,8", "53,1")}
UCT = {5000: ("76,5 / 74,5", "27,5 / 1,0"), 10000: ("77,0 / 75,5", "65,0 / 28,0"), 20000: ("78,0 / 78,0", "73,0 / 65,0"), 30000: ("80,0 / 79,0", "76,0 / 76,0"), 40000: ("78,0 / 76,0", "77,5 / 75,5")}
# Gegen UCT stark bei etwa gleicher Rechenzeit (AlphaZero, MuZero)
ZEIT = {5000: ("52,5 / 53,5", "8,5 / 0,5"), 10000: ("58,5 / 58,5", "33,5 / 9,0"), 20000: ("59,0 / 60,0", "51,5 / 40,5"), 30000: ("60,5 / 59,5", "57,5 / 51,0"), 40000: ("60,0 / 60,0", "59,5 / 55,0")}


def _g(x):
    return D.ganz(x).replace("\u00a0", " ")


def _mittel(marke, sims):
    v = D.paarungen(marke, sims)
    return sum(v) / len(v)


@pytest.mark.parametrize("marke", C.MARKEN)
def test_duelltabelle(marke):
    ist = tuple(D.komma(_mittel(marke, s)) for s in C.SIMS_WERTE)
    assert ist == DUELL[marke]
    assert "| " + " | ".join([_g(marke), *ist]) + " |" in README


@pytest.mark.parametrize("marke", C.MARKEN)
def test_tabelle_gegen_uct(marke):
    ist = tuple(D.paar(D.uct_je_seed(v, marke, "stark")) for v in C.VERFAHREN)
    assert ist == UCT[marke]
    assert f"| {_g(marke)} | {ist[0]} | {ist[1]} |" in README


def test_kernaussage_der_abstand_schrumpft_in_jedem_schritt():
    mittel = [_mittel(m, C.SIMS_HAUPT) for m in C.MARKEN]
    assert all(a > b for a, b in zip(mittel, mittel[1:]))
    assert mittel[0] - 50 > 40 and mittel[-1] - 50 < 10
    assert "96,8 % der Punkte" in README and "nur noch 54,8 % der Punkte" in README and "in jedem gemessenen Schritt" in README
    assert "AlphaZero steht schon nach 5 000 Partien bei 76,5 / 74,5 %" in README and "nach 40 000: 78,0 / 76,0 %" in README
    assert "MuZero beginnt bei 27,5 / 1,0 %" in README and "bei 30 000 Partien 76,0 / 76,0 %, bei 40 000 Partien 77,5 / 75,5 %" in README
    az = [_mittel_uct("az", m) for m in C.MARKEN]
    assert max(az) - min(az) < 5          # "legt danach kaum zu"
    assert abs(D.uct_je_seed("mz", 5000, "stark")[0] - D.uct_je_seed("mz", 5000, "stark")[1]) > 20     # "unterscheiden sich stark"


def _mittel_uct(v, marke):
    w = D.uct_je_seed(v, marke, "stark")
    return sum(w) / len(w)


def test_modellpruefung():
    def paar(marke, art, k, feld):
        return D.paar([D.modell(s, marke, art, k)[feld][0] for s in C.SEEDS])

    assert paar(40000, "eigene", 5, "ende_erkannt") == "100,0 / 98,2"
    assert paar(40000, "zufall", 5, "ende_erkannt") == "93,8 / 83,8"
    assert paar(5000, "eigene", 5, "ende_erkannt") == "54,8 / 1,5"
    for text in ("zu 100,0 / 98,2 %", "zu 93,8 / 83,8 %", "erst zu 54,8 / 1,5 %", "weniger als 0,2 %"):
        assert text in README
    assert all(D.modell(s, 40000, art, 5)["anteil_belegt"][0] < 0.2 for s in C.SEEDS for art in ("eigene", "zufall"))
    assert C.MODELL_PARTIEN == 400 and "400 eigene Partien und 400 Zufallspartien" in README
    assert all(z["partien"] == 400 for z in D.abschnitt("modell"))


def test_training_und_rechenzeit():
    az = D.paar([D.training("az", s, 40000)["minuten"] for s in C.SEEDS])
    mz = D.paar([D.training("mz", s, 40000)["minuten"] for s in C.SEEDS])
    assert (az, mz) == ("17,7 / 11,4", "29,8 / 28,4")
    assert f"AlphaZero {az} Minuten, MuZero {mz} Minuten" in README
    assert all(D.training("mz", s, m)["minuten"] > D.training("az", s, m)["minuten"] for s in C.SEEDS for m in C.MARKEN)     # App: "trainiert länger"
    z = f"AlphaZero {D.komma(D.zeit('az', 64)['median_s'], 3)} s, MuZero {D.komma(D.zeit('mz', 64)['median_s'], 3)} s"
    assert z in README


def test_gegner_abstimmung_und_kontrolle():
    a = D.abschnitt("abstimmung")
    assert a["stark"] == {"c": 0.1, "rave": 0.05, "bruecke": True, "ausbau": 12}
    assert a["pur"] == {"c": 0.7, "rave": -1.0, "bruecke": False, "ausbau": 1}
    assert "c = 0,1, RAVE b = 0,05, neuer Knoten ab 12 Besuchen" in README and "UCT pur (c = 0,7)" in README
    k = D.abschnitt("kontrolle")["zeilen"][0]
    assert (k["sims"], k["punkte_stark"]) == (64, 93.5) and "bei 64 Simulationen 93,5 %" in README


def test_messaufbau_und_standardfehler():
    se = [z["se"] for n in ("duelle", "gegen_uct", "ohne_suche", "zeitgleich") for z in D.abschnitt(n)] + [z["se"] for z in D.abschnitt("kontrolle")["zeilen"]]
    assert f"höchstens {D.komma(max(se))} Punkte" in README
    assert C.MESS_EROEFFNUNGEN == 100 and C.EROEFFNUNG_STEINE == 2 and all(z["partien"] == 200 for z in D.abschnitt("duelle") + D.abschnitt("gegen_uct") + D.abschnitt("zeitgleich"))
    assert C.SEED_MESSUNG == 1000 and C.SEED_ABSTIMMUNG == 500
    assert C.SIMS_WERTE == (16, 64, 256) and C.MARKEN == (5000, 10000, 20000, 30000, 40000) and C.SIMS_HAUPT == 64


def test_netzgroessen_und_suchkonstanten():
    az = mzh_netz.Netz(D.gewichte("az", 1, 40000))
    assert (az.L, az.C) == (7, 48) and "7 Schichten, 48 Kanäle" in README
    assert mzh_suche.C_PUCT == 1.5 and "c = 1{,}5" in APP


def test_keine_verbotenen_saetze():
    for text in (README, APP):
        assert "MuZero ist so gut wie AlphaZero" not in text
        assert "verliert sichtbar" not in text
    assert "„Ohne Regeln“ meint die Schritte im Modell" in README
    for vorgabe in ("Drehung", "Spielerwechsel", "Wurzel"):
        assert vorgabe in README and vorgabe in APP


@pytest.mark.parametrize("marke", C.MARKEN)
def test_tabelle_bei_gleicher_zeit(marke):
    ist = tuple(D.paar(D.zeitgleich_je_seed(v, marke)) for v in C.VERFAHREN)
    assert ist == ZEIT[marke]
    assert f"| {_g(marke)} | {ist[0]} | {ist[1]} |" in README


def test_gleiche_zeit_faktoren_und_kernsatz():
    assert [(D.faktor(v)["sims"], D.faktor(v)["sims_uct"]) for v in C.VERFAHREN] == [(64, 590), (64, 600)]
    for v in C.VERFAHREN:
        f = D.faktor(v)
        assert 0.8 < f["uct_s"] / f["netz_s"] < 1.25          # "etwa gleiche Zeit"
        assert all(D.zeitgleich(v, s, m)["sims_uct"] == f["sims_uct"] for s in C.SEEDS for m in C.MARKEN)
    assert "590 (AlphaZero) bzw. 600 (MuZero) Durchläufe" in README
    assert "AlphaZero nach 40 000 Partien noch 60,0 / 60,0 % und MuZero 59,5 / 55,0 %" in README
    assert "nach 5 000 Partien sind es 52,5 / 53,5 % und 8,5 / 0,5 %" in README
    assert "ev.verdict_zeit" in APP and "etwa gleiche Zeit" in APP

