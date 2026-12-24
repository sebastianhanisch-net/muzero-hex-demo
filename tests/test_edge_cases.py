"""Randfälle: winzige Bretter, ein freies Feld, eine Simulation, Zug-Regler jenseits des Partieendes, gedachte Züge über das Ende hinaus."""

import numpy as np
import pytest

import mzh_brett
import mzh_constants as C
import mzh_evaluation as ev
import mzh_suche
import mzh_uct


def test_brett_mit_einem_feld():
    bi = mzh_brett.BrettInt(1)
    assert bi.verbindet_ou(1) and bi.verbindet_lr(1) and not bi.verbindet_ou(0)


def test_uct_mit_nur_einem_freien_feld_und_einem_durchlauf():
    u = mzh_uct.Uct(3)
    rot, blau = 0b001_101_100, 0b110_010_010                  # nur Feld 0 frei, noch niemand verbunden
    assert not u.br.verbindet_ou(rot) and not u.br.verbindet_lr(blau)
    assert u.zug(rot, blau, 0, 1, 1, 1) == 0


class _Null:
    def darstellung(self, me, op):
        return np.zeros((len(me), 9, 1))

    def dynamik(self, s, a):
        return s

    def vorhersage(self, s):
        return np.zeros((len(s), 9), np.float32), np.zeros(len(s), np.float32), np.zeros(len(s), np.float32)


def test_modellsuche_mit_einer_simulation_und_einem_freien_feld():
    br = mzh_brett.Brett(3)
    me = np.array([0b111_111_110], np.uint64) & np.uint64(0b101_010_110)
    op = np.array([0b111_111_110], np.uint64) ^ me
    N, _, _ = mzh_suche.SucheModell(br).lauf(me, op, 1, _Null())
    assert N.sum() == 1 and N[0, 0] == 1                   # nur Feld 0 ist an der Wurzel frei


@pytest.mark.parametrize("partie", range(C.E1_PARTIEN))
def test_zug_regler_wird_auf_die_letzte_stellung_vor_dem_ende_begrenzt(partie):
    voll = ev.beispiel_partie(partie)["zuege"]
    z, k = ev.stellung(partie, 99)
    assert k == len(voll) - 1 and z == voll[:-1]
    assert ev.stellung(partie, 0) == ([], 0)


@pytest.mark.parametrize("zug", [0, C.ZUG_MAX])
@pytest.mark.parametrize("schritte", C.SCHRITTE)
def test_modellpruefung_an_den_raendern(zug, schritte):
    a = ev.analyse_modell(0, zug, schritte)
    assert len(a["folge"]) == schritte and len(set(a["brett"])) == len(a["brett"])         # nur freie Felder, keine Doppelten
    assert a["anteile"].sum() == pytest.approx(1.0) and 0 <= a["anteil_belegt"] <= 1 and 0 <= a["p_ende"] <= 1
    assert a["zu_ende"] == (schritte >= a["ende_nach"])
    if a["zu_ende"]:
        assert a["sieger"] == (len(ev.beispiel_partie(0)["zuege"]) - 1) % 2
    else:
        assert a["sieger"] is None
    assert a["anteil_belegt"] == pytest.approx(a["anteile"][a["belegt"]].sum())


def test_zufallszuege_nach_dem_ende_sind_fest():
    a, b = ev.zugfolge(1, C.ZUG_MAX, 5), ev.zugfolge(1, C.ZUG_MAX, 5)
    assert a == b and a["echt"] == 1 and len(a["folge"]) == 5
