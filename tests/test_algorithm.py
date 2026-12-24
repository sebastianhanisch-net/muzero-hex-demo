"""Regeln, Zufall und Suche gegen Handrechnung und einfache Rechenwege."""

from pathlib import Path

import numpy as np
import pytest

import mzh_brett
import mzh_netz
import mzh_rng
import mzh_suche
import mzh_uct
from conftest import als_menge, verbindet_langsam


def test_splitmix_referenzwerte():
    assert tuple(int(mzh_rng.splitmix_u64(0, i)) for i in range(3)) == mzh_rng.REFERENZ_SEED0


def test_uct_zufall_ist_dieselbe_folge_wie_mzh_rng():
    z = mzh_uct.Zufall(12345, mzh_uct.STROM_UCT, 77)
    assert [z.roh() for _ in range(20)] == [int(x) for x in mzh_rng.roh(12345, mzh_uct.STROM_UCT, 77, np.arange(20))]


def test_verbindung_von_hand(br3):
    spalte = 1 << 1 | 1 << 4 | 1 << 7
    assert bool(br3.verbindet(np.array([spalte], np.uint64))[0])
    # (0,0) und (1,1) sind keine Nachbarn (das Paar von Ecken fehlt), (0,1) und (1,0) schon
    assert not bool(br3.verbindet(np.array([1 << 0 | 1 << 4 | 1 << 8], np.uint64))[0])
    assert bool(br3.verbindet(np.array([1 << 1 | 1 << 3 | 1 << 6], np.uint64))[0])


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_bitbretter_gegen_breitensuche(n):
    br, bi = mzh_brett.Brett(n), mzh_brett.BrettInt(n)
    u = mzh_rng.uniform(5, 3, n, np.arange(150 * n * n)).reshape(150, n * n)
    belegt = u < 0.5
    bits = (belegt * br.einer).sum(1)
    schnell = br.verbindet(bits)
    for s, v in zip(bits.tolist(), schnell.tolist()):
        menge = als_menge(s, n)
        assert v == verbindet_langsam(menge, n)
        assert bi.verbindet_ou(s) == v
        assert bi.verbindet_lr(s) == verbindet_langsam(menge, n, quer=True)


@pytest.mark.parametrize("n", [3, 5, 6])
def test_spiegelung_vertauscht_zeile_und_spalte(n):
    br = mzh_brett.Brett(n)
    bits = (mzh_rng.uniform(6, 3, n, np.arange(20 * n * n)).reshape(20, n * n) < 0.4) * br.einer
    bits = bits.sum(1)
    t = br.T(bits)
    for s, g in zip(bits.tolist(), t.tolist()):
        assert als_menge(g, n) == {(c, r) for r, c in als_menge(s, n)}
        assert br.spiegeln_int(s) == g


def test_kanonische_sicht_und_zurueck():
    br = mzh_brett.Brett(4)
    zuege = [1, 6, 9]                                     # Rot 1, Blau 6, Rot 9; Blau ist am Zug
    me, op = br.kanonisch(zuege)
    assert als_menge(me, 4) == {(2, 1)}                  # Blaus Stein (1,2) gespiegelt
    assert als_menge(op, 4) == {(1, 0), (1, 2)}          # Rots Steine (0,1) und (2,1) gespiegelt
    assert br.absolut(br.tidx[5], 3) == 5 and br.absolut(5, 4) == 5


def test_zug_in_kanonischer_sicht_meldet_den_sieg(br3):
    me = np.array([1 << 1 | 1 << 4], np.uint64)
    m2, o2, sieg = br3.zug(me, np.array([0], np.uint64), np.array([7]))
    assert bool(sieg[0]) and int(m2[0]) == 0
    assert als_menge(int(o2[0]), 3) == {(1, 0), (1, 1), (1, 2)}


def test_eroeffnungen_sind_verschieden_und_reproduzierbar():
    br = mzh_brett.Brett(6)
    a = mzh_brett.eroeffnungen(br, 100, 2, 1000, mzh_rng.STROM_EROEFFNUNG_MESSUNG)
    assert a == mzh_brett.eroeffnungen(br, 100, 2, 1000, mzh_rng.STROM_EROEFFNUNG_MESSUNG)
    assert len({br.kanonisch(z) for z in a}) == 100 and all(len(set(z)) == 2 for z in a)
    assert a[:5] != mzh_brett.eroeffnungen(br, 5, 2, 500, mzh_rng.STROM_EROEFFNUNG_ABSTIMMUNG)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_gewinnfelder_gegen_alle_probezuege(n):
    br = mzh_brett.BrettInt(n)
    u = mzh_rng.uniform(7, 3, n, np.arange(120 * n * n)).reshape(120, n * n)
    for reihe in u:
        steine = sum(1 << i for i in range(n * n) if reihe[i] < 0.45)
        leer = br.FULL & ~steine
        for farbe, test in ((0, br.verbindet_ou), (1, br.verbindet_lr)):
            if test(steine):
                continue
            soll = sum(1 << x for x in range(n * n) if leer >> x & 1 and test(steine | 1 << x))
            assert br.gewinnfelder(steine, leer, farbe) == soll


def test_bruecken_stimmen_mit_der_nachbarschaft_ueberein():
    """Innere Brücke: zwei Steine mit genau zwei gemeinsamen Nachbarfeldern, die nicht selbst benachbart zu den Steinen als Einzelschritt sind."""
    n = 6
    br = mzh_brett.BrettInt(n)
    retten = mzh_uct.bruecken_tabellen(n)
    nachbarn = [{y for y in range(n * n) if br.nb_bit[x] >> y & 1} for x in range(n * n)]
    for x in range(n * n):
        for need, other in retten[0][x]:
            steine = [i for i in range(n * n) if need >> i & 1]
            y = other.bit_length() - 1
            if len(steine) == 2:
                a, b = steine
                assert b not in nachbarn[a]
                assert {x, y} == nachbarn[a] & nachbarn[b]
            else:
                a = steine[0]
                assert a // n in (1, n - 2) and {x, y} <= nachbarn[a] and {x // n, y // n} == {0 if a // n == 1 else n - 1}


def test_softmax_maske_nur_ueber_freie_felder():
    p = mzh_suche.softmax_maske(np.array([[0.0, 0.0, 5.0]], np.float32), np.array([[True, True, False]]))
    assert p[0].tolist() == [0.5, 0.5, 0.0]


def test_bester_zug_meiste_besuche_bei_gleichstand_der_bessere_wert():
    N = np.array([[3, 5, 5]], np.float32)
    W = np.array([[3, 1, 4]], np.float32)
    assert mzh_suche.bester_zug(N, W)[0] == 2


def test_nachbar_index_des_netzes_ist_die_hex_nachbarschaft():
    n = 5
    idx = mzh_netz.nachbar_index(n)
    br = mzh_brett.BrettInt(n)
    for x in range(n * n):
        kern = {int(i) for i in idx[x] if i < n * n}
        assert kern == {y for y in range(n * n) if br.nb_bit[x] >> y & 1} | {x}


def test_uct_nimmt_den_sofortigen_gewinn():
    u = mzh_uct.Uct(5)
    rot = sum(1 << (r * 5 + 2) for r in range(4))
    blau = sum(1 << (r * 5) for r in range(4))
    besuche, zug = u.besuche(rot, blau, 0, 50, 1, 1)
    assert zug in (21, 22) and besuche[zug] == 50 and sum(besuche) == 50


def test_uct_zieht_reproduzierbar_auf_freie_felder():
    u = mzh_uct.Uct(6)
    rot, blau, farbe = mzh_uct.absolute_steine(u.br, [14, 21, 15])
    a = u.zug(rot, blau, farbe, 200, 3, 9)
    assert a == u.zug(rot, blau, farbe, 200, 3, 9)
    assert not (rot | blau) >> a & 1 and farbe == 1
    besuche, _ = u.besuche(rot, blau, farbe, 200, 3, 9)
    assert sum(besuche) == 200 and all(besuche[i] == 0 for i in range(36) if (rot | blau) >> i & 1)


def test_abstimmung_und_messung_teilen_keine_stellung():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mzh_messen", Path(__file__).resolve().parent.parent / "tools" / "mzh_messen.py")
    messen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(messen)
    br = messen.brett()
    mess = {br.kanonisch(z) for z in messen.eroeffnungen("messung", messen.C.MESS_EROEFFNUNGEN)}
    abstimm = {br.kanonisch(z) for z in messen.eroeffnungen("abstimmung", messen.C.ABSTIMM_EROEFFNUNGEN)}
    assert len(mess) == len(abstimm) == 100 and not mess & abstimm


@pytest.mark.parametrize("n", [3, 4])
def test_uct_gibt_rave_ein_brett_auf_dem_der_sieger_verbunden_ist(n, monkeypatch):
    """Auch wenn die Suche in einem entschiedenen Knoten endet, gehört der Gewinnzug zum Brett, aus dem die RAVE-Statistik gefüllt wird."""
    u = mzh_uct.Uct(n, c=0.0, rave=0.05, bruecke=False, ausbau=1)
    gesehen = []
    echt = mzh_uct._mit_siegzug

    def merke(a):
        rot, blau = echt(a)
        gesehen.append(u.br.verbindet_ou(rot) if a.farbe == 0 else u.br.verbindet_lr(blau))
        return rot, blau

    monkeypatch.setattr(mzh_uct, "_mit_siegzug", merke)
    u.suche(0, 0, 0, 600, 7, 0)
    assert gesehen and all(gesehen)
