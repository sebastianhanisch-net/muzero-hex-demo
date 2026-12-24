"""Orakel: (1) exakter Löser durch Ausprobieren auf kleinen Brettern gegen beide Suchen, (2) schlichte Objekt-Fassung der PUCT-Suche gegen die vektorisierte,
(3) schlichte Fassung der Suche im gedachten Zustand (MuZero) gegen die vektorisierte,
(4) Vorwärtsrechnung beider Netze Feld für Feld gegen die numpy-Fassung, (5) die Trainingsziele gegen eine Schleife."""

import math
from functools import lru_cache

import numpy as np
import pytest

import mzh_brett
import mzh_daten
import mzh_netz
import mzh_rng
import mzh_suche
import mzh_uct


def loeser(n):
    """gewinnt(rot, blau, farbe): kann der Spieler am Zug bei bestem Spiel gewinnen? (Minimax mit Zwischenspeicher)"""
    br = mzh_brett.BrettInt(n)

    @lru_cache(maxsize=None)
    def gewinnt(rot, blau, farbe):
        leer = br.FULL & ~(rot | blau)
        m = leer
        while m:
            x = m & -m
            m ^= x
            r2, b2 = (rot | x, blau) if farbe == 0 else (rot, blau | x)
            if (br.verbindet_ou(r2) if farbe == 0 else br.verbindet_lr(b2)) or not gewinnt(r2, b2, 1 - farbe):
                return True
        return False

    def gute_zuege(rot, blau, farbe):
        aus = []
        for x in range(n * n):
            if (rot | blau) >> x & 1:
                continue
            r2, b2 = (rot | 1 << x, blau) if farbe == 0 else (rot, blau | 1 << x)
            if (br.verbindet_ou(r2) if farbe == 0 else br.verbindet_lr(b2)) or not gewinnt(r2, b2, 1 - farbe):
                aus.append(x)
        return aus

    return br, gewinnt, gute_zuege


def stellungen(n, anzahl, steine, seed):
    br = mzh_brett.Brett(n)
    return mzh_brett.eroeffnungen(br, anzahl, steine, seed, mzh_rng.STROM_EROEFFNUNG_PRUEFUNG)


@pytest.mark.parametrize("n", [3, 4])
def test_der_erste_spieler_gewinnt_das_leere_brett(n):
    _, gewinnt, _ = loeser(n)
    assert gewinnt(0, 0, 0)


@pytest.mark.parametrize("n,steine", [(3, 2), (4, 5)])
def test_uct_findet_gewinnzuege_auf_kleinen_brettern(n, steine):
    _, gewinnt, gute = loeser(n)
    br = mzh_brett.BrettInt(n)
    # geprüft wird die Einstellung, mit der die Messungen laufen; mit c = 0 ohne Abstimmung hat die Suche keine Konvergenzgarantie
    u = mzh_uct.Uct(n, **mzh_daten.abschnitt("abstimmung")["stark"])
    geprueft = 0
    for i, z in enumerate(stellungen(n, 25, steine, 40 + n)):
        rot, blau, farbe = mzh_uct.absolute_steine(br, z)
        if br.verbindet_ou(rot) or br.verbindet_lr(blau) or not gewinnt(rot, blau, farbe):
            continue
        geprueft += 1
        for seed in (8, 9, 10):
            assert u.zug(rot, blau, farbe, 3000, seed, i) in gute(rot, blau, farbe), (z, seed)
    assert geprueft >= 8


def gleichverteilt(me, op):
    """Ersatznetz ohne Wissen: alle Züge gleich, Bewertung 0."""
    return np.zeros((len(me), 9), np.float32), np.zeros(len(me), np.float32)


def test_puct_findet_gewinnzuege_auf_3x3_ohne_netzwissen():
    n = 3
    _, gewinnt, gute = loeser(n)
    br = mzh_brett.Brett(n)
    bi = mzh_brett.BrettInt(n)
    geprueft = 0
    for z in stellungen(n, 25, 2, 43):
        rot, blau, farbe = mzh_uct.absolute_steine(bi, z)
        if bi.verbindet_ou(rot) or bi.verbindet_lr(blau) or not gewinnt(rot, blau, farbe):
            continue
        geprueft += 1
        me, op = br.stellungen([z])
        N, W, _ = mzh_suche.Suche(br).lauf(me, op, 3000, gleichverteilt)
        zug = br.absolut(int(mzh_suche.bester_zug(N, W)[0]), len(z))
        assert zug in gute(rot, blau, farbe), z
    assert geprueft >= 8


# ----- schlichte PUCT-Fassung -----

class _Knoten:
    pass


def puct_schlicht(br, me, op, sims, bewerte, c=1.5, fpu=0.2):
    def neu(me, op, ende):
        k = _Knoten()
        k.me, k.op, k.ende = me, op, ende
        if ende:
            k.v = -1.0
            return k
        a_me, a_op = np.array([me], np.uint64), np.array([op], np.uint64)
        k.frei = br.frei(a_me, a_op)[0]
        logit, v = bewerte(a_me, a_op)
        k.P = mzh_suche.softmax_maske(logit, k.frei[None])[0]
        k.v = float(v[0])
        k.N, k.W, k.kind = np.zeros(br.N), np.zeros(br.N), {}
        return k

    wurzel = neu(me, op, False)
    for _ in range(sims):
        k, pfad = wurzel, []
        while True:
            q = np.where(k.N > 0, k.W / np.maximum(k.N, 1), k.v - fpu)
            wert = q + c * k.P * math.sqrt(k.N.sum() + 1) / (1 + k.N)
            wert[~k.frei] = -1e18
            a = int(wert.argmax())
            pfad.append((k, a))
            ch = k.kind.get(a)
            if ch is None:
                m2, o2, sieg = br.zug(np.array([k.me], np.uint64), np.array([k.op], np.uint64), np.array([a]))
                ch = k.kind[a] = neu(int(m2[0]), int(o2[0]), bool(sieg[0]))
                break
            if ch.ende:
                break
            k = ch
        v = ch.v
        for k, a in reversed(pfad):
            v = -v
            k.W[a] += v
            k.N[a] += 1
    return wurzel.N


def pseudonetz(n):
    """Deterministische, unterschiedliche Bewertungen aus den Brettern (kein Netz nötig)."""
    def f(me, op):
        with np.errstate(over="ignore"):
            mix = (me * np.uint64(0x9E3779B97F4A7C15)) ^ (op * np.uint64(0xBF58476D1CE4E5B9))
            x = (mix[:, None] + np.arange(n * n, dtype=np.uint64)[None, :] * np.uint64(0x94D049BB133111EB)) >> np.uint64(40)
        u = x.astype(np.float64) / float(1 << 24)
        return (3 * u).astype(np.float32), (2 * u[:, 0] - 1).astype(np.float32)
    return f


@pytest.mark.parametrize("sims", [1, 17, 120])
def test_vektorisierte_puct_gleich_der_schlichten(sims):
    n = 4
    br = mzh_brett.Brett(n)
    pos = stellungen(n, 12, 3, 45) + stellungen(n, 6, 9, 46)
    pos = [z for z in pos if not _beendet(n, z)]
    me, op = br.stellungen(pos)
    N, _, _ = mzh_suche.Suche(br).lauf(me, op, sims, pseudonetz(n))
    for i in range(len(pos)):
        assert np.array_equal(N[i], puct_schlicht(br, int(me[i]), int(op[i]), sims, pseudonetz(n)))
    assert (N.sum(1) == sims).all()


def _beendet(n, zuege):
    bi = mzh_brett.BrettInt(n)
    rot, blau, _ = mzh_uct.absolute_steine(bi, zuege)
    return bi.verbindet_ou(rot) or bi.verbindet_lr(blau)


# ----- Suche im gedachten Zustand -----

class Pseudomodell:
    """Modell ohne Netz, mit verschiedenen, festen Antworten (nur Addition, Multiplikation und Rest; kein BLAS)."""

    def __init__(self, n):
        self.N = n * n

    def darstellung(self, me, op):
        bits = np.arange(self.N, dtype=np.uint64)
        m = ((me[:, None] >> bits) & np.uint64(1)).astype(np.float64)
        o = ((op[:, None] >> bits) & np.uint64(1)).astype(np.float64)
        return m * 0.37 - o * 0.21 + np.arange(self.N) * 0.013

    def dynamik(self, s, a):
        s = s * 0.9 + 0.1 * np.roll(s, 1, axis=1)
        s[np.arange(len(a)), a] += 0.5 + a * 0.01
        return s

    def vorhersage(self, s):
        logit = (np.modf(s * 17.31)[0] * 3).astype(np.float32)
        v = (np.modf(s.sum(1) * 3.7)[0]).astype(np.float32)
        return logit, v, -np.ones(len(s), np.float32)


def puct_modell_schlicht(br, me, op, sims, modell, c=1.5, fpu=0.2):
    def neu(s, frei):
        k = _Knoten()
        k.s = s
        logit, v, _ = modell.vorhersage(s)
        k.P = mzh_suche.softmax_maske(logit, frei[None])[0]
        k.v = float(v[0])
        k.N, k.W, k.kind = np.zeros(br.N), np.zeros(br.N), {}
        k.frei = frei
        return k

    wurzel = neu(modell.darstellung(np.array([me], np.uint64), np.array([op], np.uint64)), br.frei(np.array([me], np.uint64), np.array([op], np.uint64))[0])
    alles = np.ones(br.N, bool)
    for _ in range(sims):
        k, pfad = wurzel, []
        while True:
            q = np.where(k.N > 0, k.W / np.maximum(k.N, 1), k.v - fpu)
            wert = q + c * k.P * math.sqrt(k.N.sum() + 1) / (1 + k.N)
            wert[~k.frei] = -1e18
            a = int(wert.argmax())
            pfad.append((k, a))
            kind = k.kind.get(a)
            if kind is None:
                kind = k.kind[a] = neu(modell.dynamik(k.s, np.array([a])), alles)
                break
            k = kind
        v = kind.v
        for k, a in reversed(pfad):
            v = -v
            k.W[a] += v
            k.N[a] += 1
    return wurzel.N


@pytest.mark.parametrize("sims", [1, 9, 80])
def test_vektorisierte_modellsuche_gleich_der_schlichten(sims):
    n = 3
    br = mzh_brett.Brett(n)
    pos = stellungen(n, 10, 2, 61) + stellungen(n, 5, 4, 62)
    pos = [z for z in pos if not _beendet(n, z)]
    me, op = br.stellungen(pos)
    N, _, _ = mzh_suche.SucheModell(br).lauf(me, op, sims, Pseudomodell(n))
    for i in range(len(pos)):
        assert np.array_equal(N[i], puct_modell_schlicht(br, int(me[i]), int(op[i]), sims, Pseudomodell(n))), pos[i]
    assert (N.sum(1) == sims).all()
    assert (N[~br.frei(me, op)] == 0).all()                     # belegte Felder nur an der Wurzel ausgeblendet


# ----- Netze Feld für Feld -----

def _faltung(d, name, x, n):
    W, b = d[f"{name}.weight"].astype(float), d[f"{name}.bias"].astype(float)
    z = np.zeros((W.shape[0], n, n))
    for r in range(n):
        for c in range(n):
            summe = b.copy()
            for dr, dc in ((-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0)):
                if 0 <= r + dr < n and 0 <= c + dc < n:
                    summe += W[:, :, 1 + dr, 1 + dc] @ x[:, r + dr, c + dc]
            z[:, r, c] = np.maximum(summe, 0)
    return z


def _eingabe(me, op, n):
    x = np.zeros((7, n, n))
    for i in range(n * n):
        r, c = divmod(i, n)
        m, o = me >> i & 1, op >> i & 1
        x[:3, r, c] = m, o, 1 - m - o
        x[3, r, c], x[4, r, c], x[5, r, c], x[6, r, c] = r == 0, r == n - 1, c == 0, c == n - 1
    return x


def _lecke(a):
    return np.where(a > 0, a, 0.1 * a)


def az_schlicht(d, me, op):
    n, _, L = (int(x) for x in d["meta"])
    x = _eingabe(me, op, n)
    for l in range(L):
        z = _faltung(d, f"conv{l}", x, n)
        x = x + z if l else z
    logit = np.tensordot(d["pol.weight"].astype(float)[0, :, 0, 0], x, axes=1).ravel() + float(d["pol.bias"][0])
    v = _lecke(np.tensordot(d["val.weight"].astype(float)[:, :, 0, 0], x, axes=1) + d["val.bias"].astype(float)[:, None, None]).ravel()
    h = _lecke(d["f1.weight"].astype(float) @ v + d["f1.bias"])
    return logit, math.tanh(float((d["f2.weight"].astype(float) @ h + d["f2.bias"])[0]))


def mz_schlicht(d, me, op, zuege):
    n, _, LH, LG, LF = (int(x) for x in d["meta"])
    skala = lambda s: s / (math.sqrt(float((s * s).mean())) + 1e-5)
    x = _faltung(d, "h0", _eingabe(me, op, n), n)
    for l in range(1, LH):
        x = x + _faltung(d, f"h{l}", x, n)
    s = skala(x)
    rand = _eingabe(0, 0, n)[3:]
    for a in zuege:
        ebene = np.zeros((1, n, n))
        ebene[0][divmod(a, n)] = 1
        x = s + _faltung(d, "g0", np.concatenate([s, ebene, rand]), n)
        for l in range(1, LG):
            x = x + _faltung(d, f"g{l}", x, n)
        s = skala(x).transpose(0, 2, 1)
    x = s
    for l in range(LF):
        x = x + _faltung(d, f"f{l}", x, n)
    logit = np.tensordot(d["pol.weight"].astype(float)[0, :, 0, 0], x, axes=1).ravel() + float(d["pol.bias"][0])

    def kopf(faltung, f1, f2):
        k = _lecke(np.tensordot(d[f"{faltung}.weight"].astype(float)[:, :, 0, 0], x, axes=1) + d[f"{faltung}.bias"].astype(float)[:, None, None]).ravel()
        h = _lecke(d[f"{f1}.weight"].astype(float) @ k + d[f"{f1}.bias"])
        return float((d[f"{f2}.weight"].astype(float) @ h + d[f"{f2}.bias"])[0])

    return logit, math.tanh(kopf("val", "v1", "v2")), kopf("end", "e1", "e2")


def test_az_netz_gegen_die_schlichte_faltung():
    import mzh_constants as C
    import mzh_daten as D
    pfad = D.gewichte("az", C.SEEDS[0], C.MARKEN[-1])
    d = mzh_netz.lade(pfad)
    br = mzh_brett.Brett(C.N_BRETT)
    me, op = br.stellungen(stellungen(C.N_BRETT, 3, 5, 47))
    logit, v = mzh_netz.Netz(pfad)(me, op)
    for i in range(3):
        l2, v2 = az_schlicht(d, int(me[i]), int(op[i]))
        assert logit[i] == pytest.approx(l2, abs=2e-3)
        assert float(v[i]) == pytest.approx(v2, abs=2e-3)


def test_modellnetz_gegen_die_schlichte_faltung():
    import mzh_constants as C
    import mzh_daten as D
    pfad = D.gewichte("mz", C.SEEDS[0], C.MARKEN[-1])
    d = mzh_netz.lade(pfad)
    netz = mzh_netz.ModellNetz(pfad)
    br = mzh_brett.Brett(C.N_BRETT)
    me, op = br.stellungen(stellungen(C.N_BRETT, 2, 4, 49))
    zuege = [[3, 17], [3, 17]]
    s = netz.darstellung(me, op)
    for k in range(2):
        s = netz.dynamik(s, np.array([zuege[0][k], zuege[1][k]]))
    logit, v, ende = netz.vorhersage(s)
    for i in range(2):
        l2, v2, e2 = mz_schlicht(d, int(me[i]), int(op[i]), zuege[i])
        assert logit[i] == pytest.approx(l2, abs=3e-3)
        assert float(v[i]) == pytest.approx(v2, abs=3e-3)
        assert float(ende[i]) == pytest.approx(e2, abs=3e-2)


def test_grosse_stapel_gleich_kleine():
    import mzh_constants as C
    import mzh_daten as D
    br = mzh_brett.Brett(C.N_BRETT)
    me, op = br.stellungen(stellungen(C.N_BRETT, 9, 6, 48))
    netz = mzh_netz.Netz(D.gewichte("az", 1, C.MARKEN[0]))
    a, b = mzh_netz.Stapelweise(netz, 4)(me, op), netz(me, op)
    assert a[0] == pytest.approx(b[0], abs=1e-4) and a[1] == pytest.approx(b[1], abs=1e-4)
    m1 = mzh_netz.ModellNetz(D.gewichte("mz", 1, C.MARKEN[0]), portion=4)
    m2 = mzh_netz.ModellNetz(D.gewichte("mz", 1, C.MARKEN[0]), portion=64)
    s1, s2 = m1.darstellung(me, op), m2.darstellung(me, op)
    assert s1 == pytest.approx(s2, abs=1e-4)
    z = np.arange(len(me)) % 25
    assert m1.vorhersage(m1.dynamik(s1, z))[1] == pytest.approx(m2.vorhersage(m2.dynamik(s2, z))[1], abs=1e-4)


# ----- Trainingsziele -----

def test_trainingsziele_gegen_eine_schleife():
    import mzh_ziele
    p = mzh_ziele.Puffer(20, 9)
    rng = np.random.default_rng(3)
    for T in (5, 7, 4, 6):                                        # vier Partien, der Ring läuft über (22 > 20)
        rest = np.arange(T, 0, -1)
        z = np.where((rest - 1) % 2 == 0, 1.0, -1.0)
        pi = rng.random((T, 9)).astype(np.float32)
        p.lege(np.arange(T, dtype=np.uint64), np.zeros(T, np.uint64), pi, z, rng.integers(0, 9, T), rest)
    j = np.array([2, 5, 11, 17, 19])
    zufall = rng.random((len(j), 5))
    pz, gueltig, zz, ende, a = p.folgen(j, 5, zufall)
    for b, start in enumerate(j):
        rest = p.rest[start]
        for k in range(6):
            assert bool(gueltig[b, k]) == (k < rest) and bool(ende[b, k]) == (k >= rest)
            assert zz[b, k] == p.z[start] * (-1) ** k
            if k < rest:
                assert np.array_equal(pz[b, k], p.pi[(start + k) % p.G])
            else:
                assert not pz[b, k].any()
        for k in range(5):
            assert a[b, k] == (p.a[(start + k) % p.G] if k < rest else min(int(zufall[b, k] * 9), 8))
