"""Partienreihen: jede Eröffnung (2 Zufallssteine) wird zweimal gespielt, mit getauschten Seiten.

Spieler sind Funktionen `zug(listen, nummern) -> Felder`: `listen` sind die bisherigen Zugfolgen (absolute Felder) der Partien, die gerade dran sind,
`nummern` ihre Partienummern. So kann das Netz alle Partien in einem Stapel rechnen, die Baumsuche ohne Netz eine nach der anderen."""

import math

import numpy as np

import mzh_netz
from mzh_suche import Suche, SucheModell, bester_zug, softmax_maske
from mzh_uct import Uct, absolute_steine


def netz_spieler(brett, netz, sims: int):
    """Netz mit `sims` Simulationen; sims = 1 heißt: nur die Zugbewertung des Netzes, ohne Suche."""
    bewerte = netz if isinstance(netz, mzh_netz.Stapelweise) else mzh_netz.Stapelweise(netz)
    suche = Suche(brett)

    def zug(listen, nummern):
        me, op = brett.stellungen(listen)
        if sims <= 1:
            logit, _ = bewerte(me, op)
            kanonisch = softmax_maske(logit, brett.frei(me, op)).argmax(1)
        else:
            N, W, _ = suche.lauf(me, op, sims, bewerte)
            kanonisch = bester_zug(N, W)
        return [brett.absolut(a, len(z)) for a, z in zip(kanonisch, listen)]

    return zug


def modell_spieler(brett, modell, sims: int):
    """MuZero mit `sims` Simulationen im gedachten Zustand; sims = 1 heißt: nur die Zugbewertung an der Wurzel, ohne Suche. `modell`: mzh_netz.ModellNetz."""
    suche = SucheModell(brett)

    def zug(listen, nummern):
        me, op = brett.stellungen(listen)
        if sims <= 1:
            logit, _, _ = modell.vorhersage(modell.darstellung(me, op))
            kanonisch = softmax_maske(logit, brett.frei(me, op)).argmax(1)
        else:
            N, W, _ = suche.lauf(me, op, sims, modell)
            kanonisch = bester_zug(N, W)
        return [brett.absolut(a, len(z)) for a, z in zip(kanonisch, listen)]

    return zug


def uct_spieler(uct: Uct, sims: int, seed: int):
    """Baumsuche ohne Netz; Zufall je Partie und Halbzug aus eigenem Lauf."""

    def zug(listen, nummern):
        aus = []
        for z, nr in zip(listen, nummern):
            rot, blau, farbe = absolute_steine(uct.br, z)
            aus.append(uct.zug(rot, blau, farbe, sims, seed, int(nr) * 64 + len(z)))
        return aus

    return zug


def spiele(brett, spieler_a, spieler_b, eroeffnungen):
    """Partie 2i und 2i+1 beginnen mit Eröffnung i; A spielt in Partie 2i Rot, in 2i+1 Blau.
    Rückgabe: (Punkte von A je Partie [2k], Zugfolgen [2k], Sieger je Partie (0 Rot, 1 Blau))."""
    k = len(eroeffnungen)
    listen = [list(e) for e in eroeffnungen for _ in range(2)]
    a_ist_rot = [True, False] * k
    offen = list(range(2 * k))
    punkte = np.zeros(2 * k)
    sieger = [-1] * (2 * k)
    br = _BrettPruefer(brett)
    while offen:
        halbzug = len(listen[offen[0]])
        assert all(len(listen[i]) == halbzug for i in offen)
        am_zug = halbzug % 2
        gruppen = {"a": [], "b": []}
        for i in offen:
            gruppen["a" if (am_zug == 0) == a_ist_rot[i] else "b"].append(i)
        for name, sp in (("a", spieler_a), ("b", spieler_b)):
            partien = gruppen[name]
            if not partien:
                continue
            zuege = sp([listen[i] for i in partien], partien)
            for i, z in zip(partien, zuege):
                assert z not in listen[i] and 0 <= z < brett.N
                listen[i].append(int(z))
        neu_offen = []
        for i in offen:
            if br.gewonnen(listen[i]):
                s = (len(listen[i]) - 1) % 2
                sieger[i] = s
                punkte[i] = 1.0 if (s == 0) == a_ist_rot[i] else 0.0
            else:
                neu_offen.append(i)
        offen = neu_offen
    return punkte, listen, sieger


class _BrettPruefer:
    """Prüft mit den Python-Ganzzahl-Regeln, ob der letzte Zug gewonnen hat."""

    def __init__(self, brett):
        from mzh_brett import BrettInt
        self.br = BrettInt(brett.n)

    def gewonnen(self, zuege) -> bool:
        rot, blau, farbe = absolute_steine(self.br, zuege)
        zuletzt = 1 - farbe
        return self.br.verbindet_ou(rot) if zuletzt == 0 else self.br.verbindet_lr(blau)


def mittel_se(punkte) -> tuple:
    """Mittel der Punkte über die Eröffnungen (je zwei Partien) und Standardfehler über die Eröffnungen, in Prozent."""
    je = (np.asarray(punkte[0::2]) + np.asarray(punkte[1::2])) / 2
    if len(je) < 2:
        return 100 * float(je.mean()), float("nan")
    return 100 * float(je.mean()), 100 * float(je.std(ddof=1)) / math.sqrt(len(je))
