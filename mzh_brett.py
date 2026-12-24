"""Hex als Bitbrett, in zwei Fassungen: vektorisiert (numpy, für viele Partien zugleich) und mit Python-Ganzzahlen (für die Baumsuche ohne Netz).

Feld (Zeile z, Spalte s) hat die Nummer z·n + s. Der erste Spieler ("Rot") verbindet oben und unten, der zweite ("Blau") links und rechts. Sechs Nachbarn:
(z−1, s), (z−1, s+1), (z, s−1), (z, s+1), (z+1, s−1), (z+1, s).

**Kanonische Sicht:** Netz und Suche sehen immer den Spieler am Zug als den, der oben und unten verbindet. Nach jedem Zug wird das Brett gespiegelt (Zeile und Spalte
vertauscht) und die Steine tauschen die Rollen. `kanonisch()` und `absolut()` rechnen zwischen beiden Sichten um."""

import numpy as np

import mzh_rng


class Brett:
    """Vektorisierte Bitbretter (numpy uint64) für Seitenlänge n ≤ 7."""

    def __init__(self, n: int):
        self.n, self.N = n, n * n
        full = (1 << self.N) - 1
        col0 = sum(1 << (i * n) for i in range(n))
        coll = col0 << (n - 1)
        row0 = (1 << n) - 1
        self.FULL = np.uint64(full)
        self.NC0 = np.uint64(full & ~col0)
        self.NCL = np.uint64(full & ~coll)
        self.ROW0 = np.uint64(row0)
        self.ROWL = np.uint64(row0 << ((n - 1) * n))
        self.s1, self.sn, self.sm = np.uint64(1), np.uint64(n), np.uint64(n - 1)
        self.bytes = (self.N + 7) // 8
        self.tidx = [(i % n) * n + i // n for i in range(self.N)]     # gespiegeltes Feld
        self.tt = np.zeros((self.bytes, 256), np.uint64)
        for b in range(self.bytes):
            for v in range(256):
                o = 0
                for k in range(8):
                    if (v >> k) & 1 and b * 8 + k < self.N:
                        o |= 1 << self.tidx[b * 8 + k]
                self.tt[b, v] = o
        self.bits = np.arange(self.N, dtype=np.uint64)
        self.einer = np.uint64(1) << self.bits

    def nachbarn(self, f):
        return ((f >> self.sn) | (f << self.sn) | ((f & self.NC0) >> self.s1) | ((f & self.NCL) << self.s1)
                | ((f & self.NCL) >> self.sm) | ((f & self.NC0) << self.sm)) & self.FULL

    def verbindet(self, s):
        """s: uint64-Feld der Steine der oben-unten-Seite -> bool. Geflutet wird nur, wo beide Randreihen belegt sind."""
        aus = ((s & self.ROW0) != 0) & ((s & self.ROWL) != 0)
        orte = np.flatnonzero(aus)
        if len(orte):
            st = s[orte]
            f = st & self.ROW0
            while True:
                g = f | (self.nachbarn(f) & st)
                if (g == f).all():
                    break
                f = g
            aus[orte] = (f & self.ROWL) != 0
        return aus

    def T(self, b):
        """Spiegelung (z, s) -> (s, z) als vektorisierte Tabellenabfrage."""
        o = self.tt[0][(b & np.uint64(255)).astype(np.int64)]
        for k in range(1, self.bytes):
            o = o | self.tt[k][((b >> np.uint64(8 * k)) & np.uint64(255)).astype(np.int64)]
        return o

    def zug(self, me, op, a):
        """Kanonischer Zug a: Rückgabe (me', op', der Ziehende hat gewonnen)."""
        neu = me | self.einer[a]
        return self.T(op), self.T(neu), self.verbindet(neu)

    def frei(self, me, op):
        return ((me | op)[..., None] & self.einer) == 0

    def bits_aus(self, b):
        """uint64-Feld [B] -> float32-Feld [B, N] aus 0 und 1."""
        return ((np.asarray(b)[..., None] >> self.bits) & np.uint64(1)).astype(np.float32)

    # ----- Umrechnung zwischen Zugfolge (absolute Felder) und kanonischer Sicht -----

    def kanonisch(self, zuege) -> tuple:
        """Zugfolge absoluter Felder (Rot beginnt) -> (me, op) als Python-int in der Sicht des Spielers am Zug."""
        rot = blau = 0
        for i, x in enumerate(zuege):
            if i % 2 == 0:
                rot |= 1 << x
            else:
                blau |= 1 << x
        if len(zuege) % 2 == 0:
            return rot, blau
        return self.spiegeln_int(blau), self.spiegeln_int(rot)

    def spiegeln_int(self, b: int) -> int:
        o, i = 0, 0
        while b:
            if b & 1:
                o |= 1 << self.tidx[i]
            b >>= 1
            i += 1
        return o

    def absolut(self, a: int, halbzug: int) -> int:
        """Kanonisches Feld a des Spielers am Zug im Halbzug `halbzug` -> absolutes Feld (die Spiegelung ist ihre eigene Umkehrung)."""
        return int(a) if halbzug % 2 == 0 else self.tidx[int(a)]

    def stellungen(self, zuege_listen):
        """Mehrere Zugfolgen -> (me, op) als uint64-Felder."""
        k = [self.kanonisch(z) for z in zuege_listen]
        return np.array([x[0] for x in k], np.uint64), np.array([x[1] for x in k], np.uint64)


def eroeffnungen(brett: Brett, anzahl: int, steine: int, seed: int, strom: int, ohne: list = ()) -> list:
    """Verschiedene Zugfolgen aus `steine` gleichverteilten Zügen (absolute Felder). Zufall: SplitMix64, Lauf = Nummer des Versuchs. Stellungen aus `ohne` (Zugfolgen) werden übersprungen."""
    aus, versuch = [], 0
    gesehen = {brett.kanonisch(z) for z in ohne}
    while len(aus) < anzahl:
        u = mzh_rng.uniform(seed, strom, versuch, np.arange(steine))
        versuch += 1
        frei = list(range(brett.N))
        zuege = []
        for k in range(steine):
            zuege.append(frei.pop(int(u[k] * len(frei))))
        schluessel = brett.kanonisch(zuege)
        if schluessel not in gesehen:
            gesehen.add(schluessel)
            aus.append(zuege)
    return aus


class BrettInt:
    """Dieselben Regeln mit Python-Ganzzahlen, ohne numpy (schnell für einzelne Stellungen)."""

    def __init__(self, n: int):
        self.n, self.N = n, n * n
        self.FULL = (1 << self.N) - 1
        col0 = sum(1 << (i * n) for i in range(n))
        coll = col0 << (n - 1)
        self.ROW0 = (1 << n) - 1
        self.ROWL = self.ROW0 << ((n - 1) * n)
        self.COL0, self.COLL = col0, coll
        self.NC0 = self.FULL & ~col0
        self.NCL = self.FULL & ~coll
        self.nb_bit = []
        for x in range(self.N):
            b = 1 << x
            self.nb_bit.append(self.nachbarn(b))

    def nachbarn(self, f: int) -> int:
        n = self.n
        return ((f >> n) | (f << n) | ((f & self.NC0) >> 1) | ((f & self.NCL) << 1) | ((f & self.NCL) >> (n - 1)) | ((f & self.NC0) << (n - 1))) & self.FULL

    def flut(self, start: int, steine: int) -> int:
        """Alle Steine aus `steine`, die mit `start` zusammenhängen (start ist Teil von steine)."""
        n, nc0, ncl, full = self.n, self.NC0, self.NCL, self.FULL
        f = start
        while True:
            g = (f | (((f >> n) | (f << n) | ((f & nc0) >> 1) | ((f & ncl) << 1) | ((f & ncl) >> (n - 1)) | ((f & nc0) << (n - 1))) & full)) & steine
            if g == f:
                return f
            f = g

    def verbindet_ou(self, s: int) -> bool:
        start = s & self.ROW0
        if not start or not s & self.ROWL:
            return False
        return bool(self.flut(start, s) & self.ROWL)

    def verbindet_lr(self, s: int) -> bool:
        start = s & self.COL0
        if not start or not s & self.COLL:
            return False
        return bool(self.flut(start, s) & self.COLL)

    def gewinnfelder(self, steine: int, leer: int, farbe: int) -> int:
        """Leere Felder, auf denen der Spieler `farbe` (0 = oben-unten, 1 = links-rechts) sofort gewinnt."""
        rand_a, rand_b = (self.ROW0, self.ROWL) if farbe == 0 else (self.COL0, self.COLL)
        a = self.flut(steine & rand_a, steine) if steine & rand_a else 0
        b = self.flut(steine & rand_b, steine) if steine & rand_b else 0
        return (self.nachbarn(a) | rand_a) & (self.nachbarn(b) | rand_b) & leer
