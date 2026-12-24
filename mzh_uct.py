"""Der Gegner ohne Netz: Baumsuche mit Zufallsläufen (UCT), in reinem Python.

Zwei Fassungen:
* **pur**: Zufallsläufe bis das Brett voll ist, Auswahl nach Gewinnanteil plus Erkundungsanteil c·√(ln n / (nᵢ+1)).
* **stark**: zusätzlich RAVE (die Statistik „dieses Feld kam später im Lauf vor“ wird mitgezählt) und die **Brückenantwort** im Zufallslauf (greift der Gegner in eine
  Brücke, wird das andere Feld der Brücke gespielt; das ist Hex-Kenntnis von außen).

Beide Fassungen erkennen im Baum einen sofortigen Gewinnzug. Außer der Brückenantwort keine virtuellen Verbindungen. Die Rechenfolge benutzt nur ganze Zahlen, +, −, ·, /, Wurzel und den selbst
gerechneten Logarithmus aus `mzh_rng`, sodass Züge auf Windows und Linux gleich sind. Zufall: SplitMix64, Strom 30, Lauf = Partie und Zugnummer."""

from math import sqrt

import mzh_rng
from mzh_brett import BrettInt

MASK = mzh_rng.MASK
_G, _C1, _C2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
STROM_UCT = 30
BRUECKEN = ((-1, -1, -1, 0, 0, -1), (-2, 1, -1, 0, -1, 1), (-1, 2, -1, 1, 0, 1),
            (1, 1, 1, 0, 0, 1), (2, -1, 1, 0, 1, -1), (1, -2, 1, -1, 0, -1))     # (dz, ds, Träger 1, Träger 2)


class Zufall:
    """Fortlaufende SplitMix64-Werte (dieselbe Folge wie `mzh_rng.roh(seed, strom, lauf, 0, 1, 2, ...)`)."""

    __slots__ = ("z",)

    def __init__(self, seed: int, strom: int, lauf: int):
        idx0 = (strom << 48) | (lauf << 32)
        self.z = (seed + idx0 * _G) & MASK

    def roh(self) -> int:
        self.z = (self.z + _G) & MASK
        z = self.z
        z = ((z ^ (z >> 30)) * _C1) & MASK
        z = ((z ^ (z >> 27)) * _C2) & MASK
        return z ^ (z >> 31)

    def unter(self, k: int) -> int:
        """Ganzzahl in 0..k-1."""
        return ((self.roh() >> 32) * k) >> 32


def bruecken_tabellen(n: int):
    """retten[farbe][x] = Liste (need, other): ist `need` (Steine der Farbe) vollständig belegt und spielt der Gegner x, so ist `other` (Bitmaske) die Antwort.
    Enthält innere Brücken (zwei Steine, zwei gemeinsame Felder) und Randbrücken (ein Stein, zwei Felder zum Rand)."""
    N = n * n
    retten = [[[] for _ in range(N)] for _ in range(2)]
    t = [(i % n) * n + i // n for i in range(N)]
    for r in range(n):
        for c in range(n):
            a = r * n + c
            for dr, dc, r1, c1, r2, c2 in BRUECKEN:
                if not (0 <= r + dr < n and 0 <= c + dc < n):
                    continue
                b = (r + dr) * n + c + dc
                if b < a:
                    continue
                need = (1 << a) | (1 << b)
                x, y = (r + r1) * n + c + c1, (r + r2) * n + c + c2
                for f in range(2):
                    retten[f][x].append((need, 1 << y))
                    retten[f][y].append((need, 1 << x))
            rand = []
            if r == 1 and c + 1 < n:
                rand.append((c, c + 1))
            if r == n - 2 and c - 1 >= 0:
                rand.append(((n - 1) * n + c, (n - 1) * n + c - 1))
            for x, y in rand:
                retten[0][x].append((1 << a, 1 << y))
                retten[0][y].append((1 << a, 1 << x))
                retten[1][t[x]].append((1 << t[a], 1 << t[y]))
                retten[1][t[y]].append((1 << t[a], 1 << t[x]))
    return retten


class _Ast:
    __slots__ = ("rot", "blau", "farbe", "entschieden", "zug", "nv", "wv", "rn", "rw", "kind", "summe")


def _mit_siegzug(a: "_Ast") -> tuple:
    """(rot, blau) eines entschiedenen Knotens samt seinem Gewinnzug: auch dieses Feld zählt für die RAVE-Statistik des Siegers."""
    bit = 1 << a.zug[0]
    return (a.rot | bit, a.blau) if a.farbe == 0 else (a.rot, a.blau | bit)


class Uct:
    """UCT für Brettgröße n. `stark=True` schaltet RAVE und Brückenantwort ein."""

    def __init__(self, n: int, c: float = 0.0, rave: float = 0.05, bruecke: bool = True, ausbau: int = 1):
        self.br = BrettInt(n)
        self.n, self.N = n, n * n
        self.c, self.rave, self.bruecke, self.ausbau = c, rave, bruecke, ausbau
        self.retten = bruecken_tabellen(n)
        self._ln = [0.0] * 8

    def _ln_tab(self, x: int) -> float:
        """ln(x) für ganzzahlige x aus der plattformgleichen Näherung in mzh_rng, mit Zwischenspeicher."""
        if x >= len(self._ln):
            neu = max(2 * len(self._ln), x + 1)
            self._ln += [0.0] * (neu - len(self._ln))
        v = self._ln[x]
        if v == 0.0 and x > 1:
            v = self._ln[x] = float(mzh_rng.ln(float(x)))
        return v

    def _neu(self, rot: int, blau: int, farbe: int, zufall: Zufall) -> _Ast:
        a = _Ast()
        a.rot, a.blau, a.farbe = rot, blau, farbe
        br = self.br
        leer = br.FULL & ~(rot | blau)
        sofort = br.gewinnfelder(rot if farbe == 0 else blau, leer, farbe)
        a.entschieden = 1 if sofort else 0
        zuege = sofort & -sofort if sofort else leer
        liste = []
        while zuege:
            x = zuege & -zuege
            liste.append(x.bit_length() - 1)
            zuege ^= x
        for i in range(len(liste) - 1, 0, -1):          # Reihenfolge mischen: entscheidet Gleichstände zufällig
            j = zufall.unter(i + 1)
            liste[i], liste[j] = liste[j], liste[i]
        k = len(liste)
        a.zug = liste
        a.nv, a.rn = [0] * k, [0] * k
        a.wv, a.rw = [0.0] * k, [0.0] * k
        a.kind = [None] * k
        a.summe = 0
        return a

    def _wahl(self, a: _Ast) -> int:
        """Index des Zugs mit dem größten Auswahlwert."""
        best, bi = -1e18, 0
        nv, wv, rn, rw = a.nv, a.wv, a.rn, a.rw
        rave, c = self.rave, self.c
        lnn = self._ln_tab(a.summe + 1) if c > 0 else 0.0
        bb4 = 4.0 * rave * rave if rave >= 0 else 0.0
        for i in range(len(a.zug)):
            nn = nv[i]
            r = rn[i]
            if nn == 0 and r == 0:
                v = 1.1
            else:
                q = wv[i] / nn if nn else 0.5
                if rave >= 0 and r:
                    beta = r / (r + nn + bb4 * nn * r + 1e-9)
                    v = (1.0 - beta) * q + beta * rw[i] / r
                else:
                    v = q
                if c > 0:
                    v += c * sqrt(lnn / (nn + 1))
            if v > best:
                best, bi = v, i
        return bi

    def _zufallslauf(self, rot: int, blau: int, am_zug: int, letzter: int, zufall: Zufall):
        """Füllt das Brett, gibt (rot, blau) zurück."""
        N, br = self.N, self.br
        leer = br.FULL & ~(rot | blau)
        frei, ort = [], [0] * N
        m = leer
        while m:
            b = m & -m
            x = b.bit_length() - 1
            ort[x] = len(frei)
            frei.append(x)
            m ^= b
        k = len(frei)
        s = am_zug
        brett = [rot, blau]
        retten = self.retten if self.bruecke else None
        while k > 0:
            z = -1
            if retten is not None and letzter >= 0:
                eigen = brett[s]
                anz = 0
                for need, other in retten[s][letzter]:
                    if eigen & need == need and leer & other:
                        anz += 1
                        if anz == 1 or zufall.unter(anz) == 0:
                            z = other.bit_length() - 1
            if z < 0:
                z = frei[zufall.unter(k)]
            p = ort[z]
            k -= 1
            letzt = frei[k]
            frei[p] = letzt
            ort[letzt] = p
            frei.pop()
            bit = 1 << z
            brett[s] |= bit
            leer &= ~bit
            letzter = z
            s ^= 1
        return brett[0], brett[1]

    def suche(self, rot: int, blau: int, farbe: int, sims: int, seed: int, lauf: int):
        """Wurzel nach `sims` Durchläufen. rot/blau: Steine (absolut), farbe: wer am Zug ist (0 = Rot)."""
        zufall = Zufall(seed, STROM_UCT, lauf)
        br = self.br
        wurzel = self._neu(rot, blau, farbe, zufall)
        if wurzel.entschieden:
            wurzel.nv[0] = sims
            wurzel.wv[0] = float(sims)
            wurzel.summe = sims
            return wurzel
        ausbau, mit_rave = self.ausbau, self.rave >= 0
        for _ in range(sims):
            a = wurzel
            pfad = []
            letzter = -1
            sieger = -1
            brett_voll = None
            while True:
                if a.entschieden:
                    sieger = a.farbe
                    brett_voll = _mit_siegzug(a)
                    break
                bi = self._wahl(a)
                x = a.zug[bi]
                pfad.append((a, bi))
                letzter = x
                bit = 1 << x
                r2 = a.rot | bit if a.farbe == 0 else a.rot
                b2 = a.blau | bit if a.farbe == 1 else a.blau
                kd = a.kind[bi]
                if kd is None:
                    gewonnen = br.verbindet_ou(r2) if a.farbe == 0 else br.verbindet_lr(b2)
                    if gewonnen:
                        sieger = a.farbe
                        brett_voll = (r2, b2)
                        break
                    if a.nv[bi] >= ausbau:
                        kd = a.kind[bi] = self._neu(r2, b2, 1 - a.farbe, zufall)
                        if kd.entschieden:
                            sieger = kd.farbe
                            brett_voll = _mit_siegzug(kd)
                            break
                    brett_voll = self._zufallslauf(r2, b2, 1 - a.farbe, letzter, zufall)
                    sieger = 0 if br.verbindet_ou(brett_voll[0]) else 1
                    break
                a = kd
            for p, bi in pfad:
                gew = 1.0 if sieger == p.farbe else 0.0
                p.summe += 1
                p.nv[bi] += 1
                p.wv[bi] += gew
                if mit_rave:
                    eigene = brett_voll[0] & ~p.rot if p.farbe == 0 else brett_voll[1] & ~p.blau
                    rn, rw = p.rn, p.rw
                    for i, x in enumerate(p.zug):
                        if (eigene >> x) & 1:
                            rn[i] += 1
                            rw[i] += gew
        return wurzel

    @staticmethod
    def _bester(wurzel: _Ast) -> int:
        """Meiste Besuche; Gleichstand nach Gewinnanteil."""
        bi = 0
        for i in range(1, len(wurzel.zug)):
            if wurzel.nv[i] > wurzel.nv[bi] or (wurzel.nv[i] == wurzel.nv[bi] and wurzel.wv[i] * max(1, wurzel.nv[bi]) > wurzel.wv[bi] * max(1, wurzel.nv[i])):
                bi = i
        return wurzel.zug[bi]

    def zug(self, rot: int, blau: int, farbe: int, sims: int, seed: int, lauf: int) -> int:
        return self._bester(self.suche(rot, blau, farbe, sims, seed, lauf))

    def besuche(self, rot: int, blau: int, farbe: int, sims: int, seed: int, lauf: int):
        """(Besuche je Feld als Liste der Länge N, gewählter Zug)."""
        w = self.suche(rot, blau, farbe, sims, seed, lauf)
        aus = [0] * self.N
        for x, n in zip(w.zug, w.nv):
            aus[x] = n
        return aus, self._bester(w)


def absolute_steine(br: BrettInt, zuege) -> tuple:
    """Zugfolge (absolute Felder) -> (rot, blau, wer am Zug ist)."""
    rot = blau = 0
    for i, x in enumerate(zuege):
        if i % 2 == 0:
            rot |= 1 << x
        else:
            blau |= 1 << x
    return rot, blau, len(zuege) % 2
