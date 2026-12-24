"""Gemeinsame Fixtures und Hilfen (Mini-Bretter, an denen jede Regel von Hand nachgerechnet wird)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mzh_brett  # noqa: E402


@pytest.fixture
def br3():
    """3×3: Felder 0 1 2 / 3 4 5 / 6 7 8 (Zeilen), Nachbarn z. B. von 4: 1, 2, 3, 5, 6, 7."""
    return mzh_brett.Brett(3)


def verbindet_langsam(steine: set, n: int, quer: bool = False) -> bool:
    """Breitensuche über (Zeile, Spalte): oben-unten, bei quer=True links-rechts."""
    start = [p for p in steine if (p[1] == 0 if quer else p[0] == 0)]
    gesehen, offen = set(start), list(start)
    while offen:
        r, c = offen.pop()
        if (c if quer else r) == n - 1:
            return True
        for dr, dc in ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)):
            q = (r + dr, c + dc)
            if q in steine and q not in gesehen:
                gesehen.add(q)
                offen.append(q)
    return False


def als_menge(bits: int, n: int) -> set:
    return {(i // n, i % n) for i in range(n * n) if (bits >> i) & 1}
