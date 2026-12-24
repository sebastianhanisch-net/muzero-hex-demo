"""Zugriff auf die vorgerechneten Messwerte (mzh_daten.json, erzeugt von tools/mzh_messen.py) und die Zahlenformate der Demo."""

import json
from functools import lru_cache
from pathlib import Path

ORDNER = Path(__file__).resolve().parent
DATEI = ORDNER / "mzh_daten.json"


@lru_cache(maxsize=1)
def daten() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def gewichte(verfahren: str, seed: int, marke: int) -> Path:
    return ORDNER / "gewichte" / f"mzh_{verfahren}_s{seed}_p{marke}.npz"


def abschnitt(name: str):
    return daten()[name]


def _eines(name: str, **werte) -> dict:
    for z in daten()[name]:
        if all(z[k] == v for k, v in werte.items()):
            return z
    raise KeyError((name, werte))


def duell(marke: int, sims: int, seed_az: int, seed_mz: int) -> dict:
    return _eines("duelle", marke=marke, sims=sims, seed_az=seed_az, seed_mz=seed_mz)


def paarungen(marke: int, sims: int) -> list:
    """Punkte von AlphaZero gegen MuZero je Paarung der Zufalls-Seeds (1-1, 1-2, 2-1, 2-2), in Prozent."""
    return [duell(marke, sims, a, m)["punkte"] for a in (1, 2) for m in (1, 2)]


def gegen_uct(verfahren: str, seed: int, marke: int, gegner: str) -> dict:
    return _eines("gegen_uct", verfahren=verfahren, seed=seed, marke=marke, gegner=gegner)


def uct_je_seed(verfahren: str, marke: int, gegner: str) -> list:
    return [gegen_uct(verfahren, s, marke, gegner)["punkte"] for s in (1, 2)]


def ohne_suche(verfahren: str, seed: int, marke: int, gegner: str) -> dict:
    return _eines("ohne_suche", verfahren=verfahren, seed=seed, marke=marke, gegner=gegner)


def modell(seed: int, marke: int, daten_art: str, k: int) -> dict:
    return _eines("modell", seed=seed, marke=marke, daten=daten_art, k=k)


def zeitgleich(verfahren: str, seed: int, marke: int) -> dict:
    """Verfahren mit SIMS_HAUPT Simulationen gegen UCT stark mit so vielen Durchläufen, wie etwa gleich lange rechnen (`sims_uct`)."""
    return _eines("zeitgleich", verfahren=verfahren, seed=seed, marke=marke)


def zeitgleich_je_seed(verfahren: str, marke: int) -> list:
    return [zeitgleich(verfahren, s, marke)["punkte"] for s in (1, 2)]


def faktor(verfahren: str) -> dict:
    """Zeitmessung: sims (Netz), sims_uct, netz_s, uct_s (Median je Zug)."""
    return _eines("faktor", verfahren=verfahren)


def training(verfahren: str, seed: int, marke: int) -> dict:
    return _eines("training", verfahren=verfahren, seed=seed, marke=marke)


def zeit(verfahren: str, sims: int) -> dict:
    return _eines("zeiten", verfahren=verfahren, sims=sims)


def komma(x: float, stellen: int = 1) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(x: int) -> str:
    """Tausenderabstand als geschütztes Leerzeichen."""
    return f"{int(x):,}".replace(",", "\u00a0")


def paar(werte, stellen: int = 1) -> str:
    """"94,5 / 95,0" für die beiden Zufalls-Seeds (bzw. die vier Paarungen)."""
    return " / ".join(komma(w, stellen) for w in werte)
