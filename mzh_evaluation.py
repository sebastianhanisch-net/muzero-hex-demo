"""Auswertung: die live gerechnete Modellprüfung (Experiment 1) und die Verdikte als reine Funktionen (Art, Text)."""

from functools import lru_cache

import numpy as np

import mzh_brett
import mzh_constants as C
import mzh_daten as D
import mzh_netz
import mzh_rng
import mzh_suche
import mzh_ziele
from mzh_daten import ganz, komma, paar


@lru_cache(maxsize=1)
def brett():
    return mzh_brett.Brett(C.N_BRETT)


@lru_cache(maxsize=4)
def modell(seed: int, marke: int):
    return mzh_netz.ModellNetz(D.gewichte("mz", seed, marke))


def beispiel_partie(partie: int) -> dict:
    """Gespeicherte Partie AlphaZero gegen MuZero (Zufalls-Seeds 1 und 1, fertiger Stand, 64 Simulationen) als Quelle der Stellungen in Experiment 1."""
    return D.duell(C.DEFAULT_MARKE, C.E1_SIMS, C.DEFAULT_SEED, C.DEFAULT_SEED)["beispiele"][partie]


def stellung(partie: int, zug: int) -> tuple:
    """(Zugfolge bis zum Stand, tatsächlich verwendete Zugzahl). Die Stellung ist nie beendet: höchstens ein Zug vor dem Ende."""
    spiel = beispiel_partie(partie)
    k = max(0, min(int(zug), len(spiel["zuege"]) - 1))
    return spiel["zuege"][:k], k


def zugfolge(partie: int, zug: int, schritte: int) -> dict:
    """Die `schritte` nächsten Züge ab der Stellung: aus der Partie, und nach ihrem Ende zufällige freie Felder (SplitMix64, fest je Stellung).
    Rückgabe: zuege (Stellung), folge (schritte Züge), echt (wie viele aus der Partie), ende_nach (Halbzüge bis zum Ende der Partie ab der Stellung)."""
    voll = beispiel_partie(partie)["zuege"]
    zuege, k = stellung(partie, zug)
    folge = list(voll[k:k + schritte])
    echt = len(folge)
    belegt = set(zuege) | set(folge)
    zaehler = 0
    while len(folge) < schritte:
        frei = [x for x in range(C.N_BRETT ** 2) if x not in belegt]
        wahl = frei[int(mzh_rng.roh(C.SEED_MESSUNG, mzh_rng.STROM_ZUGWAHL, partie * 64 + k, zaehler)) % len(frei)]
        folge.append(wahl)
        belegt.add(wahl)
        zaehler += 1
    return {"zuege": zuege, "k": k, "folge": folge, "echt": echt, "ende_nach": len(voll) - k}


def analyse_modell(partie: int, zug: int, schritte: int, seed: int = C.DEFAULT_SEED, marke: int = C.DEFAULT_MARKE) -> dict:
    """Das Modell rollt die Züge im gedachten Zustand ab; verglichen wird mit dem wahren Brett. Anteile je absolutem Feld in [0, 1]."""
    br = brett()
    f = zugfolge(partie, zug, schritte)
    m = modell(seed, marke)
    me, op = br.stellungen([f["zuege"]])
    s = m.darstellung(me, op)
    halbzug = f["k"]
    for a in f["folge"]:
        kanonisch = int(br.tidx[a]) if halbzug % 2 else a
        s = m.dynamik(s, np.array([kanonisch]))
        halbzug += 1
    logit, v, ende_logit = m.vorhersage(s)
    anteil_kanonisch = mzh_suche.softmax_maske(logit, np.ones((1, br.N), bool))[0]
    anteile = np.zeros(br.N)
    for a in range(br.N):
        anteile[br.absolut(a, halbzug)] = anteil_kanonisch[a]
    alle = f["zuege"] + f["folge"]
    belegt = sorted(set(alle))
    zu_ende = schritte >= f["ende_nach"]
    am_zug = halbzug % 2
    wert = float(v[0])
    sieger = (f["k"] + f["ende_nach"] - 1) % 2 if zu_ende else None
    return {**f, "schritte": schritte, "brett": alle, "am_zug": am_zug, "anteile": anteile, "belegt": belegt,
            "anteil_belegt": float(anteile[belegt].sum()), "p_ende": float(1 / (1 + np.exp(-float(ende_logit[0])))),
            "zu_ende": zu_ende, "sieger": sieger, "wert": wert, "sieger_modell": am_zug if wert > 0 else 1 - am_zug}


def feld_name(x: int, n: int = C.N_BRETT) -> str:
    """Spalte als Buchstabe, Zeile als Zahl (a1 oben links)."""
    return f"{chr(ord('a') + x % n)}{x // n + 1}"


FARBE = ("Rot", "Blau")


# ----- Verdikte -----

def verdict_modell(zu_ende: bool, p_ende: float, sieger, sieger_modell: int, anteil_belegt: float, schritte: int) -> tuple:
    """Was das Modell über das Ende, den Sieger und belegte Felder sagt, gegen die Wahrheit."""
    ja = p_ende > 0.5
    schritt = "einem Zug" if schritte == 1 else f"{schritte} Zügen"      # steht hinter "Nach"
    belegt = f"Auf schon belegte Felder legt es **{komma(100 * anteil_belegt, 1)} %** seiner Zugbewertung."
    p = f"{komma(100 * p_ende, 0)} %"
    meldung = f"Das Modell schätzt „zu Ende“ auf {p}: "
    if zu_ende:
        teile = [f"Nach {schritt} ist die Partie in Wahrheit **zu Ende**, {FARBE[sieger]} hat gewonnen.",
                 meldung + ("**richtig erkannt**." if ja else "**nicht erkannt**."),
                 f"Seine Bewertung sagt **{FARBE[sieger_modell]}** als Sieger voraus: " + ("**richtig**." if sieger_modell == sieger else "**falsch**.")]
        art = "success" if ja and sieger_modell == sieger else "warning"
    else:
        teile = [f"Nach {schritt} läuft die Partie in Wahrheit **noch**.",
                 meldung + ("**Fehlalarm**." if ja else "**kein Fehlalarm**.")]
        art = "warning" if ja else "success"
    return art, " ".join(teile + [belegt])


def verdict_kurve(marken: list, punkte: list) -> tuple:
    """`punkte[i]`: Punkte von AlphaZero gegen MuZero (4 Paarungen) nach `marken[i]` Partien."""
    mittel = [sum(p) / len(p) for p in punkte]
    zahlen = ", ".join(f"nach {ganz(m)} Partien {komma(x)} %" for m, x in zip(marken, mittel))
    faellt = all(mittel[i] > mittel[i + 1] for i in range(len(mittel) - 1))
    if mittel[0] - 50 >= 10 and mittel[-1] - 50 < mittel[0] - 50:
        verlauf = "und der Abstand **schrumpft mit mehr Partien**" + (" in jedem Schritt" if faellt else "")
        return "info", f"**In diesem Aufbau (Hex 5×5) braucht MuZero ohne Regeln im Modell mehr Partien.** AlphaZero holt gegen MuZero im Mittel der vier Paarungen {zahlen}: Am Anfang liegt es klar vorn, {verlauf}."
    return "info", f"AlphaZero holt gegen MuZero im Mittel der vier Paarungen {zahlen}. Ein klarer Vorsprung am Anfang, der dann schrumpft, zeigt sich hier nicht."


def verdict_duell(sims: int, marke: int, punkte: list) -> tuple:
    """`punkte`: Punkte von AlphaZero in den vier Paarungen der Zufalls-Seeds."""
    text = (f"Nach **{ganz(marke)}** Partien Training und mit **{ganz(sims)}** Simulationen je Zug holt AlphaZero gegen MuZero **{paar(punkte)} %** "
            "(Zufalls-Seeds AlphaZero–MuZero 1–1, 1–2, 2–1, 2–2; 50 % wäre gleich stark).")
    if min(punkte) > 55:
        return "warning", text + " AlphaZero ist hier in allen Paarungen stärker."
    if max(punkte) < 45:
        return "success", text + " MuZero ist hier in allen Paarungen stärker."
    return "info", text + " Ein eindeutiger Abstand in allen Paarungen (mehr als 5 Punkte über oder unter 50 %) besteht hier nicht."


def verdict_zeit(marke: int, sims: int, gleich_zahl: dict, gleich_zeit: dict) -> tuple:
    """Gegen UCT stark: `gleich_zahl[v]` Punkte je Seed bei `sims` Durchläufen, `gleich_zeit[v]` = (Durchläufe, Punkte je Seed) bei etwa gleicher Rechenzeit; v in "az", "mz"."""
    n_az, az = gleich_zeit["az"]
    n_mz, mz = gleich_zeit["mz"]
    text = (f"**Gegen die Suche ohne Netz** (UCT stark, {ganz(marke)} Partien, Punkte, Zufalls-Seed 1 / 2): Bei gleich vielen Simulationen ({ganz(sims)} je Seite) holt AlphaZero **{paar(gleich_zahl['az'])} %** "
            f"und MuZero **{paar(gleich_zahl['mz'])} %**. **Bei etwa gleicher Rechenzeit** (die Suche ohne Netz bekommt {ganz(n_az)} bzw. {ganz(n_mz)} Durchläufe) sind es **{paar(az)} %** und **{paar(mz)} %**.")
    werte = list(az) + list(mz)
    if min(werte) > 50:
        return "info", text + " Auch so liegen alle vier Netze vorn."
    if max(werte) < 50:
        return "warning", text + " Bei gleicher Zeit ist hier die Suche ohne Netz stärker als alle vier Netze."
    return "info", text + " Bei gleicher Zeit liegen nicht alle vier Netze über 50 %."


def verdict_uct(marke: int, az: list, mz: list, gegner_name: str, zeit: dict = None) -> tuple:
    """Beide Verfahren gegen die Baumsuche ohne Netz (Punkte je Zufalls-Seed). `zeit` wie `gleich_zeit` in `verdict_zeit`."""
    text = f"Gegen {gegner_name} nach {ganz(marke)} Partien: AlphaZero **{paar(az)} %**, MuZero **{paar(mz)} %** (Zufalls-Seed 1 / 2)."
    if min(az) - max(mz) > 10:
        satz = " AlphaZero ist deutlich weiter."
    elif min(mz) - max(az) > 10:
        satz = " MuZero ist deutlich weiter."
    else:
        satz = " Ein Abstand von mehr als 10 Punkten in beiden Seeds besteht nicht."
    if zeit:
        satz += f" Bei etwa gleicher Rechenzeit: AlphaZero **{paar(zeit['az'][1])} %**, MuZero **{paar(zeit['mz'][1])} %**."
    return "info", text + satz


def hand_beispiel(ende_im: int = 3, schritte: int = 5) -> list:
    """Ziele des Modells, wenn die Partie mit dem gedachten Zug `ende_im` endet (Sieger: wer diesen Zug machte). Gerechnet mit denselben Zielen wie beim
    Training (mzh_ziele.Puffer.folgen)."""
    p = mzh_ziele.Puffer(ende_im, C.N_BRETT ** 2)
    rest = np.arange(ende_im, 0, -1)
    z = np.where((rest - 1) % 2 == 0, 1.0, -1.0)
    leer = np.zeros(ende_im, np.uint64)
    p.lege(leer, leer, np.zeros((ende_im, p.A)), z, np.zeros(ende_im, np.int64), rest)
    _, _, zk, ende, _ = p.folgen(np.array([0]), schritte, np.zeros((1, schritte)))
    return [{"gedachte Züge": k, "am Zug": "Spieler A" if k % 2 == 0 else "Spieler B", "Partie zu Ende": "ja" if ende[0, k] else "nein",
             "Zielbewertung": "+1" if zk[0, k] > 0 else "−1"} for k in range(schritte + 1)]
