"""Messwerte der Demo (mzh_daten.json), gerechnet mit dem Code der Demo (numpy-Netze).

    python tools/mzh_messen.py abstimmen      # UCT pur und stark auf 5x5, eigene Eröffnungen (Zufalls-Seed 500)
    python tools/mzh_messen.py kontrolle      # UCT stark gegen UCT pur
    python tools/mzh_messen.py duelle         # AlphaZero gegen MuZero (Stände × Simulationen × 4 Seed-Paarungen)
    python tools/mzh_messen.py gegen_uct      # beide Verfahren mit und ohne Suche gegen die Baumsuche ohne Netz
    python tools/mzh_messen.py modell         # sagt das Modell Ende und Sieger voraus, wie oft bewertet es belegte Felder?
    python tools/mzh_messen.py zeiten         # Rechenzeit je Zug (ein Prozess, unbelasteter Rechner)
    python tools/mzh_messen.py training       # Trainingsprotokolle einsammeln
    python tools/mzh_messen.py --check [--voll]

Option `--prozesse K` (Voreinstellung 6): parallele Arbeitsprozesse mit je einem BLAS-Thread. Abstimmung (Zufalls-Seed 500) und Messung (1000) benutzen verschiedene
Eröffnungen. Jede Eröffnung besteht aus 2 Zufallssteinen und wird zweimal mit getauschten Seiten gespielt."""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import numpy as np  # noqa: E402

import mzh_brett  # noqa: E402
import mzh_constants as C  # noqa: E402
import mzh_netz  # noqa: E402
import mzh_partien as P  # noqa: E402
import mzh_rng  # noqa: E402
import mzh_suche  # noqa: E402
import mzh_uct  # noqa: E402

DATEN = ORDNER / "mzh_daten.json"


def lies() -> dict:
    return json.loads(DATEN.read_text(encoding="utf-8")) if DATEN.exists() else {}


def schreibe(abschnitt: str, wert):
    d = lies()
    d[abschnitt] = wert
    DATEN.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def brett():
    return mzh_brett.Brett(C.N_BRETT)


def eroeffnungen(art: str, anzahl: int) -> list:
    seed, strom = {"messung": (C.SEED_MESSUNG, mzh_rng.STROM_EROEFFNUNG_MESSUNG),
                   "abstimmung": (C.SEED_ABSTIMMUNG, mzh_rng.STROM_EROEFFNUNG_ABSTIMMUNG)}[art]
    # Abstimmungs-Eröffnungen überspringen die Messeröffnungen: auf keiner Stellung wird abgestimmt und gemessen
    ohne = eroeffnungen("messung", C.MESS_EROEFFNUNGEN) if art == "abstimmung" else ()
    return mzh_brett.eroeffnungen(brett(), anzahl, C.EROEFFNUNG_STEINE, seed, strom, ohne)


def uct_aus(cfg: dict) -> mzh_uct.Uct:
    return mzh_uct.Uct(C.N_BRETT, **cfg)


def netz_pfad(verfahren: str, seed: int, marke: int) -> Path:
    return ORDNER / "gewichte" / f"mzh_{verfahren}_s{seed}_p{marke}.npz"


def spieler(b, verfahren: str, seed: int, marke: int, sims: int):
    if verfahren == "az":
        return P.netz_spieler(b, mzh_netz.Netz(netz_pfad("az", seed, marke)), sims)
    return P.modell_spieler(b, mzh_netz.ModellNetz(netz_pfad("mz", seed, marke)), sims)


# ----- UCT gegen UCT (Abstimmung) -----

def _duell_uct(args):
    cfg_a, cfg_b, sims, art, teil, seed_a, seed_b = args
    b = brett()
    er = eroeffnungen(art, teil[1])[teil[0]:teil[1]]
    ua, ub = uct_aus(cfg_a), uct_aus(cfg_b)

    def sp(uct, seed):
        def zug(listen, nummern):
            aus = []
            for z, nr in zip(listen, nummern):
                rot, blau, farbe = mzh_uct.absolute_steine(uct.br, z)
                aus.append(uct.zug(rot, blau, farbe, sims, seed, (int(nr) + 2 * teil[0]) * 64 + len(z)))
            return aus
        return zug

    punkte, _, _ = P.spiele(b, sp(ua, seed_a), sp(ub, seed_b), er)
    return punkte.tolist()


def duell_uct(pool, prozesse, cfg_a, cfg_b, sims, art, anzahl, seed_a, seed_b):
    teil = max(1, anzahl // (4 * prozesse))
    jobs = [(cfg_a, cfg_b, sims, art, (i, min(i + teil, anzahl)), seed_a, seed_b) for i in range(0, anzahl, teil)]
    return P.mittel_se([p for r in pool.map(_duell_uct, jobs) for p in r])


def abstimmen(pool, prozesse):
    """Jede Einstellung spielt gegen die bisher beste auf den Abstimmungs-Eröffnungen; besser als 50 % plus ein Standardfehler wird übernommen."""
    ergebnis = {"eroeffnungen": C.ABSTIMM_EROEFFNUNGEN, "sims": C.ABSTIMM_SIMS, "seed": C.SEED_ABSTIMMUNG, "verlauf": []}
    start = {"stark": {"c": 0.0, "rave": 0.05, "bruecke": True, "ausbau": 1}, "pur": {"c": 0.7, "rave": -1.0, "bruecke": False, "ausbau": 1}}
    reihen = {"stark": [("c", [0.1, 0.3]), ("rave", [0.0125, 0.2]), ("ausbau", [4, 12]), ("c", [0.03, 0.2]), ("rave", [0.025, 0.1])],
              "pur": [("c", [0.35, 0.5, 1.0, 1.4]), ("ausbau", [4, 12]), ("c", [0.5, 0.85])]}
    for name, folge in reihen.items():
        beste = dict(start[name])
        for schluessel, werte in folge:
            for w in werte:
                kandidat = {**beste, schluessel: w}
                if kandidat == beste:
                    continue
                m, se = duell_uct(pool, prozesse, kandidat, beste, C.ABSTIMM_SIMS, "abstimmung", C.ABSTIMM_EROEFFNUNGEN, 11, 12)
                uebernommen = m > 50 + se
                ergebnis["verlauf"].append({"gegner": name, "kandidat": kandidat, "gegen": dict(beste), "punkte": round(m, 2), "se": round(se, 2), "uebernommen": uebernommen})
                print(name, schluessel, w, f"{m:.1f} ± {se:.1f}", "übernommen" if uebernommen else "", flush=True)
                if uebernommen:
                    beste = kandidat
        ergebnis[name] = beste
        print(name, "gewählt:", beste, flush=True)
    schreibe("abstimmung", ergebnis)


def _klein(cfg):
    """Kleiner, plattformfester Vergleich (nur ganze Zahlen und Grundrechenarten) für die Tests."""
    b = brett()
    er = eroeffnungen("messung", C.KLEIN_EROEFFNUNGEN)
    punkte, listen, _ = P.spiele(b, P.uct_spieler(uct_aus(cfg["stark"]), C.KLEIN_SIMS, 21), P.uct_spieler(uct_aus(cfg["pur"]), C.KLEIN_SIMS, 22), er)
    return {"sims": C.KLEIN_SIMS, "eroeffnungen": C.KLEIN_EROEFFNUNGEN, "punkte": punkte.tolist(), "zuege": listen}


def kontrolle(pool, prozesse):
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}
    m, se = duell_uct(pool, prozesse, cfg["stark"], cfg["pur"], C.SIMS_HAUPT, "messung", C.MESS_EROEFFNUNGEN, 21, 22)
    zeile = {"sims": C.SIMS_HAUPT, "punkte_stark": round(m, 2), "se": round(se, 2), "partien": 2 * C.MESS_EROEFFNUNGEN}
    print(zeile, flush=True)
    schreibe("kontrolle", {"zeilen": [zeile], "klein": _klein(cfg)})


# ----- Netze -----

def _duell_netze(job):
    """AlphaZero (seed_az) gegen MuZero (seed_mz) bei gleichem Stand und gleichen Simulationen; Punkte für AlphaZero."""
    marke, sims, sa, sm = job
    b = brett()
    er = eroeffnungen("messung", C.MESS_EROEFFNUNGEN)
    t0 = time.time()
    punkte, listen, sieger = P.spiele(b, spieler(b, "az", sa, marke, sims), spieler(b, "mz", sm, marke, sims), er)
    m, se = P.mittel_se(punkte)
    beispiele = [{"zuege": listen[i], "sieger": sieger[i], "az_ist_rot": i % 2 == 0} for i in range(2 * C.BEISPIEL_EROEFFNUNGEN)]
    return {"marke": marke, "sims": sims, "seed_az": sa, "seed_mz": sm, "punkte": round(m, 2), "se": round(se, 2), "partien": len(punkte),
            "halbzuege_mittel": round(float(np.mean([len(z) for z in listen])), 2), "sekunden": round(time.time() - t0, 1), "beispiele": beispiele}


def _gegen_uct(job):
    """Verfahren (seed, marke) mit sims gegen UCT (gegner) mit SIMS_HAUPT Durchläufen oder, mit siebtem Eintrag, mit so vielen wie angegeben."""
    verfahren, seed, marke, sims, gegner, cfg, *mehr = job
    sims_uct = mehr[0] if mehr else C.SIMS_HAUPT
    b = brett()
    er = eroeffnungen("messung", C.MESS_EROEFFNUNGEN)
    punkte, listen, _ = P.spiele(b, spieler(b, verfahren, seed, marke, sims), P.uct_spieler(uct_aus(cfg), sims_uct, C.SEED_MESSUNG), er)
    m, se = P.mittel_se(punkte)
    return {"verfahren": verfahren, "seed": seed, "marke": marke, "sims": sims, "sims_uct": sims_uct, "gegner": gegner, "punkte": round(m, 2), "se": round(se, 2),
            "partien": len(punkte), "halbzuege_mittel": round(float(np.mean([len(z) for z in listen])), 2)}


def duelle_punkte():
    return [(m, s, sa, sm) for m in C.MARKEN for s in C.SIMS_WERTE for sa in C.SEEDS for sm in C.SEEDS]


def uct_punkte(cfg):
    return [(v, seed, m, sims, g, cfg[g]) for v in C.VERFAHREN for seed in C.SEEDS for m in C.MARKEN for sims in (C.SIMS_HAUPT, 1) for g in ("stark", "pur")]


def duelle(pool, prozesse):
    d = lies()
    fertig = {(z["marke"], z["sims"], z["seed_az"], z["seed_mz"]): z for z in d.get("duelle", [])}
    offen = sorted([j for j in duelle_punkte() if j not in fertig], key=lambda j: -j[1])
    print(len(offen), "Duelle offen", flush=True)
    for z in pool.imap_unordered(_duell_netze, offen):
        fertig[(z["marke"], z["sims"], z["seed_az"], z["seed_mz"])] = z
        print({k: z[k] for k in ("marke", "sims", "seed_az", "seed_mz", "punkte", "se", "sekunden")}, flush=True)
        schreibe("duelle", [fertig[k] for k in sorted(fertig)])


def gegen_uct(pool, prozesse):
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}
    mit, ohne = [], []
    for z in pool.imap_unordered(_gegen_uct, uct_punkte(cfg)):
        (ohne if z["sims"] == 1 else mit).append(z)
        print({k: z[k] for k in ("verfahren", "seed", "marke", "sims", "gegner", "punkte", "se")}, flush=True)
    schluessel = lambda x: (x["gegner"], x["verfahren"], x["seed"], x["marke"])  # noqa: E731
    schreibe("gegen_uct", sorted(mit, key=schluessel))
    schreibe("ohne_suche", sorted(ohne, key=schluessel))


# ----- Modellprüfung -----

def _partien(b, zieher, anzahl: int, strom: int, seed: int):
    """`anzahl` Partien, Züge aus zieher(me, op, halbzug) -> Wahrscheinlichkeiten [B, N]. Rückgabe: Liste absoluter Zugfolgen."""
    listen = [[] for _ in range(anzahl)]
    offen = list(range(anzahl))
    pruefer = P._BrettPruefer(b)
    zaehler = 0
    while offen:
        me, op = b.stellungen([listen[i] for i in offen])
        p = zieher(me, op, len(listen[offen[0]]))
        u = mzh_rng.uniform(seed, strom, 0, np.arange(zaehler, zaehler + len(offen), dtype=np.uint64))
        zaehler += len(offen)
        kum = p.cumsum(1)
        a = np.minimum((kum <= (u * kum[:, -1])[:, None]).sum(1), b.N - 1)
        a = np.where(b.frei(me, op)[np.arange(len(offen)), a], a, p.argmax(1))
        for i, x in zip(offen, a):
            listen[i].append(b.absolut(int(x), len(listen[i])))
        offen = [i for i in offen if not pruefer.gewonnen(listen[i])]
    return listen


def pruefe_modell(b, netz, listen: list, k_werte=C.SCHRITTE, seed: int = C.SEED_MESSUNG) -> list:
    """Für jede Stellung jeder Partie k Züge im Modell abrollen (nach Partieende weiter mit zufälligen freien Feldern) und mit der Wahrheit vergleichen."""
    N = b.N
    stellungen, folgen, rest, kanon_nach, t_alle = [], [], [], [], []
    zaehler = 0
    kmax = max(k_werte)
    for zuege in listen:
        T = len(zuege)
        for t in range(T):
            folge = list(zuege[t:t + kmax])
            belegt = set(zuege[:t]) | set(folge)
            while len(folge) < kmax:
                frei = [x for x in range(N) if x not in belegt]
                wahl = frei[int(mzh_rng.roh(seed, mzh_rng.STROM_ZUGWAHL, 1, zaehler)) % len(frei)] if frei else 0
                zaehler += 1
                folge.append(wahl)
                belegt.add(wahl)
            stellungen.append(zuege[:t])
            folgen.append([int(b.tidx[a]) if (t + j) % 2 else a for j, a in enumerate(folge)])
            rest.append(T - t)
            t_alle.append(t)
            kanon_nach.append([b.kanonisch(zuege[:t + k]) if k < T - t else (0, 0) for k in range(1, kmax + 1)])
    me, op = b.stellungen(stellungen)
    folgen = np.array(folgen)
    rest = np.array(rest)
    t_alle = np.array(t_alle)
    zustand = netz.darstellung(me, op)
    sieger = (t_alle + rest - 1) % 2
    zeilen = []
    for k in range(1, kmax + 1):
        zustand = netz.dynamik(zustand, folgen[:, k - 1])
        if k not in k_werte:
            continue
        logit, v, ende = netz.vorhersage(zustand)
        ja = ende > 0
        genau, offen = rest == k, rest > k
        am_zug = (t_alle + k) % 2
        richtig = (v > 0) == (am_zug == sieger)
        anteile = mzh_suche.softmax_maske(logit, np.ones((len(logit), N), bool))
        belegt = np.array([[((m | o) >> a) & 1 for a in range(N)] for m, o in (z[k - 1] for z in kanon_nach)], bool)

        def anteil(maske, werte):
            return round(100 * float(werte[maske].mean()), 2), int(maske.sum())

        zeilen.append({"k": k, "partien": len(listen), "stellungen": len(rest),
                       "ende_erkannt": anteil(genau, ja), "kein_fehlalarm": anteil(offen, ~ja), "sieger_richtig": anteil(genau, richtig),
                       "anteil_belegt": anteil(offen, (anteile * belegt).sum(1))})
    return zeilen


def _modell_job(job):
    seed, marke = job
    b = brett()
    netz = mzh_netz.ModellNetz(netz_pfad("mz", seed, marke))
    suche = mzh_suche.SucheModell(b)

    def eigene(me, op, halbzug):
        N, W, _ = suche.lauf(me, op, C.SIMS_HAUPT, netz)
        if halbzug < 6:                                   # Anfangszüge aus den Besuchsanteilen, damit die Partien verschieden sind
            return N / N.sum(1, keepdims=True)
        return np.eye(b.N, dtype=np.float32)[mzh_suche.bester_zug(N, W)]

    def zufall(me, op, halbzug):
        f = b.frei(me, op).astype(np.float64)
        return f / f.sum(1, keepdims=True)

    aus = []
    for name, zieher, strom in (("eigene", eigene, mzh_rng.STROM_ZUGWAHL), ("zufall", zufall, mzh_rng.STROM_EROEFFNUNG_PRUEFUNG)):
        listen = _partien(b, zieher, C.MODELL_PARTIEN, strom, C.SEED_MESSUNG + seed)
        for z in pruefe_modell(b, netz, listen):
            aus.append({"seed": seed, "marke": marke, "daten": name, **z})
    return aus


def modell(pool, prozesse):
    zeilen = []
    for aus in pool.imap_unordered(_modell_job, [(s, m) for s in C.SEEDS for m in C.MARKEN]):
        zeilen += aus
        for z in aus:
            print(z, flush=True)
    schreibe("modell", sorted(zeilen, key=lambda x: (x["daten"], x["seed"], x["marke"], x["k"])))


def _zeit_stellungen(d: dict) -> list:
    """Bis zu 30 Stellungen aus den Beispielpartien des fertigen Standes."""
    stellungen = []
    for z in d["duelle"]:
        if z["marke"] == C.DEFAULT_MARKE and z["sims"] == C.SIMS_HAUPT and z["seed_az"] == 1 and z["seed_mz"] == 1:
            for spiel in z["beispiele"]:
                stellungen += [spiel["zuege"][:k] for k in range(2, len(spiel["zuege"]) - 1, 2)]
    return stellungen[:30]


def zeiten():
    """Zeit je Zug (Median und größter Wert) für beide Netzsuchen und UCT, auf Stellungen aus den Beispielpartien."""
    import statistics
    d = lies()
    b = brett()
    stellungen = _zeit_stellungen(d)
    az = mzh_netz.Netz(netz_pfad("az", 1, C.DEFAULT_MARKE))
    mz = mzh_netz.ModellNetz(netz_pfad("mz", 1, C.DEFAULT_MARKE))
    suchen = {"az": (mzh_suche.Suche(b), az), "mz": (mzh_suche.SucheModell(b), mz)}
    zeilen = []
    for name, (suche, netz) in suchen.items():
        for sims in C.SIMS_WERTE:
            dauern = []
            for s in stellungen:
                me, op = b.stellungen([s])
                t = time.perf_counter()
                suche.lauf(me, op, sims, netz)
                dauern.append(time.perf_counter() - t)
            zeilen.append({"verfahren": name, "sims": sims, "median_s": round(statistics.median(dauern), 4), "max_s": round(max(dauern), 4), "stellungen": len(dauern)})
            print(zeilen[-1], flush=True)
    uct = uct_aus(d["abstimmung"]["stark"])
    for sims in C.SIMS_WERTE:
        dauern = []
        for i, s in enumerate(stellungen):
            rot, blau, farbe = mzh_uct.absolute_steine(uct.br, s)
            t = time.perf_counter()
            uct.zug(rot, blau, farbe, sims, C.SEED_MESSUNG, i)
            dauern.append(time.perf_counter() - t)
        zeilen.append({"verfahren": "uct_stark", "sims": sims, "median_s": round(statistics.median(dauern), 4), "max_s": round(max(dauern), 4), "stellungen": len(dauern)})
        print(zeilen[-1], flush=True)
    schreibe("zeiten", zeilen)


def _rund(x: float) -> int:
    """Auf zwei geltende Ziffern."""
    e = 10 ** max(0, len(str(int(x))) - 2)
    return int(round(x / e) * e)


def _gleiche_zeit(netz_zeit, uct_zeit, stellungen: list, sims: int) -> dict:
    """Sucht die Zahl der UCT-Durchläufe, deren Zug im Median etwa so lange rechnet wie die Netz-Suche mit `sims` Simulationen. Netz und UCT werden
    Stellung für Stellung abwechselnd gemessen, damit Schwankungen der Rechnerlast beide treffen."""
    import statistics

    def messe(n):
        paare = [(netz_zeit(s, sims), uct_zeit(s, n, i)) for i, s in enumerate(stellungen)]
        return statistics.median(a for a, _ in paare), statistics.median(b for _, b in paare)

    n = sims
    for _ in range(3):
        tn, tu = messe(n)
        n = _rund(n * tn / tu)
    tn, tu = messe(n)
    return {"sims": sims, "sims_uct": n, "netz_s": round(tn, 4), "uct_s": round(tu, 4), "stellungen": len(stellungen)}


def faktor():
    """Schreibt je Verfahren die Zahl der UCT-Durchläufe mit etwa gleicher Rechenzeit wie ein Zug mit SIMS_HAUPT Simulationen (ein Prozessorkern)."""
    d = lies()
    b = brett()
    stellungen = _zeit_stellungen(d)
    suchen = {"az": (mzh_suche.Suche(b), mzh_netz.Netz(netz_pfad("az", 1, C.DEFAULT_MARKE))),
              "mz": (mzh_suche.SucheModell(b), mzh_netz.ModellNetz(netz_pfad("mz", 1, C.DEFAULT_MARKE)))}
    uct = uct_aus(d["abstimmung"]["stark"])

    def uct_zeit(s, n, i):
        rot, blau, farbe = mzh_uct.absolute_steine(uct.br, s)
        t = time.perf_counter()
        uct.zug(rot, blau, farbe, n, C.SEED_MESSUNG, i)
        return time.perf_counter() - t

    zeilen = []
    for v in C.VERFAHREN:
        suche, netz = suchen[v]

        def netz_zeit(s, sims):
            me, op = b.stellungen([s])
            t = time.perf_counter()
            suche.lauf(me, op, sims, netz)
            return time.perf_counter() - t

        netz_zeit(stellungen[0], C.SIMS_HAUPT)        # Tabellen anlegen, bevor gemessen wird
        zeilen.append({"verfahren": v, **_gleiche_zeit(netz_zeit, uct_zeit, stellungen, C.SIMS_HAUPT)})
        print(zeilen[-1], flush=True)
    schreibe("faktor", zeilen)


def zeitgleich(pool, prozesse):
    """Beide Verfahren mit SIMS_HAUPT Simulationen gegen UCT stark bei etwa gleicher Rechenzeit; alle Stände, beide Zufalls-Seeds."""
    d = lies()
    cfg = d["abstimmung"]["stark"]
    n_uct = {z["verfahren"]: z["sims_uct"] for z in d["faktor"]}
    jobs = [(v, seed, m, C.SIMS_HAUPT, "stark", cfg, n_uct[v]) for v in C.VERFAHREN for seed in C.SEEDS for m in C.MARKEN]
    zeilen = []
    for z in pool.imap_unordered(_gegen_uct, jobs):
        zeilen.append(z)
        print({k: z[k] for k in ("verfahren", "seed", "marke", "sims_uct", "punkte", "se")}, flush=True)
    schreibe("zeitgleich", sorted(zeilen, key=lambda x: (x["verfahren"], x["seed"], x["marke"])))


def sammle_training():
    zeilen = []
    for v in C.VERFAHREN:
        for seed in C.SEEDS:
            pfad = ORDNER / "tools" / f"training_{v}_s{seed}.jsonl"
            zeilen += [json.loads(z) for z in pfad.read_text(encoding="utf-8").splitlines() if z.strip()]
    schreibe("training", zeilen)


def check(voll: bool, pool, prozesse: int = 6):
    """Neu rechnen und vergleichen. Netzpartien sind nur auf derselben Plattform bitgleich (BLAS); der UCT-Vergleich überall."""
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}
    punkte = duelle_punkte() if voll else [(C.DEFAULT_MARKE, C.SIMS_HAUPT, s, s) for s in C.SEEDS]
    alt = {(z["marke"], z["sims"], z["seed_az"], z["seed_mz"]): z for z in d["duelle"]}
    fehler = 0
    for z in pool.imap_unordered(_duell_netze, punkte):
        k = (z["marke"], z["sims"], z["seed_az"], z["seed_mz"])
        if abs(z["punkte"] - alt[k]["punkte"]) > 1e-9 or z["beispiele"] != alt[k]["beispiele"]:
            fehler += 1
            print("ABWEICHUNG", k, z["punkte"], "statt", alt[k]["punkte"], flush=True)
    if _klein(cfg) != d["kontrolle"]["klein"]:
        fehler += 1
        print("ABWEICHUNG im kleinen UCT-Vergleich", flush=True)

    def schluessel(z):
        return (z["verfahren"], z["seed"], z["marke"], z["sims"], z["gegner"], z["sims_uct"])

    abschnitte = ("gegen_uct", "ohne_suche", "zeitgleich") if voll else ("zeitgleich",)
    alt_uct = {schluessel(z): z for a in abschnitte for z in d[a] if voll or z["marke"] == C.DEFAULT_MARKE}
    jobs = [(v, seed, m, sims, g, cfg[g], n) for v, seed, m, sims, g, n in alt_uct]
    for z in pool.imap_unordered(_gegen_uct, jobs):
        if abs(z["punkte"] - alt_uct[schluessel(z)]["punkte"]) > 1e-9:
            fehler += 1
            print("ABWEICHUNG", z, "statt", alt_uct[schluessel(z)]["punkte"], flush=True)
    if voll:
        for zeile in d["kontrolle"]["zeilen"]:
            m, _ = duell_uct(pool, prozesse, cfg["stark"], cfg["pur"], zeile["sims"], "messung", C.MESS_EROEFFNUNGEN, 21, 22)
            if abs(round(m, 2) - zeile["punkte_stark"]) > 1e-9:
                fehler += 1
                print("ABWEICHUNG Kontrolle", m, "statt", zeile["punkte_stark"], flush=True)
        neu = []
        for aus in pool.imap_unordered(_modell_job, [(s, m) for s in C.SEEDS for m in C.MARKEN]):
            neu += aus
        neu = json.loads(json.dumps(sorted(neu, key=lambda x: (x["daten"], x["seed"], x["marke"], x["k"]))))
        if neu != d["modell"]:
            fehler += 1
            print("ABWEICHUNG in der Modellprüfung", flush=True)
    print(f"GEPRÜFT: {len(punkte)} Duelle, {len(jobs)} Partienreihen gegen UCT und 1 UCT-Vergleich{', Kontrollzeile und Modellprüfung' if voll else ''}, {fehler} Abweichungen")
    return fehler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("befehl", nargs="?", choices=["abstimmen", "kontrolle", "duelle", "gegen_uct", "modell", "zeiten", "faktor", "zeitgleich", "training"])
    p.add_argument("--check", action="store_true")
    p.add_argument("--voll", action="store_true")
    p.add_argument("--prozesse", type=int, default=6)
    a = p.parse_args()
    if a.befehl == "zeiten":
        zeiten()
        return
    if a.befehl == "faktor":
        faktor()
        return
    if a.befehl == "training":
        sammle_training()
        return
    with Pool(a.prozesse) as pool:
        if a.check:
            sys.exit(1 if check(a.voll, pool, a.prozesse) else 0)
        {"abstimmen": abstimmen, "kontrolle": kontrolle, "duelle": duelle, "gegen_uct": gegen_uct, "modell": modell, "zeitgleich": zeitgleich}[a.befehl](pool, a.prozesse)


if __name__ == "__main__":
    main()
