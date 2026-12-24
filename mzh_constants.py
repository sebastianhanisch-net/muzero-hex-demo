"""Konstanten der Demo "MuZero an Hex": Brett, Messraster, Regler, Farben, Presets."""

N_BRETT = 5
EROEFFNUNG_STEINE = 2          # Zufallssteine vor Partiebeginn (Messung)
SEEDS = (1, 2)                 # Zufalls-Seeds des Trainings
VERFAHREN = ("az", "mz")
NAMEN = {"az": "AlphaZero", "mz": "MuZero"}
MARKEN = (5000, 10000, 20000, 30000, 40000)
SIMS_WERTE = (16, 64, 256)
SIMS_HAUPT = 64                # Budget der Messreihen gegen UCT
SCHRITTE = (1, 3, 5)           # Experiment 1: Züge voraus

ABSTIMM_SIMS = 512
ABSTIMM_EROEFFNUNGEN = 100
MESS_EROEFFNUNGEN = 100        # 200 Partien je Messpunkt
KLEIN_EROEFFNUNGEN, KLEIN_SIMS = 4, 64   # kleiner, plattformfester Vergleich für die Tests
BEISPIEL_EROEFFNUNGEN = 2
MODELL_PARTIEN = 400           # Partien je Datenart für die Modellprüfung
SEED_MESSUNG = 1000
SEED_ABSTIMMUNG = 500

E1_PARTIEN = 4
E1_SIMS = 64                   # Simulationen der gespeicherten Partien, aus denen die Stellungen von Experiment 1 kommen
ZUG_MAX = 18

DEFAULT_PARTIE = 0
DEFAULT_ZUG = 4
DEFAULT_SCHRITTE = 3
DEFAULT_SEED = 1
DEFAULT_MARKE = 40000
DEFAULT_SIMS = 64
DEFAULT_GEGNER = "stark"
GEGNER = ("stark", "pur")
GEGNER_NAMEN = {"stark": "UCT stark", "pur": "UCT pur"}

COLOR_ROT = "#c0392b"
COLOR_BLAU = "#2471a3"
COLOR_LEER = "#f1ece2"
COLOR_RAND = "#8d8474"
COLOR_AZ = "#1f7a5c"
COLOR_MZ = "#8e44ad"
COLOR_VERFAHREN = {"az": COLOR_AZ, "mz": COLOR_MZ}

PRESETS = {
    "Fertig trainiert (Voreinstellung)": {},
    "Wenig Partien": {"marke": 5000},
    "Halber Weg": {"marke": 20000},
    "Wenig Suche": {"sims": 16},
    "Viel Suche": {"sims": 256},
    "Gegen UCT pur": {"gegner": "pur"},
}
PRESET_HELP = {
    "Fertig trainiert (Voreinstellung)": "Beide Verfahren nach 40 000 Partien gegen sich selbst.",
    "Wenig Partien": "Stand nach 5 000 Partien: Hier ist der Unterschied zwischen den Verfahren zu sehen.",
    "Halber Weg": "Stand nach 20 000 Partien.",
    "Wenig Suche": "16 Simulationen je Zug im Vergleich AlphaZero gegen MuZero.",
    "Viel Suche": "256 Simulationen je Zug im Vergleich AlphaZero gegen MuZero.",
    "Gegen UCT pur": "Vergleich beider Verfahren mit der Baumsuche ohne jede Hex-Kenntnis.",
}
