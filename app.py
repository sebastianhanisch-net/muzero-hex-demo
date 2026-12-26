"""MuZero an Hex: Was kostet es, die Regeln nicht zu kennen? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

AlphaZero schaut mit den echten Regeln voraus, MuZero mit einem gelernten Modell. Beide lernen nur aus Partien gegen sich selbst, mit demselben Ablauf und gleich vielen Partien.
Die Messreihen sind vorgerechnet (`mzh_daten.json`, Erzeuger `tools/mzh_messen.py`); die Modellprüfung in Experiment 1 wird live gerechnet (reines numpy).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import mzh_constants as C
import mzh_daten as D
import mzh_evaluation as ev
from mzh_daten import ganz, komma, paar
from mzh_layout import dunkles_design, kopf_css
from mzh_pdf_export import bericht
from mzh_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
)
from mzh_visualization import figur_kurve, figur_modell, figur_partie, figur_uct, figur_wahr

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="MuZero an Hex – Sebastian Hanisch", layout="wide")

@st.cache_data(show_spinner=False)
def _modell(partie, zug, schritte):
    return ev.analyse_modell(partie, zug, schritte)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in mzh_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧠 MuZero an Hex: Was kostet es, die Regeln nicht zu kennen?")

st.markdown(
    """
Eine Baumsuche probiert Zugfolgen aus, bevor sie zieht. Dafür muss sie wissen, was ein Zug **bewirkt**. **AlphaZero** hat die Spielregeln eingebaut. **MuZero** bekommt sie unterhalb der Wurzel seiner Suche nicht: Es lernt ein
**Modell**, das aus einem gedachten Zustand und einem Zug den nächsten gedachten Zustand macht. Beide lernen hier **nur aus Partien gegen sich selbst**, mit demselben Ablauf und gleich vielen Partien, am
Brettspiel **Hex** (5×5). Die Demo misst, was das Nichtkennen der Regeln kostet.

Weiter unten: **Von Hand: ein gedachter Zustand nach Partieende**, die Experimente **Was hält das Modell für erlaubt?** und **Wie viele Partien kostet es?**, dann **Wo die Annahmen enden** und die
**Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/regeln-selbst-lernen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Baumsuche probiert Zugfolgen in Gedanken aus, bevor sie zieht. Dafür muss sie wissen, was ein Zug bewirkt. **AlphaZero** hat dafür die Spielregeln. **MuZero** bekommt sie beim Vorausdenken nicht und lernt selbst ein **Modell**: Aus einer gedachten Lage und einem Zug macht es die nächste gedachte Lage. Vorgegeben bleiben unter anderem die Form des Bretts, der Wechsel der Spieler und am echten Brett die freien Felder. Beide lernen nur aus Partien gegen sich selbst. Die Demo zeigt am Brettspiel Hex, welche Züge das Modell in gedachten Lagen vorschlagen würde, und wie sich der Abstand zwischen beiden mit mehr Übung verändert. Die beiden Verfahren unterscheiden sich nicht nur in den Regeln.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/regeln-selbst-lernen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert MuZero an Hex", expanded=True):
    st.markdown(
        f"""
1. **Hex:** Zwei Spieler setzen abwechselnd Steine auf ein Rautenbrett mit sechseckigen Feldern. **Rot** will oben mit unten verbinden, **Blau** links mit rechts. Es gibt kein Unentschieden.
2. **Darstellung:** Ein Netz übersetzt das Brett in einen **gedachten Zustand**: 48 Zahlen je Feld, ohne vorgegebene Bedeutung.
3. **Dynamik:** Ein zweites Netz bekommt den gedachten Zustand und einen Zug und liefert den gedachten Zustand danach. Es ist das **gelernte Regelwerk**.
4. **Vorhersage:** Ein drittes Netz liest aus einem gedachten Zustand eine **Zugbewertung**, eine **Bewertung** (wer liegt vorn) und die Antwort auf „**Ist die Partie zu Ende?**“.
5. **Lernen:** Gespielt wird mit {C.SIMS_HAUPT} Simulationen je Zug. Gelernt wird nicht, das Brett wiederherzustellen, sondern {5} Züge weit im Modell richtig zu bewerten.
6. **Vorgegeben bleibt** (bei beiden Verfahren): die Form des Bretts, der Spielerwechsel samt Sicht (der gedachte Zustand wird nach jedem Zug gespiegelt), die 180-Grad-Drehung als Datenvermehrung, und an der
**Wurzel** der Suche sind belegte Felder ausgeblendet. Weiter unten im Baum bekommt MuZero nicht gesagt, welche Felder frei sind.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Experiment 1: Modell")
    partie = st.selectbox("Partie", options=list(range(C.E1_PARTIEN)), key="partie_wahl", format_func=lambda i: f"Partie {i + 1}",
                          help="Vier gespeicherte Partien AlphaZero gegen MuZero (fertiger Stand, 64 Simulationen). Sie liefern die Stellungen.")
    zug = st.slider("Gespielte Züge", *bounds("zug_slider"), key="zug_slider", help="So viele Züge der Partie sind gesetzt. Zu große Werte zeigen die letzte Stellung vor dem Ende.")
    schritte = st.select_slider("Schritte voraus im Modell", options=C.SCHRITTE, key="schritte_wahl")
    st.header("⚙️ Experiment 2: Messreihen")
    marke = st.select_slider("Trainingsstand (Partien gegen sich selbst)", options=C.MARKEN, key="marke_wahl", format_func=ganz)
    sims = st.select_slider("Simulationen je Zug (AlphaZero gegen MuZero)", options=C.SIMS_WERTE, key="sims_wahl", format_func=ganz)
    gegner = st.radio("Vergleich mit der Suche ohne Netz", options=list(C.GEGNER), key="gegner_wahl", format_func=C.GEGNER_NAMEN.get,
                      help="UCT: Baumsuche ohne Netz mit Zufallsläufen. Die starke Fassung nutzt zusätzlich Hex-Kenntnis (Brücken) und RAVE.")

sync_query_params({"partie_wahl": partie, "zug_slider": zug, "schritte_wahl": schritte, "marke_wahl": marke, "sims_wahl": sims, "gegner_wahl": gegner})

partie, zug, schritte, marke, sims = int(partie), int(zug), int(schritte), int(marke), int(sims)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.caption(f"Punkte von AlphaZero gegen MuZero in Prozent (50 % wäre gleich stark), Mittel der vier Paarungen der Zufalls-Seeds, nach {ganz(marke)} Partien Training.")
spalten = st.columns(len(C.SIMS_WERTE))
for spalte, s in zip(spalten, C.SIMS_WERTE):
    je = D.paarungen(marke, s)
    spalte.metric(f"{ganz(s)} Simulationen je Zug", f"{komma(sum(je) / len(je))} %")
    spalte.caption(f"vier Paarungen: {paar(je, 0)}")

st.markdown("## ❓ Kernfrage: Was kostet es, die Regeln nicht zu kennen?")
kern_art, kern_text = ev.verdict_kurve(list(C.MARKEN), [D.paarungen(m, C.SIMS_HAUPT) for m in C.MARKEN])
getattr(st, kern_art)(kern_text)
st.caption(f"{C.SIMS_HAUPT} Simulationen je Zug. Je Wert und Paarung 200 Partien: 100 Eröffnungen mit 2 Zufallssteinen, jede zweimal mit getauschten Seiten.")


def _zeit(m: int) -> dict:
    return {v: (D.faktor(v)["sims_uct"], D.zeitgleich_je_seed(v, m)) for v in C.VERFAHREN}


fertig = C.MARKEN[-1]
zeit_art, zeit_text = ev.verdict_zeit(fertig, C.SIMS_HAUPT, {v: D.uct_je_seed(v, fertig, "stark") for v in C.VERFAHREN}, _zeit(fertig))
getattr(st, zeit_art)(zeit_text)
st.table([{"Verfahren": C.NAMEN[v], f"gleiche Zahl: gegen {C.SIMS_HAUPT} Durchläufe": f"{paar(D.uct_je_seed(v, fertig, 'stark'))} %",
           "Durchläufe bei etwa gleicher Zeit": ganz(D.faktor(v)["sims_uct"]), "etwa gleiche Zeit": f"{paar(D.zeitgleich_je_seed(v, fertig))} %"} for v in C.VERFAHREN])
st.caption("„Etwa gleiche Zeit“ heißt: je Zug eine Stellung auf einem Prozessorkern dieses Rechners, die Netze in numpy, die Suche ohne Netz in reinem Python. Mit anderem Code oder Rechner verschiebt sich dieser Faktor. "
           "AlphaZero und MuZero rechnen je Zug etwa gleich lange, ihr Duell oben ist also auch ungefähr zeitgleich.")

pdf_bereich = st.container()

st.markdown("---")

# --- Von Hand -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Von Hand: was lernt das Modell nach dem Partieende?")
st.markdown(
    "MuZero darf in der Suche über das Ende hinaus weiterdenken, weil niemand ihm sagt, dass Schluss ist. Im Training wird deshalb nach dem Ende **weitergerechnet**: Der Sieger bleibt derselbe, nur die Sicht "
    "wechselt mit jedem Zug. Beispiel: Die Partie endet mit dem **dritten** gedachten Zug. Die Bewertung ist immer aus Sicht dessen, der gerade am Zug wäre:"
)
st.table(ev.hand_beispiel())
st.markdown("Ab dem dritten Schritt soll das Modell **„zu Ende“** sagen und bei jedem weiteren gedachten Zug denselben Sieger nennen (+1 und −1 abwechselnd).")

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was hält das Modell für erlaubt?")
st.caption(f"Regler: Partie, gespielte Züge, Schritte voraus. Modell von MuZero mit Zufalls-Seed {C.DEFAULT_SEED} nach {ganz(C.DEFAULT_MARKE)} Partien.")
with st.spinner("Das Modell denkt voraus …"):
    a = _modell(partie, zug, schritte)
herkunft = "aus der Partie" if a["echt"] == a["schritte"] else f"die ersten {a['echt']} aus der Partie, der Rest zufällige freie Felder (die Partie ist dann schon zu Ende)"
st.markdown(f"Ausgangsstellung: {a['k']} Steine. Dann **{schritte}** Züge weiter ({herkunft}), in der linken Ansicht nummeriert. Rechts, was das Modell nach denselben Zügen in seinem gedachten Zustand für gute "
            "Züge hält, in Prozent **über alle Felder**: Ein rot oder blau umrandetes Feld ist belegt, das Modell dürfte dort nichts vorschlagen.")
links, rechts = st.columns(2)
with links:
    st.markdown("**Das wahre Brett**")
    st.plotly_chart(figur_wahr(a["brett"], a["k"]), width="stretch", key="bild_wahr")
with rechts:
    st.markdown("**Zugbewertung aus dem gedachten Zustand**")
    st.plotly_chart(figur_modell(a["brett"], a["anteile"]), width="stretch", key="bild_modell")
m1, m2, m3 = st.columns(3)
m1.metric("Modell: „Partie zu Ende“", f"{komma(100 * a['p_ende'], 0)} %")
m1.caption("in Wahrheit: zu Ende" if a["zu_ende"] else "in Wahrheit: läuft noch")
m2.metric("Bewertung", komma(a["wert"], 2).replace("-", "−"))
m2.caption(f"für den Spieler am Zug ({ev.FARBE[a['am_zug']]}), Skala −1 bis +1")
m3.metric("Auf belegten Feldern", f"{komma(100 * a['anteil_belegt'], 1)} %")
m3.caption("Anteil der Zugbewertung")
art1, text1 = ev.verdict_modell(a["zu_ende"], a["p_ende"], a["sieger"], a["sieger_modell"], a["anteil_belegt"], schritte)
getattr(st, art1)(text1)
with st.expander("Wie gut stimmt das über viele Stellungen?"):
    for name, titel in (("eigene", "Stellungen aus eigenen Partien des Modells"), ("zufall", "Stellungen aus Zufallspartien")):
        st.markdown(f"**{titel}** (Zufalls-Seed 1 / 2, in %)")
        zeilen = []
        for m in C.MARKEN:
            for k in C.SCHRITTE:
                e = [D.modell(s, m, name, k) for s in C.SEEDS]
                zeilen.append({"Partien": ganz(m), "Schritte": k, "Ende erkannt": paar([x["ende_erkannt"][0] for x in e]), "kein Fehlalarm": paar([x["kein_fehlalarm"][0] for x in e]),
                               "Sieger richtig im Endzug": paar([x["sieger_richtig"][0] for x in e]), "Anteil auf belegten Feldern": paar([x["anteil_belegt"][0] for x in e])})
        st.table(zeilen)
    st.caption(f"Je Zeile {C.MODELL_PARTIEN} Partien. „Ende erkannt“: Stellungen, bei denen der gedachte Zug genau die Partie beendet; „kein Fehlalarm“ und „Anteil auf belegten Feldern“: Stellungen, die danach noch offen sind.")

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie viele Partien kostet es?")
st.caption("Regler: Trainingsstand, Simulationen, Gegner für den Vergleich. Alle Werte sind vorgerechnet (200 Partien je Punkt und Paarung).")
art2, text2 = ev.verdict_duell(sims, marke, D.paarungen(marke, sims))
getattr(st, art2)(text2)
st.markdown(f"**AlphaZero gegen MuZero** ({ganz(sims)} Simulationen je Zug)")
st.plotly_chart(figur_kurve(sims), width="stretch", key="bild_kurve")
art3, text3 = ev.verdict_uct(marke, D.uct_je_seed("az", marke, gegner), D.uct_je_seed("mz", marke, gegner), C.GEGNER_NAMEN[gegner], _zeit(marke) if gegner == "stark" else None)
getattr(st, art3)(text3)
st.markdown(f"**Beide gegen die Suche ohne Netz** ({C.GEGNER_NAMEN[gegner]}, {C.SIMS_HAUPT} Simulationen je Zug für beide Seiten)")
st.plotly_chart(figur_uct(gegner), width="stretch", key="bild_uct")

st.markdown("**Eine Partie zum Durchklicken** (AlphaZero und MuZero mit Zufalls-Seed 1, gleiche Eröffnung, einmal mit AlphaZero als Rot, einmal als Blau)")
beispiele = D.duell(marke, sims, 1, 1)["beispiele"]
p_links, p_rechts = st.columns(2)
for spalte, spiel, name in ((p_links, beispiele[0], "bild_partie_rot"), (p_rechts, beispiele[1], "bild_partie_blau")):
    with spalte:
        az_farbe = "Rot" if spiel["az_ist_rot"] else "Blau"
        sieger = ev.FARBE[spiel["sieger"]]
        wer = "AlphaZero" if sieger == az_farbe else "MuZero"
        st.markdown(f"AlphaZero spielt **{az_farbe}**; nach {len(spiel['zuege'])} Zügen gewinnt **{sieger}** ({wer}).")
        st.plotly_chart(figur_partie(spiel["zuege"], start=C.EROEFFNUNG_STEINE), width="stretch", key=name)

with st.expander("Alle Messwerte"):
    st.markdown("**AlphaZero gegen MuZero**: Punkte von AlphaZero in %, Paarungen 1–1 / 1–2 / 2–1 / 2–2")
    st.table([{"Partien": ganz(m), **{f"{ganz(s)} Sim.": paar(D.paarungen(m, s)) for s in C.SIMS_WERTE}} for m in C.MARKEN])
    for g, name in C.GEGNER_NAMEN.items():
        st.markdown(f"**Gegen {name}**: Punkte in %, Zufalls-Seed 1 / 2")
        st.table([{"Partien": ganz(m), "AlphaZero": paar(D.uct_je_seed("az", m, g)), "MuZero": paar(D.uct_je_seed("mz", m, g)),
                   "AlphaZero ohne Suche": paar([D.ohne_suche("az", s, m, g)["punkte"] for s in C.SEEDS]),
                   "MuZero ohne Suche": paar([D.ohne_suche("mz", s, m, g)["punkte"] for s in C.SEEDS])} for m in C.MARKEN])
    st.markdown(f"**Gegen UCT stark bei etwa gleicher Rechenzeit** ({ganz(D.faktor('az')['sims_uct'])} Durchläufe gegen AlphaZero, {ganz(D.faktor('mz')['sims_uct'])} gegen MuZero)")
    st.table([{"Partien": ganz(m), "AlphaZero": paar(D.zeitgleich_je_seed("az", m)), "MuZero": paar(D.zeitgleich_je_seed("mz", m))} for m in C.MARKEN])
    k = D.abschnitt("kontrolle")["zeilen"][0]
    st.caption(f"UCT stark holt gegen UCT pur {komma(k['punkte_stark'])} % (Standardfehler {komma(k['se'])}).")
with st.expander("Trainingsdauer und Rechenzeit je Zug"):
    st.table([{"Partien": ganz(m), **{f"{C.NAMEN[v]}: Minuten, Seed 1 / 2": paar([D.training(v, s, m)["minuten"] for s in C.SEEDS]) for v in C.VERFAHREN},
               **{f"{C.NAMEN[v]}: Stellungen": " / ".join(ganz(D.training(v, s, m)["positionen"]) for s in C.SEEDS) for v in C.VERFAHREN}} for m in C.MARKEN])
    st.table([{"Simulationen": ganz(s), "AlphaZero: Sekunden je Zug (Median)": komma(D.zeit("az", s)["median_s"], 3), "MuZero": komma(D.zeit("mz", s)["median_s"], 3),
               "UCT stark": komma(D.zeit("uct_stark", s)["median_s"], 3)} for s in C.SIMS_WERTE])
    st.markdown("**Etwa gleiche Rechenzeit je Zug** (gemessen abwechselnd auf denselben Stellungen)")
    st.table([{"Verfahren": C.NAMEN[v], "Simulationen": ganz(D.faktor(v)["sims"]), "Netz: Sekunden je Zug": komma(D.faktor(v)["netz_s"], 3), "Durchläufe ohne Netz": ganz(D.faktor(v)["sims_uct"]),
               "ohne Netz: Sekunden je Zug": komma(D.faktor(v)["uct_s"], 3), "Faktor": komma(D.faktor(v)["sims_uct"] / D.faktor(v)["sims"], 1)} for v in C.VERFAHREN])
    st.caption("Training auf einer GTX 1650; die Minuten entstanden, während auf dem Rechner auch Messungen liefen. Züge auf einem Prozessorkern desselben Rechners (Netze in numpy, UCT in reinem Python; die Zeiten hängen von "
               "dieser Umsetzung ab). Die beiden Zeittabellen stammen aus getrennten Messungen. Auf anderen Rechnern und in der Cloud sind die Zeiten anders.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Brett 5×5** | Alle Zahlen gelten für dieses Brett. Auf größeren Brettern kann das Ergebnis anders aussehen; gemessen ist das nicht. |
| **Kleine Netze**, gleicher Trainingsablauf | Verkleinerte Nachbildungen, kein AlphaZero oder MuZero in voller Größe. |
| **Gleich viele Partien** | Die Stellungen und die Trainingszeit sind nicht gleich: MuZero sieht andere Partien und trainiert länger (Tabelle oben). |
| **Nicht nur die Regeln** | MuZero hat andere Netze, und nur bei ihm werden die Gradienten begrenzt. Der gemessene Abstand kommt nicht zwingend allein von den fehlenden Regeln. |
| **Gleiche Zahl oder gleiche Zeit** (Vergleich ohne Netz) | Eine Simulation mit Netz kostet hier viel mehr Zeit als ein Durchlauf ohne Netz. Beide Vergleiche stehen oben; der Faktor gilt für diese Python-Umsetzung und diesen Rechner. |
| **Gegner** | UCT abgestimmt bei 512 Durchläufen, gemessen auch mit anderen Zahlen. Stärkere klassische Hex-Programme sind nicht geprüft. |
| **Vorgaben** | MuZero bekommt Brettform, Spielerwechsel, die Drehung und an der Wurzel die freien Felder. „Kennt keine Regeln“ gilt nur für die Schritte im Modell. |
| **Zwei Zufalls-Seeds** | Je Verfahren zwei Netze; die Streuung zwischen Trainingsläufen ist nur grob bekannt. |
| **Kein Löser** | Über fehlerfreies Spiel sagt die Demo nichts. Auf 5×5 kann der Abstand schwinden, weil beide an die Grenze des Brettes kommen; das ist eine Deutung, nicht gemessen. |
| **Eröffnungen aus Zufallssteinen** | Gemessen wird nach 2 zufälligen Steinen. |
| **Training** | Die Rechnung auf der Grafikkarte ist nicht bitgleich wiederholbar. |
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/regeln-selbst-lernen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Brett, gesucht ist ein Zug. AlphaZero baut den Suchbaum mit den echten Stellungen, MuZero mit gedachten Zuständen $s_k$, die ein gelerntes Modell liefert.

| Symbol | Bedeutung |
|---|---|
| $o$ | das echte Brett (Sicht des Spielers am Zug) |
| $s_k$ | gedachter Zustand nach $k$ gedachten Zügen |
| $a_k$ | gedachter Zug |
| $h$, $g$, $f$ | Darstellung, Dynamik, Vorhersage (drei Netze) |
| $p_k$, $v_k$, $e_k$ | Zugbewertung, Bewertung, „zu Ende“ aus $s_k$ |
| $\pi_k$ | Besuchsanteile der Suche in der echten Partie, $k$ Züge später |
| $z_k$ | Ausgang aus Sicht des nach $k$ Zügen Ziehenden, $+1$ oder $-1$ |
| $K$ | Schritte, die im Training abgerollt werden |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/regeln-selbst-lernen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: ein Brett. Gesucht: ein Zug. AlphaZero baut den Suchbaum mit den echten Stellungen, MuZero mit gedachten Zuständen.

| Symbol | Bedeutung |
|---|---|
| $o$ | das echte Brett (Sicht des Spielers am Zug) |
| $s_k$ | gedachter Zustand nach $k$ gedachten Zügen |
| $a_k$ | gedachter Zug |
| $h, g, f$ | Darstellung, Dynamik, Vorhersage (drei Netze) |
| $p_k, v_k, e_k$ | Zugbewertung, Bewertung, „zu Ende“ aus $s_k$ |
| $\pi_k$ | Besuchsanteile der Suche in der echten Partie, $k$ Züge später |
| $z_k$ | Ausgang aus Sicht des nach $k$ Zügen Ziehenden, $+1$ oder $-1$ |
| $K$ | Schritte, die im Training abgerollt werden (hier 5) |

**Modell.**
$$s_0 = h(o), \qquad s_k = g(s_{k-1}, a_k), \qquad (p_k, v_k, e_k) = f(s_k).$$
Nach jedem Schritt wird $s_k$ auf quadratisches Mittel 1 skaliert. **Abweichungen von der MuZero-Arbeit:** Dort wird auf den Bereich $[0, 1]$ skaliert. Hier gilt das quadratische Mittel, und die Köpfe rechnen mit ReLU mit
Leck (0,1); beides soll verhindern, dass der Bewertungskopf ausfällt. Ein Vergleich mit der Skalierung der Arbeit ist hier nicht gemessen. Für MuZero werden die Gradienten auf die Norm 10 begrenzt.

**Lernziel.** Mit echten Zügen $a_1, \dots, a_K$ aus der Partie:
$$\ell = \ell_0 + \frac{1}{K} \sum_{k=1}^{K} \ell_k, \qquad \ell_0 = (v_0 - z_0)^2 - \pi_0^\top \log p_0, \qquad \ell_k = (v_k - z_k)^2 - \pi_k^\top \log p_k + \mathrm{BCE}(e_k, \text{zu Ende}_k),$$
mit $z_k = (-1)^k z_0$. Nach dem Ende der Partie zählt die Zugbewertung nicht mehr, der Ausgang bleibt (Zielwert „absorbierend“), die gedachten Züge sind zufällig. Der Gradient am Eingang der Dynamik wird halbiert.
An der Wurzel ($\ell_0$) sind belegte Felder ausgeblendet. $e_k$ lernt das Ende als eigene Ausgabe; die Suche benutzt sie nicht.

**Suche.** PUCT wie bei AlphaZero, $c = 1{,}5$. Unterhalb der Wurzel sind alle Felder wählbar und es gibt kein Ende: Die Bewertung des Netzes trägt den Ausgang.

**Literatur.** J. Schrittwieser u. a.: *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, arXiv 1911.08265 (in Teilen gelesen). D. Silver u. a.: *Mastering Chess and Shogi by Self-Play with a
General Reinforcement Learning Algorithm*, arXiv 1712.01815 (in Teilen gelesen).
"""
    )

with pdf_bereich:
    zeilen_pdf = [("Trainingsstand", f"{ganz(marke)} Partien"), ("Simulationen je Zug (AlphaZero gegen MuZero)", ganz(sims)),
                  ("Punkte AlphaZero, Paarungen 1-1 / 1-2 / 2-1 / 2-2", f"{paar(D.paarungen(marke, sims))} %"),
                  ("Stellung (Experiment 1)", f"Partie {partie + 1}, {a['k']} Züge, {schritte} Schritte voraus")]
    stand = (partie, zug, schritte, marke, sims, gegner)
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("MuZero an Hex: Was kostet es, die Regeln nicht zu kennen?", zeilen_pdf, [kern_text, zeit_text, text1, text2, text3]), stand)
    if st.session_state.get("pdf", (None, None))[1] == stand:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="muzero-hex.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
