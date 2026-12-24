# MuZero an Hex: Was kostet es, die Regeln nicht zu kennen? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-muzero-hex-demo.streamlit.app/)**

Diese Demo gehört zur Konzeptreihe „Planen mit Modell“. Die Vorgänger-Demo (`alphazero-hex-demo`) sucht mit den echten Spielregeln; hier muss das Verfahren die Regeln für sein Vorausschauen unterhalb der Wurzel seiner Suche **selbst lernen** (nach dem Vorbild von MuZero). Beide Verfahren
lernen nur aus Partien gegen sich selbst, mit demselben Ablauf und gleich vielen Partien, am Brettspiel **Hex** (5×5).

## Kernfrage

Was kostet es, die Regeln nicht zu kennen: mehr Partien, Rechenzeit, Spielstärke?

## Befunde und Korrekturen

**In diesem Aufbau (Hex 5×5) braucht MuZero ohne Regeln im Modell mehr Partien.** Nach 5 000 Partien holt AlphaZero gegen MuZero im Mittel der vier Paarungen der Zufalls-Seeds 96,8 % der Punkte (64 Simulationen je Zug). Der Abstand schrumpft mit mehr Training in jedem gemessenen Schritt; nach 40 000 Partien holt AlphaZero nur noch 54,8 % der Punkte.

Gegen UCT stark (64 Simulationen je Zug auf beiden Seiten) zeigt sich dasselbe von der anderen Seite: AlphaZero steht schon nach 5 000 Partien bei 76,5 / 74,5 % und legt danach kaum zu (nach 40 000: 78,0 / 76,0 %). MuZero beginnt bei 27,5 / 1,0 % und kommt erst nach und nach heran: bei 30 000 Partien 76,0 / 76,0 %, bei 40 000 Partien 77,5 / 75,5 % (Zufalls-Seed 1 / 2). Die beiden MuZero-Läufe unterscheiden sich in den frühen Ständen stark.

**Gegen die Suche ohne Netz hängt viel davon ab, was „gleich“ heißt.** Ein Netzzug mit 64 Simulationen kostet hier etwa so viel Zeit wie 590 (AlphaZero) bzw. 600 (MuZero) Durchläufe ohne Netz. Bekommt die Suche ohne Netz so viele, holt AlphaZero nach 40 000 Partien noch 60,0 / 60,0 % und MuZero 59,5 / 55,0 % (Zufalls-Seed 1 / 2); nach 5 000 Partien sind es 52,5 / 53,5 % und 8,5 / 0,5 %. Diese Faktoren gelten für diese Python-Umsetzung auf diesem Rechner.

## Modell

* **AlphaZero:** ein Netz (7 Schichten, 48 Kanäle) bewertet echte Stellungen; die Suche (PUCT) baut den Baum mit den Regeln.
* **MuZero:** Darstellung (5 Schichten), Dynamik (4) und Vorhersage (2 plus Köpfe), je 48 Kanäle. Die Suche rechnet im gedachten Zustand; nur an der Wurzel sind belegte Felder ausgeblendet.
* **Vorgegeben bei beiden:** Brettgeometrie (Sechseck-Nachbarschaft, Randebenen), 180-Grad-Drehung als Datenvermehrung, Spielerwechsel samt Sicht (der gedachte Zustand wird nach jedem Zug gespiegelt), freie Felder an der Wurzel.
* **Abweichungen von der MuZero-Arbeit:** Der gedachte Zustand wird auf quadratisches Mittel 1 skaliert statt auf [0, 1]; die Köpfe (bei beiden Verfahren) rechnen mit ReLU mit Leck (0,1); Gradientennorm auf 10 begrenzt; 64 Simulationen statt 800; eigene Ausgabe „zu Ende?“, die die Suche nicht benutzt.
* **Training:** 1 024 Partien gleichzeitig, 64 Simulationen je Zug, bis 40 000 Partien, Stände nach 5 000, 10 000, 20 000, 30 000 und 40 000, Zufalls-Seeds 1 und 2. MuZero rollt 5 Schritte im Modell ab.
* **Zufall:** SplitMix64. Das Training läuft in PyTorch auf der Grafikkarte und ist nicht bitgleich wiederholbar.

## Methodik

| Baustein | Inhalt |
|---|---|
| Duelle | AlphaZero gegen MuZero, gleicher Stand, gleich viele Simulationen (16, 64, 256), alle vier Paarungen der Seeds, je 200 Partien |
| Vergleich ohne Netz | UCT stark (RAVE, Brückenantwort; Ergebnis: c = 0,1, RAVE b = 0,05, neuer Knoten ab 12 Besuchen) und UCT pur (c = 0,7), abgestimmt auf 5×5 bei 512 Durchläufen auf 100 Eröffnungen, die nicht in der Messung vorkommen (Zufalls-Seed 500) |
| Modellprüfung | je Stand und Seed 400 eigene Partien und 400 Zufallspartien: Ende, Sieger, Anteil der Zugbewertung auf belegten Feldern nach 1, 3, 5 gedachten Zügen |
| Messung | 100 Eröffnungen mit 2 Zufallssteinen, mit Seitentausch, Zufalls-Seed 1000; Standardfehler über die Eröffnungen, höchstens 3,7 Punkte |

Die Werte liegen vorgerechnet in `mzh_daten.json` (`tools/mzh_messen.py`, mit `--check`).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `mzh_daten.json` und werden von `tests/test_claims.py` geprüft.

**Punkte von AlphaZero gegen MuZero in %** (Mittel der vier Paarungen; Einzelwerte in der App)

| Partien | 16 Sim. | 64 Sim. | 256 Sim. |
|---|---|---|---|
| 5 000 | 96,9 | 96,8 | 97,1 |
| 10 000 | 87,8 | 88,0 | 88,5 |
| 20 000 | 67,9 | 68,9 | 67,9 |
| 30 000 | 61,9 | 59,0 | 58,2 |
| 40 000 | 55,5 | 54,8 | 53,1 |

**Beide gegen UCT stark (64 Simulationen je Zug), Punkte in %, Zufalls-Seed 1 / 2**

| Partien | AlphaZero | MuZero |
|---|---|---|
| 5 000 | 76,5 / 74,5 | 27,5 / 1,0 |
| 10 000 | 77,0 / 75,5 | 65,0 / 28,0 |
| 20 000 | 78,0 / 78,0 | 73,0 / 65,0 |
| 30 000 | 80,0 / 79,0 | 76,0 / 76,0 |
| 40 000 | 78,0 / 76,0 | 77,5 / 75,5 |

**Beide gegen UCT stark bei etwa gleicher Rechenzeit** (64 Simulationen mit Netz; die Suche ohne Netz bekommt je Zug so viele Durchläufe, wie auf diesem Rechner etwa gleich lange rechnen)

| Partien | AlphaZero (gegen 590) | MuZero (gegen 600) |
|---|---|---|
| 5 000 | 52,5 / 53,5 | 8,5 / 0,5 |
| 10 000 | 58,5 / 58,5 | 33,5 / 9,0 |
| 20 000 | 59,0 / 60,0 | 51,5 / 40,5 |
| 30 000 | 60,5 / 59,5 | 57,5 / 51,0 |
| 40 000 | 60,0 / 60,0 | 59,5 / 55,0 |

**Was das gelernte Modell weiß.** Nach 40 000 Partien erkennt es das Partieende fünf gedachte Züge im Voraus in Stellungen aus eigenen Partien zu 100,0 / 98,2 %, in Stellungen aus Zufallspartien zu 93,8 / 83,8 % (Zufalls-Seed 1 / 2). Auf belegte Felder legt es nach fünf Zügen in offenen Stellungen im Mittel weniger als 0,2 % seiner Zugbewertung. Nach 5 000 Partien ist das Ende fünf Züge voraus in eigenen Partien erst zu 54,8 / 1,5 % erkannt.

| Frage | Befund |
|---|---|
| Was kostet das Training? (40 000 Partien, GTX 1650) | AlphaZero 17,7 / 11,4 Minuten, MuZero 29,8 / 28,4 Minuten (Seed 1 / 2; währenddessen liefen auch Messungen) |
| Wie lange dauert ein Zug bei 64 Simulationen? (ein Prozessorkern) | AlphaZero 0,047 s, MuZero 0,039 s (Median) |
| Ist UCT stark stärker als pur? | UCT stark holt gegen UCT pur bei 64 Simulationen 93,5 % |

## Ehrliche Grenzen

* Brett 5×5; auf größeren Brettern kann das Ergebnis anders aussehen.
* Gleich viele Partien heißt nicht gleich viele Stellungen oder gleiche Trainingszeit.
* Der Faktor für „etwa gleiche Zeit je Zug“ (AlphaZero: 64 Simulationen ≙ 590 Durchläufe, MuZero: 64 Simulationen ≙ 600 Durchläufe) stammt aus einer Messung auf einem Prozessorkern dieses Rechners mit den Netzen in numpy und der Suche ohne Netz in reinem Python. Mit anderem Code oder Rechner verschiebt er sich, und damit auch der Vergleich.
* „Ohne Regeln“ meint die Schritte im Modell; Brettform, Spielerwechsel, Drehung und die freien Felder an der Wurzel sind vorgegeben.
* Die beiden Verfahren unterscheiden sich nicht nur in den Regeln: MuZero hat andere Netze, nur bei ihm werden die Gradienten begrenzt, und es lernt aus anderen Stellungen. Der gemessene Abstand kommt nicht zwingend allein von den fehlenden Regeln.
* Zwei Trainings-Seeds, ein Brett, eine Netzgröße, grob abgestimmter Gegner ohne Netz.
* Kein Löser: Ob der schwindende Abstand an der Brettgröße liegt, ist eine Deutung, nicht gemessen.
* Verkleinerte Nachbildungen, kein AlphaZero oder MuZero in voller Größe.

## Befunde und Korrekturen gegenüber dem Plan

* Die Botschaft des Plans („ohne Regeln braucht es mehr Partien“) hält in der neuen Messung. Alle Netze sind neu trainiert und neu gemessen; in README und App steht keine Zahl aus der Vormessung.
* Beide Gegner ohne Netz laufen in reinem Python und wurden auf 5×5 neu abgestimmt. In einer ersten Fassung kamen 17 der 100 Abstimmungs-Eröffnungen auch in der Messung vor; jetzt überschneiden sie sich nicht.
* In derselben ersten Fassung fehlte der RAVE-Statistik der Gewinnzug, wenn die Suche in einem schon entschiedenen Knoten endete. Das ist behoben; alle Partien gegen UCT sind neu gerechnet.
* Der Plan verglich nur bei gleich vielen Simulationen. Der Vergleich bei etwa gleicher Rechenzeit ist dazugekommen.
* Die Köpfe beider Verfahren rechnen mit ReLU mit Leck; in einem verworfenen ersten Lauf der Schwester-Demo (6×6, liegt nicht im Repo) fielen mit gewöhnlichem ReLU Kanäle des Wertkopfes aus.

## Literatur

* J. Schrittwieser, I. Antonoglou, T. Hubert u. a.: *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, arXiv 1911.08265 (in Teilen gelesen).
* D. Silver, T. Hubert, J. Schrittwieser u. a.: *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, arXiv 1712.01815 (in Teilen gelesen).

## Tests

181 Tests (`pytest tests/`), ohne PyTorch: Regeln, Suchen und Netze gegen unabhängige Rechenwege (exakter Löser auf kleinen Brettern, PUCT und Modellsuche als Schleife, langsam gerechnete Netze, Trainingsziele als Schleife), numpy gegen gespeicherte PyTorch-Ausgaben, Verdikte, Randfälle der Regler, Oberfläche (AppTest) und die Messzahlen dieser README gegen `mzh_daten.json`.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `mzh_brett.py`, `mzh_suche.py`, `mzh_uct.py` | Hex-Regeln, PUCT mit Regeln und im Modell, Baumsuche ohne Netz |
| `mzh_netz.py` | beide Netze in numpy |
| `mzh_ziele.py` | Trainingsziele (auch nach Partieende) |
| `mzh_partien.py`, `mzh_daten.py`, `mzh_evaluation.py`, `mzh_visualization.py`, `mzh_presets.py`, `mzh_pdf_export.py`, `mzh_constants.py`, `mzh_rng.py`, `mzh_layout.py` | Partienreihen, Daten, Verdikte, Figuren, Regler, PDF, Konstanten, Zufall, Kopf |
| `modul_frisch.py` | lädt geänderte Module nach einem Update neu |
| `gewichte/` | 20 Gewichtsdateien (2 Verfahren × 2 Zufalls-Seeds × 5 Stände, float16) |
| `tools/` | Training (PyTorch), Messung, Referenzausgaben |

## Bewusst nicht umgesetzt

Größere Bretter, ein Spiel mit Zufall, Belohnungen während der Partie, das Neuaufbereiten alter Partien („Reanalyse“) und größere Netze.

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

Nachrechnen: `python tools/mzh_messen.py --check` (Stichprobe) bzw. `--check --voll` (alle Duelle, Partienreihen gegen UCT, die Kontrollzeile und die Modellprüfung; Abstimmung, Zeitmessung und Training werden nicht neu gerechnet); Netzpartien sind nur auf derselben Plattform bitgleich. Training: `pip install torch`, dann `python tools/mzh_train.py az 1 40000 5000,10000,20000,30000` (bzw. `mz`).

Gebaut mit Streamlit, Plotly, numpy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
