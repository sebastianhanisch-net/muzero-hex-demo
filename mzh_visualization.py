"""Plotly-Figuren: Hexbrett (wahre Stellung, Zugbewertung des Modells, Partie zum Abspielen) und Messkurven. Alle Achsen sind fest."""

from math import sqrt

import plotly.graph_objects as go

import mzh_constants as C
import mzh_daten as D

HOEHE_ZEILE = sqrt(3) / 2
RADIUS = 1 / sqrt(3)


def _mitte(x: int, n: int):
    z, s = divmod(x, n)
    return s + 0.5 * z, -z * HOEHE_ZEILE


def _ecken(cx: float, cy: float):
    """Sechseck mit der Spitze oben, Breite 1."""
    xs = [cx + RADIUS * a for a in (0.0, sqrt(3) / 2, sqrt(3) / 2, 0.0, -sqrt(3) / 2, -sqrt(3) / 2, 0.0)]
    ys = [cy + RADIUS * b for b in (1.0, 0.5, -0.5, -1.0, -0.5, 0.5, 1.0)]
    return xs, ys


def _pfad(cx: float, cy: float) -> str:
    xs, ys = _ecken(cx, cy)
    return "M " + " L ".join(f"{x:.4f},{y:.4f}" for x, y in zip(xs[:-1], ys[:-1])) + " Z"


def _raender(fig, n: int):
    """Rote Ränder oben und unten (Rot verbindet sie), blaue links und rechts."""
    u = -(n - 1) * HOEHE_ZEILE
    for y, x0 in ((0.78, 0.0), (u - 0.78, (n - 1) / 2)):
        fig.add_shape(type="line", x0=x0 - 0.45, y0=y, x1=x0 + n - 1 + 0.45, y1=y, line=dict(color=C.COLOR_ROT, width=6))
    for dx in (-0.78, n - 1 + 0.78):
        fig.add_shape(type="line", x0=dx, y0=0.25, x1=dx + (n - 1) / 2, y1=u - 0.25, line=dict(color=C.COLOR_BLAU, width=6))
    for s in range(n):                                      # Spalten a, b, c …
        fig.add_annotation(x=s, y=1.3, text=chr(ord("a") + s), showarrow=False, font=dict(size=13))
    for z in range(n):                                      # Zeilen 1, 2, 3 … links neben dem blauen Rand
        fig.add_annotation(x=0.5 * z - 1.3, y=-z * HOEHE_ZEILE, text=str(z + 1), showarrow=False, font=dict(size=13))


def _achsen(fig, n: int, hoehe: int):
    u = -(n - 1) * HOEHE_ZEILE
    fig.add_trace(go.Scatter(x=[-1.6, (n - 1) * 1.5 + 1.0], y=[1.55, u - 1.0], mode="markers", marker=dict(opacity=0), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, fixedrange=True, scaleanchor="y")
    fig.update_yaxes(visible=False, fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=4, r=4, t=4, b=4), showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")


def _mische(farbe: str, anteil: float) -> str:
    """Von der Leerfarbe zu `farbe`, anteil in [0, 1]."""
    a = tuple(int(C.COLOR_LEER[i:i + 2], 16) for i in (1, 3, 5))
    b = tuple(int(farbe[i:i + 2], 16) for i in (1, 3, 5))
    m = [round(x + (y - x) * max(0.0, min(1.0, anteil))) for x, y in zip(a, b)]
    return f"#{m[0]:02x}{m[1]:02x}{m[2]:02x}"


def figur_wahr(zuege: list, neu_ab: int, n: int = C.N_BRETT, hoehe: int = 260):
    """Das wahre Brett nach der Zugfolge; die Züge ab `neu_ab` (die gedachten) sind schwarz umrandet und nummeriert."""
    fig = go.Figure()
    rot, blau = set(zuege[0::2]), set(zuege[1::2])
    for x in range(n * n):
        cx, cy = _mitte(x, n)
        fuell = C.COLOR_ROT if x in rot else C.COLOR_BLAU if x in blau else C.COLOR_LEER
        neu = x in zuege[neu_ab:]
        fig.add_shape(type="path", path=_pfad(cx, cy), fillcolor=fuell, line=dict(color="#111111", width=3) if neu else dict(color=C.COLOR_RAND, width=1), layer="below")
    xs = [_mitte(x, n)[0] for x in zuege[neu_ab:]]
    ys = [_mitte(x, n)[1] for x in zuege[neu_ab:]]
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=[str(i + 1) for i in range(len(xs))], textfont=dict(color="#ffffff", size=15), hoverinfo="skip"))
    _raender(fig, n)
    _achsen(fig, n, hoehe)
    return fig


def figur_modell(zuege: list, anteile, n: int = C.N_BRETT, hoehe: int = 260):
    """Zugbewertung des Modells nach den gedachten Zügen, über ALLE Felder (auch belegte). Farbe: Anteil; belegte Felder sind rot oder blau umrandet."""
    fig = go.Figure()
    rot, blau = set(zuege[0::2]), set(zuege[1::2])
    hoechst = max(float(max(anteile)), 1e-9)
    xs, ys, texte, farben = [], [], [], []
    for x in range(n * n):
        cx, cy = _mitte(x, n)
        staerke = 0.9 * float(anteile[x]) / hoechst
        fuell = _mische(C.COLOR_MZ, staerke)
        linie = dict(color=C.COLOR_ROT if x in rot else C.COLOR_BLAU, width=4) if x in rot or x in blau else dict(color=C.COLOR_RAND, width=1)
        fig.add_shape(type="path", path=_pfad(cx, cy), fillcolor=fuell, line=linie, layer="below")
        if anteile[x] >= 0.005:
            xs.append(cx)
            ys.append(cy)
            texte.append(f"{100 * anteile[x]:.0f}")
            farben.append("#ffffff" if staerke > 0.55 else "#222222")
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(color=farben, size=13), hoverinfo="skip"))
    _raender(fig, n)
    _achsen(fig, n, hoehe)
    return fig


def _brett_spuren(zuege: list, k: int, n: int):
    """Drei Polygonspuren (leer, Rot, Blau) und die Zugnummern nach k Zügen."""
    rot, blau = set(zuege[:k:2]), set(zuege[1:k:2])
    spuren = []
    for menge, farbe in ((set(range(n * n)) - rot - blau, C.COLOR_LEER), (rot, C.COLOR_ROT), (blau, C.COLOR_BLAU)):
        xs, ys = [], []
        for x in sorted(menge):
            a, b = _ecken(*_mitte(x, n))
            xs += a + [None]
            ys += b + [None]
        spuren.append(go.Scatter(x=xs or [None], y=ys or [None], mode="lines", fill="toself", fillcolor=farbe, line=dict(color=C.COLOR_RAND, width=1),
                                 hoverinfo="skip", showlegend=False))
    mitten = [_mitte(x, n) for x in zuege[:k]]
    spuren.append(go.Scatter(x=[m[0] for m in mitten] or [None], y=[m[1] for m in mitten] or [None], mode="text",
                             text=[str(i + 1) for i in range(k)] or [""], textfont=dict(color="#ffffff", size=13), hoverinfo="skip", showlegend=False))
    return spuren


def figur_partie(zuege: list, n: int = C.N_BRETT, start: int = 0, hoehe: int = 330):
    """Partie zum Durchklicken: ein Regler unter dem Brett wählt die Zahl der gespielten Züge (läuft im Browser, ohne neuen Lauf)."""
    start = max(0, min(start, len(zuege)))
    fig = go.Figure(data=_brett_spuren(zuege, start, n))
    fig.frames = [go.Frame(name=str(k), data=_brett_spuren(zuege, k, n), traces=[0, 1, 2, 3]) for k in range(len(zuege) + 1)]
    _raender(fig, n)
    _achsen(fig, n, hoehe)
    fig.update_layout(
        margin=dict(l=4, r=4, t=4, b=50),
        sliders=[dict(active=start, currentvalue=dict(prefix="Züge gespielt: "), pad=dict(t=4),
                      steps=[dict(method="animate", label=str(k), args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for k in range(len(zuege) + 1)])],
    )
    return fig


def figur_kurve(sims: int, hoehe: int = 360):
    """Punkte von AlphaZero gegen MuZero über die Zahl der Trainingspartien: Mittel der vier Paarungen als Linie, die vier Werte als Punkte."""
    fig = go.Figure()
    je = [D.paarungen(m, sims) for m in C.MARKEN]
    fig.add_trace(go.Scatter(x=list(C.MARKEN), y=[sum(p) / len(p) for p in je], mode="lines+markers", name="Mittel der vier Paarungen", line=dict(color=C.COLOR_AZ, width=4)))
    fig.add_trace(go.Scatter(x=[m for m, p in zip(C.MARKEN, je) for _ in p], y=[v for p in je for v in p], mode="markers", name="einzelne Paarung",
                             marker=dict(color=C.COLOR_AZ, size=7, symbol="circle-open"), hovertemplate="%{y:.1f} %<extra></extra>"))
    fig.add_hline(y=50, line=dict(color="gray", dash="dot"))
    _partien_achse(fig)
    fig.update_yaxes(title="Punkte AlphaZero gegen MuZero in %", range=[0, 105], fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15, x=0))
    return fig


def figur_uct(gegner: str, hoehe: int = 340):
    """Beide Verfahren gegen die Baumsuche ohne Netz über die Zahl der Trainingspartien (je Zufalls-Seed eine Linie)."""
    fig = go.Figure()
    for v in C.VERFAHREN:
        for i, seed in enumerate(C.SEEDS):
            ys = [D.gegen_uct(v, seed, m, gegner)["punkte"] for m in C.MARKEN]
            fig.add_trace(go.Scatter(x=list(C.MARKEN), y=ys, mode="lines+markers", name=f"{C.NAMEN[v]}, Seed {seed}",
                                     line=dict(color=C.COLOR_VERFAHREN[v], width=3, dash="solid" if i == 0 else "dash")))
    fig.add_hline(y=50, line=dict(color="gray", dash="dot"))
    _partien_achse(fig)
    fig.update_yaxes(title="Punkte gegen die Suche ohne Netz in %", range=[0, 105], fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.18, x=0))
    return fig


def _partien_achse(fig):
    fig.update_xaxes(title="Partien gegen sich selbst im Training", tickvals=list(C.MARKEN), ticktext=[D.ganz(m) for m in C.MARKEN], fixedrange=True)
