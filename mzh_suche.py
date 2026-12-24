"""Baumsuche mit Netz (PUCT) über viele Partien im Gleichschritt. Für eine einzelne Stellung (Demo) ist B = 1.

`bewerte(me, op) -> (logits [k, N], v [k])` liefert je Stellung die Zugbewertung des Netzes und den geschätzten Ausgang in [−1, 1] aus Sicht des Spielers am Zug.
Die schlichte Fassung derselben Suche (eine Stellung, Objekte statt Felder) steht zur Gegenprobe in `tests/`."""

import numpy as np

C_PUCT = 1.5        # Gewicht der Erkundung
FPU = 0.2           # Startwert unbesuchter Züge: Bewertung des Knotens minus FPU


def softmax_maske(logit, frei):
    """Softmax über die freien Felder; belegte Felder bekommen Wahrscheinlichkeit 0."""
    x = np.where(frei, logit.astype(np.float32), np.float32(-1e9))
    x -= x.max(1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(1, keepdims=True)
    return x


def bester_zug(N, W):
    """Meiste Besuche; Gleichstand nach mittlerem Wert."""
    return (N + 1e-6 * np.clip(W / np.maximum(N, 1), -1, 1) * (N > 0)).argmax(1)


class Suche:
    """PUCT für B Partien im Gleichschritt."""

    def __init__(self, brett, c=C_PUCT, fpu=FPU):
        self.br, self.c, self.fpu = brett, c, fpu

    def lauf(self, me, op, sims, bewerte, rauschen=None, eps=0.25):
        """me, op: uint64 [B]. Rückgabe (Besuche [B, N], Summe der Werte [B, N], Bewertung der Wurzel [B])."""
        br, A, B = self.br, self.br.N, len(me)
        M = sims + 1
        N = np.zeros((B * M, A), np.float32)          # Besuche je Knoten und Zug
        Q = np.full((B * M, A), -1e9, np.float32)     # mittlerer Wert; unbesucht: Knotenwert - fpu; belegt: -1e9
        P = np.zeros((B * M, A), np.float32)
        S = np.zeros(B * M, np.float32)               # Summe der Besuche
        V = np.zeros(B * M, np.float32)
        kind = np.full(B * M * A, -1, np.int64)
        kme = np.zeros(B * M, np.uint64)
        kop = np.zeros(B * M, np.uint64)
        ende = np.zeros(B * M, bool)
        wurzel = np.arange(B) * M
        kme[wurzel], kop[wurzel] = me, op
        frei = br.frei(me, op)
        logit, v = bewerte(me, op)
        p = softmax_maske(logit, frei)
        if rauschen is not None:                      # Dirichlet(0,5) an der Wurzel (nur beim Training): Gamma(0,5) = Z²/2
            g = (0.5 * rauschen((B, A)) ** 2 * frei).astype(np.float32)
            g /= g.sum(1, keepdims=True)
            p = (1 - eps) * p + eps * g
        P[wurzel] = p
        V[wurzel] = v
        Q[wurzel] = np.where(frei, (V[wurzel] - self.fpu)[:, None], np.float32(-1e9))
        maxt = A + 1
        pfad = np.zeros((B, maxt), np.int64)          # flacher Kantenindex je Tiefe
        alle = np.arange(B)
        c = np.float32(self.c)
        for s in range(1, sims + 1):
            akt = alle
            knoten = wurzel.copy()
            tiefe = np.zeros(B, np.int64)
            blatt = np.zeros(B, np.int64)
            neu_spiel, neu_kante, neu_eltern, neu_zug = [], [], [], []
            t = 0
            while len(akt):                           # Abstieg, alle Partien gleichzeitig
                k = knoten[akt]
                u = P.take(k, axis=0)
                u /= 1 + N.take(k, axis=0)
                u *= (c * np.sqrt(S.take(k) + 1))[:, None]
                u += Q.take(k, axis=0)
                a = u.argmax(1)
                kante = k * A + a
                pfad[akt, t] = kante
                tiefe[akt] = t + 1
                ch = kind.take(kante)
                neu = ch < 0
                if neu.any():
                    neu_spiel.append(akt[neu])
                    neu_kante.append(kante[neu])
                    neu_eltern.append(k[neu])
                    neu_zug.append(a[neu])
                fertig = ~neu & ende.take(ch)         # ch = -1 trifft das letzte Element, wird durch ~neu ausgeblendet
                if fertig.any():
                    blatt[akt[fertig]] = ch[fertig]
                weiter = ~neu & ~fertig
                akt = akt[weiter]
                knoten[akt] = ch[weiter]
                t += 1
            if neu_spiel:                             # neue Knoten anlegen und in einem Stapel bewerten
                g = np.concatenate(neu_spiel)
                e = np.concatenate(neu_eltern)
                a = np.concatenate(neu_zug)
                m2, o2, sieg = br.zug(kme[e], kop[e], a)
                neue = g * M + s
                kind[np.concatenate(neu_kante)] = neue
                blatt[g] = neue
                kme[neue], kop[neue], ende[neue] = m2, o2, sieg
                V[neue[sieg]] = -1.0                  # der Spieler am Zug hat verloren
                off = ~sieg
                if off.any():
                    no = neue[off]
                    f = br.frei(m2[off], o2[off])
                    logit, v = bewerte(m2[off], o2[off])
                    P[no] = softmax_maske(logit, f)
                    V[no] = v
                    Q[no] = np.where(f, (V[no] - self.fpu)[:, None], np.float32(-1e9))
            wert = V.take(blatt)                      # zurück nach oben, Vorzeichen wechselt je Zug
            gi, di = np.nonzero(np.arange(maxt)[None, :] < tiefe[:, None])
            kante = pfad[gi, di]
            v = np.where((tiefe[gi] - di) % 2 == 1, -wert[gi], wert[gi])
            nf, qf = N.reshape(-1), Q.reshape(-1)
            n0 = nf.take(kante)
            q0 = qf.take(kante)
            qf[kante] = np.where(n0 > 0, q0 + (v - q0) / (n0 + 1), v)
            nf[kante] = n0 + 1
            S[kante // A] += 1
        nw = N[wurzel]
        return nw, np.where(nw > 0, Q[wurzel] * nw, 0), V[wurzel]


class SucheModell:
    """PUCT im gedachten Zustand (MuZero). Regelwissen nur an der Wurzel (belegte Felder ausgeblendet); tiefer im Baum gibt es weder Zugregeln noch Partieende,
    die Bewertung trägt den Ausgang. `modell` braucht darstellung, dynamik und vorhersage (mzh_netz.ModellNetz)."""

    def __init__(self, brett, c=C_PUCT, fpu=FPU):
        self.br, self.c, self.fpu = brett, c, fpu

    # Ablage der gedachten Zustände nach Knotennummer (das Training überschreibt diese drei, um auf der Grafikkarte zu bleiben)
    def neuer_speicher(self, anzahl, muster):
        return np.zeros((anzahl,) + muster.shape[1:], np.float32)

    def setze(self, speicher, idx, werte):
        speicher[idx] = werte

    def hole(self, speicher, idx):
        return speicher[idx]

    def lauf(self, me, op, sims, modell, rauschen=None, eps=0.25):
        """me, op: uint64 [B]. Rückgabe (Besuche [B, N], Summe der Werte [B, N], Bewertung der Wurzel [B])."""
        br, A, B = self.br, self.br.N, len(me)
        M = sims + 1
        N = np.zeros((B * M, A), np.float32)
        Q = np.zeros((B * M, A), np.float32)
        P = np.zeros((B * M, A), np.float32)
        S = np.zeros(B * M, np.float32)
        V = np.zeros(B * M, np.float32)
        kind = np.full(B * M * A, -1, np.int64)
        wurzel = np.arange(B) * M
        frei = br.frei(me, op)                            # Regelwissen nur hier
        zustand = modell.darstellung(me, op)
        speicher = self.neuer_speicher(B * M, zustand)
        self.setze(speicher, wurzel, zustand)
        logit, v, _ = modell.vorhersage(zustand)
        p = softmax_maske(logit, frei)
        if rauschen is not None:
            g = (0.5 * rauschen((B, A)) ** 2 * frei).astype(np.float32)
            g /= g.sum(1, keepdims=True)
            p = (1 - eps) * p + eps * g
        P[wurzel] = p
        V[wurzel] = v
        Q[wurzel] = np.where(frei, (V[wurzel] - self.fpu)[:, None], np.float32(-1e9))
        pfad = np.zeros((B, sims + 1), np.int64)
        alle = np.arange(B)
        c = np.float32(self.c)
        alles_frei = np.ones((B, A), bool)
        for s in range(1, sims + 1):
            akt = alle
            knoten = wurzel.copy()
            tiefe = np.zeros(B, np.int64)
            blatt = np.zeros(B, np.int64)
            neu_spiel, neu_kante, neu_eltern, neu_zug = [], [], [], []
            t = 0
            while len(akt):                               # Abstieg, bis jede Partie einen neuen Knoten erreicht
                k = knoten[akt]
                u = P.take(k, axis=0)
                u /= 1 + N.take(k, axis=0)
                u *= (c * np.sqrt(S.take(k) + 1))[:, None]
                u += Q.take(k, axis=0)
                a = u.argmax(1)
                kante = k * A + a
                pfad[akt, t] = kante
                tiefe[akt] = t + 1
                ch = kind.take(kante)
                neu = ch < 0
                if neu.any():
                    neu_spiel.append(akt[neu])
                    neu_kante.append(kante[neu])
                    neu_eltern.append(k[neu])
                    neu_zug.append(a[neu])
                akt = akt[~neu]
                knoten[akt] = ch[~neu]
                t += 1
            g = np.concatenate(neu_spiel)
            e = np.concatenate(neu_eltern)
            a = np.concatenate(neu_zug)
            neue = g * M + s
            kind[np.concatenate(neu_kante)] = neue
            blatt[g] = neue
            zustand = modell.dynamik(self.hole(speicher, e), a)
            self.setze(speicher, neue, zustand)
            logit, v, _ = modell.vorhersage(zustand)
            P[neue] = softmax_maske(logit, alles_frei[: len(neue)])
            V[neue] = v
            Q[neue] = (V[neue] - np.float32(self.fpu))[:, None]
            wert = V.take(blatt)                          # zurück nach oben, Vorzeichen wechselt je Zug
            gi, di = np.nonzero(np.arange(sims + 1)[None, :] < tiefe[:, None])
            kante = pfad[gi, di]
            v = np.where((tiefe[gi] - di) % 2 == 1, -wert[gi], wert[gi])
            nf, qf = N.reshape(-1), Q.reshape(-1)
            n0 = nf.take(kante)
            q0 = qf.take(kante)
            qf[kante] = np.where(n0 > 0, q0 + (v - q0) / (n0 + 1), v)
            nf[kante] = n0 + 1
            S[kante // A] += 1
        nw = N[wurzel]
        return nw, np.where(nw > 0, Q[wurzel] * nw, 0), V[wurzel]
