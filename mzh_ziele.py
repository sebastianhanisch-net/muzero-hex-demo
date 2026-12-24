"""Trainingsziele: Ringpuffer der Stellungen und die Ziele der im Modell abgerollten Schritte (auch nach dem Partieende). Reines numpy, ohne torch prüfbar."""

import numpy as np


class Puffer:
    """Ringpuffer der Stellungen in Partiefolge; rest = verbleibende Züge der Partie ab dieser Stellung (>= 1)."""

    def __init__(self, groesse, A):
        self.G, self.A = groesse, A
        self.me, self.op = np.zeros(groesse, np.uint64), np.zeros(groesse, np.uint64)
        self.pi, self.z = np.zeros((groesse, A), np.float32), np.zeros(groesse, np.float32)
        self.a, self.rest = np.zeros(groesse, np.int64), np.zeros(groesse, np.int64)
        self.voll = self.zeiger = 0

    def lege(self, me, op, pi, z, a, rest):
        ziel = (self.zeiger + np.arange(len(me))) % self.G
        self.me[ziel], self.op[ziel], self.pi[ziel], self.z[ziel], self.a[ziel], self.rest[ziel] = me, op, pi, z, a, rest
        self.zeiger = (self.zeiger + len(me)) % self.G
        self.voll = min(self.G, self.voll + len(me))

    def folgen(self, j, K, zufallszug):
        """Ziele der Schritte 0..K ab den Stellungen j. zufallszug: [B, K] in [0, 1) für die Züge nach Partieende.
        Rückgabe pi [B, K+1, A], gueltig [B, K+1], z [B, K+1], ende [B, K+1], a [B, K]. Nach Partieende bleibt der Sieger derselbe (Vorzeichen wechselt je Zug)."""
        idx = (j[:, None] + np.arange(K + 1)[None, :]) % self.G
        rest = self.rest[j][:, None]
        k = np.arange(K + 1)[None, :]
        gueltig = k < rest
        z = self.z[j][:, None] * np.where(k % 2 == 0, 1.0, -1.0).astype(np.float32)
        pi = np.where(gueltig[..., None], self.pi[idx], 0).astype(np.float32)
        a = np.where(gueltig[:, :K], self.a[idx[:, :K]], np.minimum((zufallszug * self.A).astype(np.int64), self.A - 1))
        return pi, gueltig, z.astype(np.float32), (~gueltig).astype(np.float32), a
