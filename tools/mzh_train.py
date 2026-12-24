"""Training beider Netze nur aus Partien gegen sich selbst (PyTorch auf der Grafikkarte, Suche in numpy).

Aufruf (im Ordner der Demo):  python tools/mzh_train.py <az|mz> <zufalls-seed> <partien> <marke,marke,...>
Schreibt je Marke `gewichte/mzh_<az|mz>_s<seed>_p<marke>.npz` (float16) und `tools/training_<az|mz>_s<seed>.jsonl`.

EIN Ablauf für beide Verfahren, damit nur das Modell verschieden ist: Brett 5x5, 1 024 Partien im Gleichschritt, 64 Simulationen je Zug, Dirichlet-Rauschen an der Wurzel,
die ersten N/4 Züge aus den Besuchsanteilen gezogen, die Hälfte der Partien nach 2 nicht aufgezeichneten Zufallszügen, Puffer 300 000 Stellungen, 8 Lernschritte zu
512 Stellungen je Halbzug-Runde, Lernrate 2e-3, ab 65 % der Partien 5e-4, 180-Grad-Drehung als Datenvermehrung.
MuZero zusätzlich: 5 Schritte im Modell abgerollt (Verlust der Schritte 1 bis 5 gemittelt, Gradient am Dynamik-Eingang halbiert, Gradientennorm auf 10 begrenzt);
die Suche blendet belegte Felder nur an der Wurzel aus. Die Rechnung auf der Grafikkarte ist nicht bitgleich wiederholbar."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import mzh_brett  # noqa: E402
import mzh_rng  # noqa: E402
import mzh_suche  # noqa: E402
from mzh_ziele import Puffer  # noqa: E402

torch.set_num_threads(1)
GERAET = "cuda" if torch.cuda.is_available() else "cpu"
KANAELE, SCHICHTEN = 48, 7
N_BRETT, ABROLLEN = 5, 5
SIMS, PARTIEN_PARALLEL, STAPEL, PUFFER = 64, 1024, 512, 300_000
LECK = 0.1


class Folge:
    """Fortlaufende Werte eines SplitMix64-Stroms."""

    def __init__(self, seed, strom):
        self.seed, self.strom, self.z = seed, strom, 0

    def u(self, form):
        anz = int(np.prod(form))
        a = mzh_rng.uniform(self.seed, self.strom, 0, np.arange(self.z, self.z + anz, dtype=np.uint64))
        self.z += anz
        return a.reshape(form)

    def normal(self, form):
        anz = int(np.prod(form))
        a = mzh_rng.normal(self.seed, self.strom, 0, np.arange(self.z, self.z + anz, dtype=np.uint64))
        self.z += anz
        return a.reshape(form)


class Netz(nn.Module):
    def __init__(self, n, zufall, C=KANAELE, L=SCHICHTEN):
        super().__init__()
        self.n, self.C, self.L = n, C, L
        for l in range(L):
            setattr(self, f"conv{l}", nn.Conv2d(7 if l == 0 else C, C, 3, padding=1))
        self.pol = nn.Conv2d(C, 1, 1)
        self.val = nn.Conv2d(C, 4, 1)
        self.f1 = nn.Linear(4 * n * n, 64)
        self.f2 = nn.Linear(64, 1)
        maske = torch.ones(1, 1, 3, 3)
        maske[0, 0, 0, 0] = 0
        maske[0, 0, 2, 2] = 0
        self.register_buffer("maske", maske)
        rand = torch.zeros(4, n, n)
        rand[0, 0, :] = 1
        rand[1, n - 1, :] = 1
        rand[2, :, 0] = 1
        rand[3, :, n - 1] = 1
        self.register_buffer("rand", rand)
        self.register_buffer("bits", torch.arange(n * n))
        with torch.no_grad():                          # Anfangsgewichte aus SplitMix64
            for name, p in self.named_parameters():
                if name.endswith("bias"):
                    p.zero_()
                    continue
                ein = p[0].numel() * (7 / 9 if name.startswith("conv") else 1)
                skala = np.sqrt(2.0 / ein)
                if name.startswith("conv") and name != "conv0.weight":
                    skala *= 0.5
                if name.startswith("pol") or name.startswith("f2"):
                    skala *= 0.1
                p.copy_(torch.from_numpy((zufall.normal(tuple(p.shape)) * skala).astype(np.float32)))

    def forward(self, m, o):
        """m, o: [B, N] Gleitkomma (eigene / gegnerische Steine)."""
        B, n = m.shape[0], self.n
        x = torch.cat([torch.stack([m, o, 1 - m - o], 1).view(B, 3, n, n), self.rand.expand(B, 4, n, n)], 1)
        for l in range(self.L):
            conv = getattr(self, f"conv{l}")
            z = torch.relu(nn.functional.conv2d(x, conv.weight * self.maske, conv.bias, padding=1))
            x = x + z if l else z
        logit = self.pol(x).flatten(1)
        v = nn.functional.leaky_relu(self.val(x), LECK).flatten(1)          # Kopf mit Leck: mit ReLU starben Kanäle
        return logit, torch.tanh(self.f2(nn.functional.leaky_relu(self.f1(v), LECK)))[:, 0]

    def entpacke(self, me, op):
        a = torch.from_numpy(np.stack([me, op]).astype(np.int64)).to(GERAET, non_blocking=True)
        b = ((a[..., None] >> self.bits) & 1).float()
        return b[0], b[1]

    def gewichte(self):
        d = {k: (v * self.maske if k.startswith("conv") and k.endswith("weight") else v).detach().cpu().numpy()
             for k, v in self.state_dict().items() if k not in ("maske", "rand", "bits")}
        d["meta"] = np.array([self.n, self.C, self.L])
        return d

    def speichere(self, pfad):
        d = self.gewichte()
        np.savez_compressed(pfad, **{k: (v if k == "meta" else v.astype(np.float16)) for k, v in d.items()})


def bewerter(netz):
    def f(me, op):
        with torch.inference_mode():
            logit, v = netz(*netz.entpacke(me, op))
            aus = torch.cat([logit, v[:, None]], 1).cpu().numpy()
        return aus[:, :-1], aus[:, -1]
    return f


class MuZeroNetz(nn.Module):
    """Darstellung (5 Schichten), Dynamik (4), Vorhersage (2) und Köpfe; dieselbe Rechnung wie mzh_netz.ModellNetz."""

    def __init__(self, n, zufall, C=KANAELE, LH=5, LG=4, LF=2):
        super().__init__()
        self.n, self.C, self.LH, self.LG, self.LF = n, C, LH, LG, LF
        for l in range(LH):
            setattr(self, f"h{l}", nn.Conv2d(7 if l == 0 else C, C, 3, padding=1))
        for l in range(LG):
            setattr(self, f"g{l}", nn.Conv2d(C + 5 if l == 0 else C, C, 3, padding=1))
        for l in range(LF):
            setattr(self, f"f{l}", nn.Conv2d(C, C, 3, padding=1))
        self.pol = nn.Conv2d(C, 1, 1)
        self.val = nn.Conv2d(C, 4, 1)
        self.v1 = nn.Linear(4 * n * n, 64)
        self.v2 = nn.Linear(64, 1)
        self.end = nn.Conv2d(C, 4, 1)
        self.e1 = nn.Linear(4 * n * n, 64)
        self.e2 = nn.Linear(64, 1)
        maske = torch.ones(1, 1, 3, 3)
        maske[0, 0, 0, 0] = 0
        maske[0, 0, 2, 2] = 0
        self.register_buffer("maske", maske)
        rand = torch.zeros(1, 4, n, n)
        rand[0, 0, 0, :] = 1
        rand[0, 1, n - 1, :] = 1
        rand[0, 2, :, 0] = 1
        rand[0, 3, :, n - 1] = 1
        self.register_buffer("rand", rand)
        self.register_buffer("bits", torch.arange(n * n))
        with torch.no_grad():                          # Anfangsgewichte aus SplitMix64
            for name, p in self.named_parameters():
                if name.endswith("bias"):
                    p.zero_()
                    continue
                conv = p.ndim == 4 and p.shape[-1] == 3
                ein = p[0].numel() * (7 / 9 if conv else 1)
                skala = np.sqrt(2.0 / ein)
                if conv and name != "h0.weight":
                    skala *= 0.5
                if name.startswith(("pol", "v2", "e2")):
                    skala *= 0.1
                p.copy_(torch.from_numpy((zufall.normal(tuple(p.shape)) * skala).astype(np.float32)))

    def _conv(self, name, x):
        c = getattr(self, name)
        return torch.relu(nn.functional.conv2d(x, c.weight * self.maske, c.bias, padding=1))

    @staticmethod
    def _skala(x):
        return x / (x.pow(2).mean((1, 2, 3), keepdim=True).sqrt() + 1e-5)

    def darstellung(self, m, o):
        B, n = m.shape[0], self.n
        x = torch.cat([torch.stack([m, o, 1 - m - o], 1).view(B, 3, n, n), self.rand.expand(B, 4, n, n)], 1)
        x = self._conv("h0", x)
        for l in range(1, self.LH):
            x = x + self._conv(f"h{l}", x)
        return self._skala(x)

    def dynamik(self, s, a):
        B, n = s.shape[0], self.n
        ebene = nn.functional.one_hot(a, n * n).to(s.dtype).view(B, 1, n, n)
        x = s + self._conv("g0", torch.cat([s, ebene, self.rand.expand(B, 4, n, n)], 1))
        for l in range(1, self.LG):
            x = x + self._conv(f"g{l}", x)
        return self._skala(x).transpose(2, 3)            # Sicht des nächsten Spielers

    def vorhersage(self, s):
        x = s
        for l in range(self.LF):
            x = x + self._conv(f"f{l}", x)
        leck = nn.functional.leaky_relu
        logit = self.pol(x).flatten(1)
        v = torch.tanh(self.v2(leck(self.v1(leck(self.val(x), LECK).flatten(1)), LECK)))[:, 0]
        ende = self.e2(leck(self.e1(leck(self.end(x), LECK).flatten(1)), LECK))[:, 0]
        return logit, v, ende

    entpacke = Netz.entpacke

    def gewichte(self):
        d = {}
        for k, v in self.state_dict().items():
            if k in ("maske", "rand", "bits"):
                continue
            if v.ndim == 4 and v.shape[-1] == 3:
                v = v * self.maske
            d[k] = v.detach().cpu().numpy()
        d["meta"] = np.array([self.n, self.C, self.LH, self.LG, self.LF])
        return d

    speichere = Netz.speichere


class GeraeteModell:
    """MuZeroNetz als Modell für die Suche; die gedachten Zustände bleiben auf der Grafikkarte (nur Training)."""

    def __init__(self, netz):
        self.netz = netz

    def darstellung(self, me, op):
        with torch.inference_mode():
            return self.netz.darstellung(*self.netz.entpacke(me, op))

    def dynamik(self, s, a):
        with torch.inference_mode():
            return self.netz.dynamik(s, torch.from_numpy(a).to(GERAET))

    def vorhersage(self, s):
        with torch.inference_mode():
            logit, v, ende = self.netz.vorhersage(s)
            aus = torch.cat([logit, v[:, None], ende[:, None]], 1).cpu().numpy()
        return aus[:, :-2], aus[:, -2], aus[:, -1]


class GeraeteSuche(mzh_suche.SucheModell):
    def neuer_speicher(self, anzahl, muster):
        return torch.zeros((anzahl,) + tuple(muster.shape[1:]), device=GERAET)

    def setze(self, speicher, idx, werte):
        speicher.index_copy_(0, torch.from_numpy(idx).to(GERAET), werte)

    def hole(self, speicher, idx):
        return speicher.index_select(0, torch.from_numpy(idx).to(GERAET))


def lauf(verfahren, seed, ziel_partien, marken, ausgabe=None):
    n = N_BRETT
    br = mzh_brett.Brett(n)
    A = br.N
    istmz = verfahren == "mz"
    # getrennte Startwerte je Verfahren: Zufalls-Seed und Verfahren bestimmen die Ströme
    basis = seed + (100 if istmz else 0)
    netz = (MuZeroNetz if istmz else Netz)(n, Folge(basis, mzh_rng.STROM_GEWICHTE)).to(GERAET)
    opt = torch.optim.AdamW(netz.parameters(), lr=2e-3, weight_decay=1e-4, fused=(GERAET == "cuda"))
    if istmz:
        suche, modell = GeraeteSuche(br), GeraeteModell(netz)
    else:
        suche, modell = mzh_suche.Suche(br), bewerter(netz)
    z_rausch, z_zug = Folge(basis, mzh_rng.STROM_RAUSCHEN), Folge(basis, mzh_rng.STROM_ZUGWAHL)
    z_start, z_stapel = Folge(basis, mzh_rng.STROM_TRAINING_START), Folge(basis, mzh_rng.STROM_STAPEL)
    B, K = PARTIEN_PARALLEL, ABROLLEN
    puffer = Puffer(PUFFER, A)
    temp_zuege = max(4, A // 4)
    me, op = np.zeros(B, np.uint64), np.zeros(B, np.uint64)
    h_me, h_op = np.zeros((B, A), np.uint64), np.zeros((B, A), np.uint64)
    h_pi = np.zeros((B, A, A), np.float32)
    h_a = np.zeros((B, A), np.int64)
    laenge = np.zeros(B, np.int64)
    zug_nr = np.zeros(B, np.int64)

    def neustart(welche):
        me[welche], op[welche], laenge[welche], zug_nr[welche] = 0, 0, 0, 0
        w = welche[z_start.u((len(welche),)) < 0.5]
        for _ in range(2):
            if not len(w):
                break
            frei = br.frei(me[w], op[w])
            a = np.where(frei, z_start.u((len(w), A)), -1).argmax(1)
            m2, o2, _ = br.zug(me[w], op[w], a)
            me[w], op[w] = m2, o2
            zug_nr[w] += 1

    neustart(np.arange(B))
    netz.train()
    marken = sorted(set([m for m in marken if m < ziel_partien] + [ziel_partien]))
    partien = positionen = schritte = runde = 0
    s_spiel = s_lern = 0.0
    verluste = {}
    log = open(Path(ausgabe or ORDNER / "tools") / f"training_{verfahren}_s{seed}.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    while marken:
        ta = time.time()
        N, W, _ = suche.lauf(me, op, SIMS, modell, rauschen=z_rausch.normal)
        pi = N / N.sum(1, keepdims=True)
        kum = pi.cumsum(1)
        gezogen = np.minimum((kum <= (z_zug.u((B,)) * kum[:, -1])[:, None]).sum(1), A - 1)
        a = np.where(zug_nr < temp_zuege, gezogen, mzh_suche.bester_zug(N, W))
        a = np.where(br.frei(me, op)[np.arange(B), a], a, pi.argmax(1))
        i = np.arange(B)
        h_me[i, laenge], h_op[i, laenge], h_pi[i, laenge], h_a[i, laenge] = me, op, pi, a
        laenge += 1
        zug_nr += 1
        m2, o2, sieg = br.zug(me, op, a)
        me[:], op[:] = m2, o2
        fertig = np.flatnonzero(sieg)
        if len(fertig):
            T = laenge[fertig]
            g = np.repeat(fertig, T)
            t = np.concatenate([np.arange(x) for x in T])
            rest = np.repeat(T, T) - t
            z = np.where((rest - 1) % 2 == 0, 1.0, -1.0)
            puffer.lege(h_me[g, t], h_op[g, t], h_pi[g, t], z, h_a[g, t], rest)
            partien += len(fertig)
            positionen += len(g)
            neustart(fertig)
        tb = time.time()
        s_spiel += tb - ta
        runde += 1
        if puffer.voll >= 4096:
            for g_ in opt.param_groups:
                g_["lr"] = 2e-3 if partien < 0.65 * ziel_partien else 5e-4
            summe = torch.zeros(4, device=GERAET)
            for _ in range(8):
                j = (z_stapel.u((STAPEL,)) * puffer.voll).astype(np.int64)
                dreh = z_stapel.u((STAPEL,)) < 0.5                       # 180-Grad-Drehung
                m, o = netz.entpacke(puffer.me[j], puffer.op[j])
                d = torch.from_numpy(dreh).to(GERAET)[:, None]
                m = torch.where(d, m.flip(1), m)
                o = torch.where(d, o.flip(1), o)
                if istmz:
                    pz, gueltig, zz, ende, za = puffer.folgen(j, K, z_stapel.u((STAPEL, K)))
                    pz[dreh] = pz[dreh, :, ::-1]
                    za[dreh] = A - 1 - za[dreh]
                    pz, gueltig, zz, ende, za = (torch.from_numpy(np.ascontiguousarray(x)).to(GERAET) for x in (pz, gueltig, zz, ende, za))
                    s = netz.darstellung(m, o)
                    logit, v, _ = netz.vorhersage(s)
                    logit = logit.masked_fill((m + o) > 0, -30.0)        # Regelwissen nur an der Wurzel
                    v_pi = -(pz[:, 0] * torch.log_softmax(logit, 1)).sum(1).mean()
                    v_z = ((v - zz[:, 0]) ** 2).mean()
                    r_pi = r_z = r_e = 0.0
                    for k in range(1, K + 1):
                        s = netz.dynamik(0.5 * s + 0.5 * s.detach(), za[:, k - 1])   # Gradient am Eingang halbiert
                        logit, v, e = netz.vorhersage(s)
                        r_pi = r_pi - (pz[:, k] * torch.log_softmax(logit, 1)).sum(1).mul(gueltig[:, k].float()).mean()
                        r_z = r_z + ((v - zz[:, k]) ** 2).mean()
                        r_e = r_e + nn.functional.binary_cross_entropy_with_logits(e, ende[:, k])
                    verlust = v_pi + v_z + (r_pi + r_z + r_e) / K
                    teile = torch.stack([v_pi.detach(), v_z.detach(), (r_z / K).detach(), (r_e / K).detach()])
                else:
                    pz = torch.from_numpy(puffer.pi[j]).to(GERAET)
                    pz = torch.where(d, pz.flip(1), pz)
                    zz = torch.from_numpy(puffer.z[j]).to(GERAET)
                    logit, v = netz(m, o)
                    logit = logit.masked_fill((m + o) > 0, -30.0)
                    v_pi = -(pz * torch.log_softmax(logit, 1)).sum(1).mean()
                    v_z = ((v - zz) ** 2).mean()
                    verlust = v_pi + v_z
                    teile = torch.stack([v_pi.detach(), v_z.detach(), v_z.detach() * 0, v_z.detach() * 0])
                opt.zero_grad(set_to_none=True)
                verlust.backward()
                if istmz:
                    nn.utils.clip_grad_norm_(netz.parameters(), 10.0)
                opt.step()
                summe += teile
                schritte += 1
            werte = summe.cpu().numpy() / 8
            verluste = {"verlust_politik": round(float(werte[0]), 3), "verlust_wert": round(float(werte[1]), 3)}
            if istmz:
                verluste.update({"verlust_wert_abgerollt": round(float(werte[2]), 3), "verlust_ende": round(float(werte[3]), 3)})
        s_lern += time.time() - tb
        if runde % 25 == 0:
            print(f"Runde {runde}, Partien {partien}, Spiel {s_spiel:.0f} s, Lernen {s_lern:.0f} s, {verluste}", flush=True)
        while marken and partien >= marken[0]:
            marke = marken.pop(0)
            netz.speichere(ORDNER / "gewichte" / f"mzh_{verfahren}_s{seed}_p{marke}.npz")
            e = {"verfahren": verfahren, "seed": seed, "marke": marke, "partien": partien, "positionen": positionen, "lernschritte": schritte, "runden": runde,
                 "minuten": round((time.time() - t0) / 60, 2), "sekunden_selbstspiel": round(s_spiel), "sekunden_lernen": round(s_lern), **verluste,
                 "geraet": torch.cuda.get_device_name(0) if GERAET == "cuda" else "CPU"}
            log.write(json.dumps(e) + "\n")
            log.flush()
            print(json.dumps(e), flush=True)
    log.close()
    print("FERTIG", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("verfahren", choices=["az", "mz"])
    p.add_argument("seed", type=int)
    p.add_argument("partien", type=int)
    p.add_argument("marken")
    a = p.parse_args()
    (ORDNER / "gewichte").mkdir(exist_ok=True)
    lauf(a.verfahren, a.seed, a.partien, [int(x) for x in a.marken.split(",")])
