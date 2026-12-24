"""PyTorch-Ausgaben der gespeicherten Netze für den Vergleich in tests/test_netz.py (ohne torch in der CI).

    python tools/mzh_referenz.py        # schreibt tests/referenz_netz.npz

Die Gewichte kommen aus den float16-Dateien, also genau die, mit denen die Demo rechnet. 30 Stellungen; beim MuZero-Modell zusätzlich nach 1 und 3 gedachten Zügen."""

import sys
from pathlib import Path

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))
sys.path.insert(0, str(ORDNER / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mzh_brett  # noqa: E402
import mzh_constants as C  # noqa: E402
import mzh_netz  # noqa: E402
import mzh_rng  # noqa: E402
import mzh_train as T  # noqa: E402


def stellungen():
    br = mzh_brett.Brett(C.N_BRETT)
    zuege = []
    for steine in (3, 6, 9):
        zuege += mzh_brett.eroeffnungen(br, 10, steine, 77 + steine, mzh_rng.STROM_EROEFFNUNG_PRUEFUNG)
    return br, br.stellungen(zuege)


def lade_torch(klasse, verfahren, seed, marke):
    d = mzh_netz.lade(ORDNER / "gewichte" / f"mzh_{verfahren}_s{seed}_p{marke}.npz")
    netz = klasse(C.N_BRETT, T.Folge(1, mzh_rng.STROM_GEWICHTE))
    netz.load_state_dict({k: torch.from_numpy(v) for k, v in d.items() if k != "meta"}, strict=False)
    return netz.eval()


def main():
    br, (me, op) = stellungen()
    zuege = np.arange(3 * len(me)).reshape(len(me), 3) * 7 % br.N
    aus = {"me": me, "op": op, "zuege": zuege}
    for seed in C.SEEDS:
        for marke in (C.MARKEN[0], C.MARKEN[-1]):
            az = lade_torch(T.Netz, "az", seed, marke)
            mz = lade_torch(T.MuZeroNetz, "mz", seed, marke)
            with torch.inference_mode():
                logit, v = az(*[torch.from_numpy(br.bits_aus(x)) for x in (me, op)])
                aus[f"az_logit_{seed}_{marke}"], aus[f"az_v_{seed}_{marke}"] = logit.numpy().astype(np.float32), v.numpy().astype(np.float32)
                s = mz.darstellung(*[torch.from_numpy(br.bits_aus(x)) for x in (me, op)])
                for k in range(1, 4):
                    s = mz.dynamik(s, torch.from_numpy(zuege[:, k - 1]))
                    if k in (1, 3):
                        logit, v, e = mz.vorhersage(s)
                        for name, wert in (("logit", logit), ("v", v), ("e", e)):
                            aus[f"mz_{name}_{seed}_{marke}_{k}"] = wert.numpy().astype(np.float32)
    np.savez_compressed(ORDNER / "tests" / "referenz_netz.npz", **aus)
    print("geschrieben:", len(me), "Stellungen")


if __name__ == "__main__":
    main()
