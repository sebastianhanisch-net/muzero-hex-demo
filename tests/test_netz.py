"""numpy-Netze gegen die gespeicherten PyTorch-Ausgaben (tools/mzh_referenz.py). Toleranz statt Bitgleichheit, weil BLAS die Summen anders ordnet."""

from pathlib import Path

import numpy as np
import pytest

import mzh_constants as C
import mzh_daten as D
import mzh_netz

REF = np.load(Path(__file__).resolve().parent / "referenz_netz.npz")
ENDEN = [C.MARKEN[0], C.MARKEN[-1]]


@pytest.mark.parametrize("seed", C.SEEDS)
@pytest.mark.parametrize("marke", ENDEN)
def test_alphazero_numpy_gleich_pytorch(seed, marke):
    logit, v = mzh_netz.Netz(D.gewichte("az", seed, marke))(REF["me"], REF["op"])
    assert np.abs(logit - REF[f"az_logit_{seed}_{marke}"]).max() < 2e-3
    assert np.abs(v - REF[f"az_v_{seed}_{marke}"]).max() < 1e-3


@pytest.mark.parametrize("seed", C.SEEDS)
@pytest.mark.parametrize("marke", ENDEN)
def test_modell_numpy_gleich_pytorch_auch_nach_gedachten_zuegen(seed, marke):
    netz = mzh_netz.ModellNetz(D.gewichte("mz", seed, marke))
    s = netz.darstellung(REF["me"], REF["op"])
    for k in range(1, 4):
        s = netz.dynamik(s, REF["zuege"][:, k - 1])
        if k in (1, 3):
            logit, v, ende = netz.vorhersage(s)
            assert np.abs(logit - REF[f"mz_logit_{seed}_{marke}_{k}"]).max() < 5e-3
            assert np.abs(v - REF[f"mz_v_{seed}_{marke}_{k}"]).max() < 5e-3
            assert np.abs(ende - REF[f"mz_e_{seed}_{marke}_{k}"]).max() < 2e-2


@pytest.mark.parametrize("seed", C.SEEDS)
def test_alle_gewichtsdateien_passen_zum_brett(seed):
    for marke in C.MARKEN:
        assert mzh_netz.Netz(D.gewichte("az", seed, marke)).n == C.N_BRETT
        assert mzh_netz.ModellNetz(D.gewichte("mz", seed, marke)).n == C.N_BRETT
