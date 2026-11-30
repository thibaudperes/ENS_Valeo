import numpy as np

from valeo.classifieur import cout_minimum, decouper, jamais_good
from valeo.metrique import DRIFT, GOOD, MISSING


def probas(**valeurs):
    """Une ligne de 6 probabilités : GOOD, Boucle, LO blanc, LO noir, Missing, MOS."""
    ordre = ["good", "boucle", "blanc", "noir", "missing", "mos"]
    return np.array([[valeurs.get(nom, 0.0) for nom in ordre]])


def test_good_60_mos_40_donne_mos():
    # la classe la plus probable serait GOOD ; la réponse la moins chère est MOS (60 contre 4 000)
    assert cout_minimum(probas(good=0.6, mos=0.4)).tolist() == [5]


def test_cout_minimum_dit_good_quand_il_est_tres_sur():
    assert cout_minimum(probas(good=0.9999, missing=0.0001)).tolist() == [GOOD]


def test_regle_finale_ne_dit_jamais_good_ni_drift():
    lignes = np.vstack([probas(good=0.9999, missing=0.0001), probas(missing=1.0), probas(mos=1.0)])
    decisions = jamais_good(lignes)
    assert GOOD not in decisions and DRIFT not in decisions
    assert decisions[1] == MISSING


def test_regle_finale_redevient_le_cout_minimum_sans_drift():
    lignes = np.vstack([probas(good=0.9999, missing=0.0001), probas(good=0.6, mos=0.4)])
    assert (jamais_good(lignes, q=0) == cout_minimum(lignes)).all()


def test_decoupage_80_20_stratifie_et_reproductible():
    y = np.array([0] * 50 + [1] * 50)
    X = np.arange(100).reshape(-1, 1)
    _, Xval1, _, yval1 = decouper(X, y)
    _, Xval2, _, _ = decouper(X, y)
    assert len(Xval1) == 20 and (yval1 == 1).sum() == 10
    assert (Xval1 == Xval2).all()
