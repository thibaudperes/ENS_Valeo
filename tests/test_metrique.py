import numpy as np
import pytest

from valeo.metrique import C6, DRIFT, GOOD, MISSING, C, penalite_moyenne, score


def test_cases_de_la_matrice():
    assert C.shape == (7, 7) and np.diag(C).sum() == 0
    assert C[GOOD].tolist() == [0, 100, 100, 100, 100, 100, 10000]
    assert C[5].tolist() == [10000, 1, 1, 1, 1, 0, 1000]
    assert C[DRIFT].tolist() == [10000, 1000, 1000, 1000, 1000, 1000, 0]
    assert C6.shape == (6, 6)


def test_penalite_moyenne_sur_trois_images():
    # Missing → Missing (0), GOOD → Missing (100), Lift-off blanc → GOOD (10 000)
    assert penalite_moyenne([4, 0, 2], [4, 4, 0]) == pytest.approx(10100 / 3)


def test_prediction_parfaite_et_constantes():
    y = np.array([0, 4, 4, 4, 1])
    assert score(y, y) == 1
    # toujours Missing : une GOOD (100) et un défaut (1) mal classés, jamais 10 000
    assert penalite_moyenne(y, np.full(5, MISSING)) == pytest.approx(101 / 5)
    # toujours GOOD : chaque défaut coûte 10 000
    assert penalite_moyenne(y, np.full(5, GOOD)) == pytest.approx(4 * 10000 / 5)
