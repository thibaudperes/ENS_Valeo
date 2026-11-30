import numpy as np
import pytest

from valeo.derive import alarmes, calculer_seuils, distances_knn
from valeo.donnees import COMPOSANTS


def nuage(rng, n, centre):
    return centre + 0.01 * rng.normal(size=(n, 8))


def test_une_image_deja_connue_est_a_distance_nulle():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8))
    libs = np.repeat(COMPOSANTS, 10)
    d = distances_knn(X, libs, X, libs, k=1)
    assert np.allclose(d, 0, atol=1e-9)


def test_on_ne_compare_qu_aux_images_du_meme_composant():
    rng = np.random.default_rng(0)
    centres = {lib: rng.normal(size=8) for lib in COMPOSANTS}
    X_ref = np.vstack([nuage(rng, 20, centres[lib]) for lib in COMPOSANTS])
    libs_ref = np.repeat(COMPOSANTS, 20)
    # une image qui ressemble à Die02, mais déclarée Die01 : loin des images Die01
    requete = nuage(rng, 1, centres["Die02"])
    proche = distances_knn(X_ref, libs_ref, requete, ["Die02"])
    loin = distances_knn(X_ref, libs_ref, requete, ["Die01"])
    assert loin[0] > 10 * proche[0]


def test_composant_inconnu_refuse():
    X = np.zeros((10, 8)) + 1
    libs = np.repeat(COMPOSANTS, [4, 2, 2, 2])
    with pytest.raises(ValueError, match="Die05"):
        distances_knn(X, libs, X[:1], ["Die05"], k=1)


def test_seuil_par_composant_et_alarmes():
    rng = np.random.default_rng(0)
    libs = np.repeat(COMPOSANTS, 1000)
    distances = rng.random(4000) + np.repeat([0, 1, 2, 3], 1000)  # chaque composant son échelle
    seuils = calculer_seuils(distances, libs)
    assert seuils["Die01"] < seuils["Die02"] < seuils["Die03"] < seuils["Die04"]
    alarme = alarmes(distances, libs, seuils)
    for lib in COMPOSANTS:  # 0,5 % des images connues de chaque composant dépassent leur seuil
        assert alarme[libs == lib].mean() == 0.005
