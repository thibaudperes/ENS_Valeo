import numpy as np
import pandas as pd
from PIL import Image

from valeo.modele import (
    FOND,
    TAILLE_NORMALE,
    C,
    alarmes,
    aligner,
    calculer_seuils,
    cout_minimum,
    distances_knn,
    penalite_moyenne,
    regle_finale,
    remettre_a_l_echelle,
    score,
    soumission,
)


def test_matrice_de_couts():
    # ligne = vraie classe, colonne = classe prédite ; 0 = GOOD, 1 à 5 = défauts, 6 = Drift
    assert (np.diag(C) == 0).all()
    assert C[2, 0] == C[6, 0] == C[0, 6] == 10000  # défaut → GOOD, Drift → GOOD, GOOD → Drift
    assert C[6, 3] == C[3, 6] == 1000  # Drift → défaut, défaut → Drift
    assert C[0, 4] == 100  # GOOD → défaut
    assert C[1, 5] == 1  # défaut → autre défaut


def test_penalite_et_score():
    # Missing → Missing (0), GOOD → Missing (100), Lift-off blanc → GOOD (10 000)
    assert np.isclose(penalite_moyenne([4, 0, 2], [4, 4, 0]), 10100 / 3)
    assert score([4, 4], [4, 4]) == 1


def test_aligner_donne_une_bande_verticale():
    for lib, (largeur, hauteur) in [("Die01", (160, 560)), ("Die02", (160, 720))]:
        img = Image.new("L", TAILLE_NORMALE[lib], 128)
        assert aligner(img, lib).size == (largeur, hauteur)


def test_image_geante_remise_a_l_echelle():
    geante = Image.new("L", (1170, 1365), 0)  # une image géante de Die02, toute noire
    toile = remettre_a_l_echelle(geante, "Die02")
    assert toile.size == TAILLE_NORMALE["Die02"]
    assert toile.getpixel((0, 0)) == FOND  # les bords sont remplis avec le fond gris
    assert toile.getpixel((360, 420)) == 0  # l'image réduite est au centre
    assert aligner(geante, "Die02").size == (160, 720)


def test_cout_minimum_exemple_du_readme():
    # GOOD 60 %, Short circuit MOS 40 % : répondre MOS coûte 60, répondre GOOD 4 000
    probas = np.array([[0.6, 0, 0, 0, 0, 0.4], [0.9999, 0, 0, 0, 0.0001, 0]])
    assert list(cout_minimum(probas)) == [5, 0]  # GOOD seulement si le modèle est très sûr


def test_regle_finale_jamais_good():
    probas = np.array([[0.9999, 0, 0, 0, 0.0001, 0], [0, 0, 0, 0, 1, 0]])
    assert list(regle_finale(probas, 0.05)) == [4, 4]  # même très sûr de GOOD : un défaut
    assert list(regle_finale(probas, 0)) == [0, 4]  # sans Drift caché : le coût minimum


def donnees_inventees():
    # Pour chaque composant, 50 vecteurs autour de sa propre direction
    rng = np.random.default_rng(0)
    libs = np.repeat(["Die01", "Die02", "Die03", "Die04"], 50)
    directions = {lib: rng.normal(size=8) for lib in ["Die01", "Die02", "Die03", "Die04"]}
    X = np.array([directions[lib] + 0.05 * rng.normal(size=8) for lib in libs])
    return X, libs, directions


def test_detecteur_image_lointaine():
    # Une image proche des images connues de chaque composant, puis une image très loin de Die02
    X, libs, directions = donnees_inventees()
    X_req = np.array([directions[lib] for lib in ["Die01", "Die02", "Die03", "Die04"]]
                     + [-directions["Die02"]])
    libs_req = np.array(["Die01", "Die02", "Die03", "Die04", "Die02"])
    d = distances_knn(X, libs, X_req, libs_req)
    assert d[:4].max() < 0.1 < d[4]


def test_detecteur_par_composant():
    # La même image de Die01, comparée aux images de chaque composant : proche seulement de Die01
    X, libs, directions = donnees_inventees()
    X_req = np.array([directions["Die01"]] * 4)
    d = distances_knn(X, libs, X_req, np.array(["Die01", "Die02", "Die03", "Die04"]))
    assert d[0] < d[1:].min()


def test_seuils_et_alarmes():
    # 1 000 images par composant ; Die03 et Die04 sont naturellement deux fois plus loin
    libs = np.repeat(["Die01", "Die02", "Die03", "Die04"], 1000)
    distances = np.concatenate([np.linspace(0, 1, 1000)] * 2 + [np.linspace(0, 2, 1000)] * 2)
    seuils = calculer_seuils(distances, libs)
    assert np.isclose(seuils["Die03"], 2 * seuils["Die01"])  # un seuil par composant
    assert alarmes(distances, libs, seuils).sum() == 4 * 5  # 0,5 % des images connues
    assert list(alarmes(np.array([1.5, 1.5]), np.array(["Die01", "Die03"]), seuils)) == [True, False]


def test_format_de_la_soumission(tmp_path):
    exemple = pd.DataFrame({"filename": ["a.png", "b.png", "c.png"], "window": [2003, 2005, 2003],
                            "lib": ["Die01", "Die02", "Die03"], "Label": [5, 1, 3]})
    probas_t = np.array([[0.999, 0, 0, 0, 0.001, 0], [0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]])
    drift = np.array([False, False, True])
    reponse = soumission(exemple.copy(), probas_t, drift, 0.05)
    reponse.to_csv(tmp_path / "soumission.csv")
    relue = pd.read_csv(tmp_path / "soumission.csv", index_col=0)

    assert list(relue.columns) == ["filename", "window", "lib", "Label"]
    assert relue[["filename", "window", "lib"]].equals(exemple[["filename", "window", "lib"]])
    assert relue["Label"].tolist() == [4, 2, 6]  # jamais GOOD, et Drift si le détecteur sonne
