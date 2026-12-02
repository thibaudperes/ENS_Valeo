"""Mes fonctions du notebook, dans le même ordre : matrice de coûts, alignement, décisions, kNN."""

import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors

# 2. La matrice de coûts : ligne = vraie classe, colonne = classe prédite
CLASSES = ["GOOD", "Boucle plate", "Lift-off blanc", "Lift-off noir",
           "Missing", "Short circuit MOS", "Drift"]

C = np.zeros((7, 7))

for i in range(1, 6):
    for j in range(1, 6):
        if i != j:
            C[i, j] = 1

C[0, 1:6] = 100
C[1:6, 0] = 10000
C[6, 0] = 10000
C[6, 1:6] = 1000
C[0, 6] = 10000
C[1:6, 6] = 1000


def penalite_moyenne(y_vrai, y_pred):
    """Une case de C par image, puis la moyenne."""
    return C[y_vrai, y_pred].mean()


def score(y_vrai, y_pred):
    """Le score du challenge."""
    return 1 - penalite_moyenne(y_vrai, y_pred) / 10000


# 3. L'alignement : angle et boîte de découpe de chaque composant (notebook fourni par Valeo)
REGLAGES = {
    "Die01": (55,  (340, 120, 500, 680)),
    "Die02": (-44, (480, 210, 640, 930)),
    "Die03": (134, (460, 200, 620, 920)),
    "Die04": (35,  (310, 130, 470, 690)),
}

TAILLE_NORMALE = {"Die01": (540, 630), "Die02": (720, 840),
                  "Die03": (720, 840), "Die04": (540, 630)}
ECHELLE = 0.54
FOND = 239


def remettre_a_l_echelle(img, lib):
    """Une image géante, réduite de 0,54 et centrée sur un fond gris de taille normale."""
    base = TAILLE_NORMALE[lib]
    l, h = round(img.width * ECHELLE), round(img.height * ECHELLE)
    petite = img.resize((l, h), Image.Resampling.BILINEAR)
    toile = Image.new(img.mode, base, FOND)
    toile.paste(petite, ((base[0] - l) // 2, (base[1] - h) // 2))
    return toile


def aligner(img, lib):
    """Une bande verticale, fils dans le même sens, quel que soit le composant."""
    angle, boite = REGLAGES[lib]
    if img.size != TAILLE_NORMALE[lib]:
        img = remettre_a_l_echelle(img, lib)
    return img.rotate(angle, expand=True).crop(boite)


# 6. La réponse la moins chère, parmi les 6 classes connues
C6 = C[:6, :6]


def cout_minimum(probas):
    """Le coût moyen de chaque réponse, puis la moins chère."""
    couts = probas @ C6
    decision = couts.argmin(axis=1)
    return decision


# 7. Le détecteur de Drift
def distances_knn(Xtrain, libs_train, Xtest, libs_test):
    """Distance moyenne de chaque image à ses 5 plus proches voisines du même composant."""
    distances = np.zeros(len(Xtest))

    for lib in ["Die01", "Die02", "Die03", "Die04"]:
        knn = NearestNeighbors(n_neighbors=5, metric="cosine")
        knn.fit(Xtrain[libs_train == lib])
        masque = libs_test == lib
        d, _ = knn.kneighbors(Xtest[masque])
        distances[masque] = d.mean(axis=1)
    return distances


def calculer_seuils(distances, libs_test):
    """Pour chaque composant, la distance que seules 0,5 % des images connues dépassent."""
    seuils = {}
    for lib in ["Die01", "Die02", "Die03", "Die04"]:
        seuils[lib] = np.quantile(distances[libs_test == lib], 0.995)
    return seuils


def alarmes(distances, libs_test, seuils):
    """True si l'image est plus loin que le seuil de son composant : Drift."""
    alarme = distances > np.array([seuils[l] for l in libs_test]) ## je compare deux tableaux numpy : ça donne un tableau de True et False
    return alarme


# 8. La règle finale : une part q de Drift caché, et la matrice 7 × 7
def regle_finale(probas, q):
    """Le coût minimum avec la matrice 7 × 7 : la réponse n'est plus jamais GOOD."""
    probas7 = np.hstack([probas * (1 - q), np.full((len(probas), 1), q)])
    finale = (probas7 @ C).argmin(axis=1)
    return finale


# 10. La soumission
def soumission(df_test, probas_t, drift, q):
    """Le fichier d'exemple avec mes réponses : règle finale, puis Drift si le détecteur sonne."""
    dec = (np.hstack([probas_t * (1 - q), np.full((len(probas_t), 1), q)]) @ C).argmin(axis=1)
    dec[drift] = 6

    df_test["Label"] = dec
    return df_test
