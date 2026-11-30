"""Le détecteur de Drift : distance aux 5 plus proches voisines du même composant."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from valeo.donnees import COMPOSANTS

QUANTILE = 0.995  # seules 0,5 % des images connues dépassent le seuil


def distances_knn(X_ref, libs_ref, X_req, libs_req, k: int = 5) -> np.ndarray:
    """Distance cosinus moyenne de chaque image aux k plus proches images du même composant."""
    libs_ref, libs_req = np.asarray(libs_ref), np.asarray(libs_req)
    inconnus = set(libs_req) - set(COMPOSANTS)
    if inconnus:  # sinon leur distance resterait à 0 : jamais d'alarme
        raise ValueError(f"composants inconnus : {sorted(inconnus)}")
    distances = np.zeros(len(X_req))
    for lib in COMPOSANTS:
        masque = libs_req == lib
        if not masque.any():
            continue
        knn = NearestNeighbors(n_neighbors=k, metric="cosine")
        knn.fit(X_ref[libs_ref == lib])  # range les images connues de ce composant
        d, _ = knn.kneighbors(X_req[masque])  # (nb_images_du_composant, k)
        distances[masque] = d.mean(axis=1)
    return distances


def calculer_seuils(distances, libs, quantile: float = QUANTILE) -> dict[str, float]:
    """Pour chaque composant, la distance que seules 0,5 % des images connues dépassent."""
    libs = np.asarray(libs)
    return {lib: float(np.quantile(distances[libs == lib], quantile)) for lib in COMPOSANTS}


def alarmes(distances, libs, seuils: dict[str, float]) -> np.ndarray:
    """True = image déclarée Drift : plus loin que le seuil de son composant."""
    return np.asarray(distances) > np.array([seuils[lib] for lib in libs])
