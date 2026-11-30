"""Régression logistique, réponse la moins chère et règle finale (jamais GOOD)."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from valeo.metrique import C6, C

# Part estimée de Drift parmi les images que le détecteur laisse passer :
# environ 13 % de Drift dans le test, dont le détecteur rate environ 4 sur 10.
# Dès que cette part dépasse environ 1,1 %, répondre GOOD n'est jamais le moins cher.
Q_DRIFT = 0.05


def nouveau_modele():
    """StandardScaler puis régression logistique, sur les vecteurs DINOv2."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def decouper(X, y):
    """80 % entraînement / 20 % validation, même proportion de chaque classe des deux côtés."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def cout_minimum(probas: np.ndarray) -> np.ndarray:
    """La réponse la moins chère en moyenne, parmi les 6 classes connues : probas @ C6 → argmin."""
    return (probas @ C6).argmin(axis=1)


def jamais_good(probas: np.ndarray, q: float = Q_DRIFT) -> np.ndarray:
    """La règle finale : coût minimum sur la matrice 7 × 7, avec une part q de Drift invisible.

    Avec q au-dessus d'environ 1,1 %, GOOD coûte toujours plus cher qu'un défaut.
    """
    probas7 = np.hstack([probas * (1 - q), np.full((len(probas), 1), q)])  # (n, 7)
    return (probas7 @ C).argmin(axis=1)
