"""La métrique du challenge : une matrice de coûts 7 × 7.

Ligne = vraie classe, colonne = classe prédite, dans l'ordre de donnees.CLASSES.
"""

import numpy as np

GOOD, MISSING, DRIFT = 0, 4, 6


def matrice_couts() -> np.ndarray:
    """Les pénalités du classement (celles du notebook fourni par Valeo)."""
    C = np.zeros((7, 7))
    for i in range(1, 6):
        for j in range(1, 6):
            if i != j:
                C[i, j] = 1  # défaut → autre défaut
    C[0, 1:6] = 100  # GOOD   → défaut
    C[1:6, 0] = 10000  # défaut → GOOD
    C[6, 0] = 10000  # Drift  → GOOD
    C[6, 1:6] = 1000  # Drift  → défaut
    C[0, 6] = 10000  # GOOD   → Drift (la matrice du notebook fourni, celle du classement)
    C[1:6, 6] = 1000  # défaut → Drift
    return C


C = matrice_couts()
C6 = C[:6, :6]  # sans la ligne ni la colonne Drift


def penalite_moyenne(y_vrai, y_pred) -> float:
    """La pénalité de chaque image (une case de C par paire), puis la moyenne."""
    return float(C[np.asarray(y_vrai), np.asarray(y_pred)].mean())


def score(y_vrai, y_pred) -> float:
    """Le score du challenge : 1 − pénalité moyenne / 10 000."""
    return 1 - penalite_moyenne(y_vrai, y_pred) / 10000
