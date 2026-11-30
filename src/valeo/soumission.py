"""Écrire la soumission au format du fichier d'exemple : mêmes lignes, Label entier de 0 à 6."""

from pathlib import Path

import numpy as np
import pandas as pd

from valeo.donnees import EXEMPLE_CSV, RAW


def verifier(soumission: pd.DataFrame, exemple: pd.DataFrame) -> None:
    """Erreur si la soumission diffère de l'exemple autrement que par ses étiquettes."""
    if list(soumission.columns) != list(exemple.columns):
        raise ValueError(f"colonnes différentes : {list(soumission.columns)}")
    if not soumission.index.equals(exemple.index):
        raise ValueError("lignes différentes de l'exemple")
    for colonne in ("filename", "window", "lib"):
        if not soumission[colonne].equals(exemple[colonne]):
            raise ValueError(f"colonne {colonne} différente de l'exemple")
    if not pd.api.types.is_integer_dtype(soumission["Label"]):
        raise ValueError(f"Label doit être un entier, pas {soumission['Label'].dtype}")
    if not soumission["Label"].between(0, 6).all():
        raise ValueError("Label doit être entre 0 et 6")


def ecrire(dec: np.ndarray, chemin: Path, raw: Path = RAW) -> pd.DataFrame:
    """Le fichier d'exemple, avec nos réponses dans Label ; vérifié avant et après écriture."""
    exemple = pd.read_csv(Path(raw) / EXEMPLE_CSV, index_col=0)
    soumission = exemple.assign(Label=np.asarray(dec, dtype=int))
    verifier(soumission, exemple)
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    soumission.to_csv(chemin)
    verifier(pd.read_csv(chemin, index_col=0), exemple)  # relu tel qu'écrit
    return soumission
