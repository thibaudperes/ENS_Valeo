"""Lecture des fichiers du challenge (notebook, sections 1 et 8)."""

from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[2]
RAW = RACINE / "data" / "raw"
CACHE = RACINE / "data" / "cache"
TRAIN_CSV = "Y_train_eVW9jym.csv"
EXEMPLE_CSV = "Y_random_nKwalR1.csv"  # le fichier d'exemple de soumission (étiquettes au hasard)

CLASSES = [
    "GOOD",
    "Boucle plate",
    "Lift-off blanc",
    "Lift-off noir",
    "Missing",
    "Short circuit MOS",
    "Drift",
]
nom_vers_id = {nom: i for i, nom in enumerate(CLASSES)}
COMPOSANTS = ["Die01", "Die02", "Die03", "Die04"]


def lire_train(raw: Path = RAW) -> pd.DataFrame:
    """Les images d'entraînement, avec y = numéro de la classe (0 à 5)."""
    df = pd.read_csv(Path(raw) / TRAIN_CSV, index_col=0)
    df["y"] = df["Label"].map(nom_vers_id)
    if df["y"].isna().any():
        raise ValueError(f"classes inconnues : {sorted(df.loc[df['y'].isna(), 'Label'].unique())}")
    df["y"] = df["y"].astype(int)
    return df


def lire_test(raw: Path = RAW) -> pd.DataFrame:
    """Les images de test, dans l'ordre du fichier d'exemple (sa colonne Label est au hasard)."""
    return pd.read_csv(Path(raw) / EXEMPLE_CSV, index_col=0)
