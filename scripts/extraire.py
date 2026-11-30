"""Calcule les embeddings DINOv2 qui manquent dans data/cache/ (train, test, images floues).

Long (environ 15 minutes sur un Mac M1) : chaque fichier n'est calculé que s'il n'existe pas.
Demande le groupe extraction : uv sync --group extraction
"""

import numpy as np

from valeo.classifieur import decouper
from valeo.donnees import CACHE, RAW, lire_test, lire_train
from valeo.embeddings import extraire

FICHIERS = {
    "train": CACHE / "embeddings_train.npy",
    "test": CACHE / "embeddings_test.npy",
    "flou": CACHE / "embeddings_flou.npy",
    "index_val": CACHE / "index_val.npy",
    "index_flou": CACHE / "index_flou.npy",
}
N_FLOU = 200


def cache_complet() -> bool:
    return all(chemin.exists() for chemin in FICHIERS.values())


def index_validation(df) -> np.ndarray:
    """Les numéros (dans df) des images de validation : le même découpage 80 / 20 que le modèle."""
    _, index_val, _, _ = decouper(df.index.values, df["y"])
    return index_val


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    df, df_test = lire_train(), lire_test()

    if not FICHIERS["train"].exists():
        chemins = [RAW / "input_train" / n for n in df["filename"]]
        np.save(FICHIERS["train"], extraire(chemins, df["lib"].tolist()))
    if not FICHIERS["test"].exists():
        chemins = [RAW / "input_test" / n for n in df_test["filename"]]
        np.save(FICHIERS["test"], extraire(chemins, df_test["lib"].tolist()))

    index_val = index_validation(df)
    if not FICHIERS["index_val"].exists():
        np.save(FICHIERS["index_val"], index_val)

    # Le faux Drift : 200 images de VALIDATION floutées (le kNN ne connaît pas leur version nette).
    if not (FICHIERS["flou"].exists() and FICHIERS["index_flou"].exists()):
        choix = np.random.default_rng(0).choice(index_val, N_FLOU, replace=False)
        chemins = [RAW / "input_train" / df.loc[k, "filename"] for k in choix]
        X_flou = extraire(chemins, df.loc[choix, "lib"].tolist(), flou=True)
        np.save(FICHIERS["index_flou"], choix)
        np.save(FICHIERS["flou"], X_flou)
    print("cache complet :", cache_complet())


if __name__ == "__main__":
    main()
