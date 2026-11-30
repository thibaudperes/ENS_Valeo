"""La soumission → submissions/soumission.csv (non versionné) et results/soumission.json.

Classifieur réentraîné sur tout le train, détecteur calibré sur la validation 80 / 20,
règle finale (jamais GOOD), puis Drift là où le détecteur sonne.
"""

import json
from pathlib import Path

import numpy as np

from valeo.classifieur import decouper, jamais_good, nouveau_modele
from valeo.derive import alarmes, calculer_seuils, distances_knn
from valeo.donnees import CACHE, CLASSES, lire_test, lire_train
from valeo.metrique import DRIFT
from valeo.soumission import ecrire

RACINE = Path(__file__).resolve().parents[1]


def main() -> None:
    df, df_test = lire_train(), lire_test()
    X = np.load(CACHE / "embeddings_train.npy")
    X_test = np.load(CACHE / "embeddings_test.npy")
    assert len(X) == len(df) and len(X_test) == len(df_test)

    # Les seuils viennent de la validation 80 / 20, comme dans scripts/evaluer.py
    Xtrain, Xtest, ytrain, ytest = decouper(X, df["y"])
    libs_train = df.loc[ytrain.index, "lib"].values
    libs_val = df.loc[ytest.index, "lib"].values
    seuils = calculer_seuils(distances_knn(Xtrain, libs_train, Xtest, libs_val), libs_val)

    libs_t = df_test["lib"].values
    drift = alarmes(distances_knn(Xtrain, libs_train, X_test, libs_t), libs_t, seuils)

    model = nouveau_modele().fit(X, df["y"])  # le classifieur réentraîné sur TOUT le train
    dec = jamais_good(model.predict_proba(X_test))  # règle finale : jamais GOOD
    dec[drift] = DRIFT  # le détecteur a priorité

    ecrire(dec, RACINE / "submissions" / "soumission.csv")
    comptes = {CLASSES[k]: int((dec == k).sum()) for k in range(7)}
    (RACINE / "results" / "soumission.json").write_text(
        json.dumps({"n_images": len(dec), "reponses": comptes}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"soumission.csv : {len(dec)} lignes, vérifications passées ; {comptes}")


if __name__ == "__main__":
    main()
