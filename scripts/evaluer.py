"""Les scores de validation (découpage 80 / 20 stratifié) → results/validation.json.

Stratégies constantes, régression logistique (classe la plus probable, réponse la moins chère,
règle finale), détecteur de Drift (fausses alarmes par classe) et test sur 200 images de
validation floutées.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

from valeo.classifieur import Q_DRIFT, cout_minimum, decouper, jamais_good, nouveau_modele
from valeo.derive import QUANTILE, alarmes, calculer_seuils, distances_knn
from valeo.donnees import CACHE, CLASSES, lire_train
from valeo.metrique import DRIFT, GOOD, MISSING, penalite_moyenne, score

RESULTS = Path(__file__).resolve().parents[1] / "results"
BORDS_HISTO = np.linspace(0, 3, 61)  # distance / seuil du composant ; le seuil vaut 1


def erreurs_graves(y_vrai, y_pred) -> int:
    """Nombre de pièces défectueuses déclarées GOOD (10 000 chacune)."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    return int(((y_vrai != GOOD) & (y_pred == GOOD)).sum())


def main() -> None:
    df = lire_train()
    X = np.load(CACHE / "embeddings_train.npy")
    assert len(X) == len(df)
    y = df["y"]

    # 1. Stratégies constantes, sur tout le train
    constantes = {
        nom: {
            "score": score(y, np.full(len(df), k)),
            "penalite": penalite_moyenne(y, np.full(len(df), k)),
        }
        for nom, k in [
            ("toujours_missing", MISSING),
            ("toujours_good", GOOD),
            ("toujours_drift", DRIFT),
        ]
    }

    # 2. Découpage 80 / 20, régression logistique
    Xtrain, Xtest, ytrain, ytest = decouper(X, y)
    assert (ytest.index.values == np.load(CACHE / "index_val.npy")).all()  # le même que le cache
    model = nouveau_modele()
    scores_cv = cross_val_score(model, Xtrain, ytrain, cv=5)
    model.fit(Xtrain, ytrain)
    ypred = model.predict(Xtest)
    probas = model.predict_proba(Xtest)
    regles = {
        "argmax": ypred,
        "cout_minimum": cout_minimum(probas),
        "regle_finale": jamais_good(probas),
        "toujours_missing": np.full(len(ytest), MISSING),
    }
    decisions = {
        nom: {
            "penalite": penalite_moyenne(ytest, dec),
            "defauts_declares_good": erreurs_graves(ytest, dec),
            "good_declarees_defaut": int(((ytest.values == GOOD) & (dec != GOOD)).sum()),
            "reponses_good": int((dec == GOOD).sum()),
        }
        for nom, dec in regles.items()
    }

    # 3. Le détecteur : distances aux 5 voisines du train, seuil au quantile 0,995 par composant
    libs_train = df.loc[ytrain.index, "lib"].values
    libs_test = df.loc[ytest.index, "lib"].values
    distances = distances_knn(Xtrain, libs_train, Xtest, libs_test)
    seuils = calculer_seuils(distances, libs_test)
    alarme = alarmes(distances, libs_test, seuils)
    fausses_alarmes = pd.Series(alarme).groupby(ytest.values).mean()

    # 4. Le faux Drift : 200 images de validation floutées
    X_flou = np.load(CACHE / "embeddings_flou.npy")
    choix = np.load(CACHE / "index_flou.npy")
    libs_flou = df.loc[choix, "lib"].values
    dist_flou = distances_knn(Xtrain, libs_train, X_flou, libs_flou)
    probas_flou = model.predict_proba(X_flou)

    def histo(d, libs):
        rapport = np.asarray(d) / np.array([seuils[lib] for lib in libs])
        return np.histogram(np.clip(rapport, 0, BORDS_HISTO[-1] - 1e-9), BORDS_HISTO)[0].tolist()

    resultats = {
        "decoupage": "80 / 20, stratifié par classe, random_state=42",
        "n_entrainement": len(ytrain),
        "n_validation": len(ytest),
        "constantes_sur_tout_le_train": constantes,
        "accuracy_validation_croisee": {"moyenne": scores_cv.mean(), "ecart_type": scores_cv.std()},
        "accuracy_argmax_validation": float((ypred == ytest.values).mean()),
        "decisions_validation": decisions,
        "q_drift_regle_finale": Q_DRIFT,
        "detecteur": {
            "quantile": QUANTILE,
            "seuils": seuils,
            "fausses_alarmes_par_classe": {CLASSES[k]: v for k, v in fausses_alarmes.items()},
            "fausses_alarmes_total": int(alarme.sum()),
        },
        "flou": {
            "n_images": len(X_flou),
            "detectees": float(alarmes(dist_flou, libs_flou, seuils).mean()),
            "declarees_good_sans_detecteur_cout_minimum": float(
                (cout_minimum(probas_flou) == GOOD).mean()
            ),
            "declarees_good_sans_detecteur_regle_finale": float(
                (jamais_good(probas_flou) == GOOD).mean()
            ),
        },
        "histogramme_distance_sur_seuil": {
            "bords": BORDS_HISTO.round(2).tolist(),
            "validation": histo(distances, libs_test),
            "flou": histo(dist_flou, libs_flou),
        },
    }
    RESULTS.mkdir(exist_ok=True)
    texte = json.dumps(resultats, indent=2, ensure_ascii=False, default=float)
    (RESULTS / "validation.json").write_text(texte + "\n", encoding="utf-8")

    print("constantes (tout le train) :", {k: round(v["score"], 4) for k, v in constantes.items()})
    print(f"accuracy en validation croisée : {scores_cv.mean():.4f} ± {scores_cv.std():.4f}")
    for nom, d in decisions.items():
        graves = d["defauts_declares_good"]
        print(f"{nom:<17} pénalité {d['penalite']:6.1f}   défauts déclarés GOOD {graves}")
    print("fausses alarmes :", {CLASSES[k]: round(v, 3) for k, v in fausses_alarmes.items()})
    print("flou :", resultats["flou"])


if __name__ == "__main__":
    main()
