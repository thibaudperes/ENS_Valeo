"""La seule commande : vecteurs DINOv2 (avec cache), évaluation, figures et soumission.

python -m scripts.pipeline           écrit results/, reports/figures/ et submissions/soumission.csv
python -m scripts.pipeline dossier   écrit tout dans dossier (pour vérifier sans toucher à results/)

À lancer depuis la racine du dépôt, avec les données dans data/raw/.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LogNorm
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms as T
from transformers import AutoModel

from valeo.modele import (
    CLASSES,
    C,
    alarmes,
    aligner,
    calculer_seuils,
    cout_minimum,
    distances_knn,
    penalite_moyenne,
    regle_finale,
    score,
    soumission,
)

RAW = Path("data/raw")
CACHE = Path("data/cache")
if len(sys.argv) > 1:
    RESULTS = FIGURES = SUBMISSIONS = Path(sys.argv[1])
else:
    RESULTS, FIGURES, SUBMISSIONS = Path("results"), Path("reports/figures"), Path("submissions")
q = 0.05  # part de Drift caché de la règle finale
plt.switch_backend("Agg")  # pas de fenêtre : les figures sont écrites dans des fichiers

# 1. Les données
df = pd.read_csv(RAW / "Y_train_eVW9jym.csv", index_col=0)
nom_vers_id = {nom: i for i, nom in enumerate(CLASSES)}
df["y"] = df["Label"].map(nom_vers_id)
df_test = pd.read_csv(RAW / "Y_random_nKwalR1.csv", index_col=0)

# Les 20 % de validation et les 200 images floues : les mêmes que dans le notebook
idx_train, idx_val = train_test_split(df.index.values, test_size=0.2, stratify=df["y"],
                                      random_state=42)
choix = np.random.default_rng(0).choice(idx_val, 200, replace=False)

# 2. Les vecteurs DINOv2, calculés seulement s'ils ne sont pas déjà sur le disque
preparer = T.Compose([
    T.Resize((224, 224)),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def vecteurs_dino(dino, device, chemins, libs, flou=False):
    """La boucle des vecteurs par lots de 32 : [CLS] + moyenne des 256 carrés = 768 nombres."""
    vecteurs = []
    with torch.no_grad():
        for i in range(0, len(chemins), 32):
            lot = []
            for chemin, l in zip(chemins[i:i+32], libs[i:i+32]):
                img = Image.open(chemin)
                if flou:
                    img = img.filter(ImageFilter.GaussianBlur(4))
                lot.append(preparer(aligner(img, l)))
            h = dino(pixel_values=torch.stack(lot).to(device)).last_hidden_state
            v = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)
            vecteurs.append(v.cpu().numpy())
            if i % 1600 == 0:
                print(i, "/", len(chemins))
    return np.concatenate(vecteurs)


fichiers = ["embeddings_train.npy", "embeddings_test.npy", "embeddings_flou.npy"]
if not all((CACHE / f).exists() for f in fichiers):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device)
    dino.eval()
    CACHE.mkdir(parents=True, exist_ok=True)
    if not (CACHE / "embeddings_train.npy").exists():
        chemins = [RAW / "input_train" / n for n in df["filename"]]
        np.save(CACHE / "embeddings_train.npy",
                vecteurs_dino(dino, device, chemins, df["lib"].tolist()))
    if not (CACHE / "embeddings_test.npy").exists():
        chemins = [RAW / "input_test" / n for n in df_test["filename"]]
        np.save(CACHE / "embeddings_test.npy",
                vecteurs_dino(dino, device, chemins, df_test["lib"].tolist()))
    if not (CACHE / "embeddings_flou.npy").exists():
        chemins = [RAW / "input_train" / n for n in df.loc[choix, "filename"]]
        np.save(CACHE / "embeddings_flou.npy",
                vecteurs_dino(dino, device, chemins, df.loc[choix, "lib"].tolist(), flou=True))
        np.save(CACHE / "index_flou.npy", choix)

X = np.load(CACHE / "embeddings_train.npy")
X_test = np.load(CACHE / "embeddings_test.npy")
X_flou = np.load(CACHE / "embeddings_flou.npy")

# 3. L'évaluation, comme dans le notebook
constantes = {}
for nom, k in [("toujours_missing", 4), ("toujours_good", 0), ("toujours_drift", 6)]:
    y_pred = np.full(len(df), k)
    constantes[nom] = {"score": score(df["y"], y_pred),
                       "penalite": penalite_moyenne(df["y"], y_pred)}

Xtrain, Xtest, ytrain, ytest = train_test_split(X, df["y"], test_size=0.2, stratify=df["y"],
                                                random_state=42)
pipeline = make_pipeline(StandardScaler())
model = make_pipeline(pipeline, LogisticRegression(max_iter=2000))
scores_cv = cross_val_score(model, Xtrain, ytrain, cv=5)

model.fit(Xtrain, ytrain)
ypred = model.predict(Xtest)
probas = model.predict_proba(Xtest)
regles = {
    "argmax": ypred,
    "cout_minimum": cout_minimum(probas),
    "regle_finale": regle_finale(probas, q),
    "toujours_missing": np.full(len(ytest), 4),
}
decisions = {}
for nom, dec in regles.items():
    decisions[nom] = {
        "penalite": penalite_moyenne(ytest, dec),
        "defauts_declares_good": int(((ytest.values != 0) & (dec == 0)).sum()),
        "good_declarees_defaut": int(((ytest.values == 0) & (dec != 0)).sum()),
        "reponses_good": int((dec == 0).sum()),
    }

libs_train = df.loc[ytrain.index, "lib"].values
libs_test = df.loc[ytest.index, "lib"].values
distances = distances_knn(Xtrain, libs_train, Xtest, libs_test)
seuils = calculer_seuils(distances, libs_test)
alarme = alarmes(distances, libs_test, seuils)
fausses_alarmes = pd.Series(alarme).groupby(ytest.values).mean()

libs_flou = df.loc[choix, "lib"].values
dist_flou = distances_knn(Xtrain, libs_train, X_flou, libs_flou)
probas_flou = model.predict_proba(X_flou)

# L'histogramme de la figure c : distance / seuil du composant (le seuil vaut 1)
bords = np.linspace(0, 3, 61)


def histogramme(d, libs):
    """Combien d'images dans chaque tranche de distance / seuil."""
    rapport = d / np.array([seuils[l] for l in libs])
    return np.histogram(np.clip(rapport, 0, bords[-1] - 1e-9), bords)[0].tolist()


validation = {
    "decoupage": "80 / 20, stratifié par classe, random_state=42",
    "n_entrainement": len(ytrain),
    "n_validation": len(ytest),
    "constantes_sur_tout_le_train": constantes,
    "accuracy_validation_croisee": {"moyenne": scores_cv.mean(), "ecart_type": scores_cv.std()},
    "accuracy_argmax_validation": float((ypred == ytest.values).mean()),
    "decisions_validation": decisions,
    "q_drift_regle_finale": q,
    "detecteur": {
        "quantile": 0.995,
        "seuils": seuils,
        "fausses_alarmes_par_classe": {CLASSES[k]: v for k, v in fausses_alarmes.items()},
        "fausses_alarmes_total": int(alarme.sum()),
    },
    "flou": {
        "n_images": len(X_flou),
        "detectees": float(alarmes(dist_flou, libs_flou, seuils).mean()),
        "declarees_good_sans_detecteur_cout_minimum": float(
            (cout_minimum(probas_flou) == 0).mean()),
        "declarees_good_sans_detecteur_regle_finale": float(
            (regle_finale(probas_flou, q) == 0).mean()),
    },
    "histogramme_distance_sur_seuil": {
        "bords": bords.round(2).tolist(),
        "validation": histogramme(distances, libs_test),
        "flou": histogramme(dist_flou, libs_flou),
    },
}

# 4. La soumission : classifieur réentraîné sur TOUT le train, seuils de la validation
libs_t = df_test["lib"].values
drift = alarmes(distances_knn(Xtrain, libs_train, X_test, libs_t), libs_t, seuils)
model.fit(X, df["y"])
df_test = soumission(df_test, model.predict_proba(X_test), drift, q)
reponses = {"n_images": len(df_test),
            "reponses": {CLASSES[k]: int((df_test["Label"] == k).sum()) for k in range(7)}}

SUBMISSIONS.mkdir(parents=True, exist_ok=True)
df_test.to_csv(SUBMISSIONS / "soumission.csv")
RESULTS.mkdir(parents=True, exist_ok=True)
for nom, contenu in [("validation.json", validation), ("soumission.json", reponses)]:
    texte = json.dumps(contenu, indent=2, ensure_ascii=False, default=float) + "\n"
    (RESULTS / nom).write_text(texte, encoding="utf-8")

# 5. Les 3 figures du README : aucune image du challenge, seulement des chiffres
FIGURES.mkdir(parents=True, exist_ok=True)
BLEU, GRIS, ORANGE, VERT = "#2f5bd3", "#9a9a94", "#d9822b", "#1f8a4c"

# a. La matrice de coûts
fig, ax = plt.subplots(figsize=(7.5, 6))
image = ax.imshow(np.where(C > 0, C, np.nan), cmap="Reds", norm=LogNorm(vmin=1, vmax=10000))
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{int(C[i, j]):,}".replace(",", " "), ha="center", va="center",
                fontsize=8, color="white" if C[i, j] >= 1000 else "black")
ax.set_xticks(range(7), CLASSES, rotation=40, ha="right")
ax.set_yticks(range(7), CLASSES)
ax.set_xlabel("classe prédite")
ax.set_ylabel("vraie classe")
ax.set_title("La métrique : toutes les erreurs ne coûtent pas pareil")
fig.colorbar(image, ax=ax, label="pénalité (échelle log)")
fig.tight_layout()
fig.savefig(FIGURES / "a_matrice_couts.png", dpi=130)
plt.close(fig)

# b. La pénalité selon la règle de décision
noms = ["toujours_missing", "argmax", "cout_minimum", "regle_finale"]
etiquettes = ["Toujours Missing", "Classe la plus probable", "Réponse la moins chère",
              "Règle finale, jamais GOOD"]
valeurs = [decisions[n]["penalite"] for n in noms]
fig, ax = plt.subplots(figsize=(9.5, 4.2))
barres = ax.bar(etiquettes, valeurs, color=[GRIS, GRIS, BLEU, VERT])
for barre, nom, valeur in zip(barres, noms, valeurs):
    texte = (f"{valeur:.1f}".replace(".", ",")
             + f"\n{decisions[nom]['defauts_declares_good']} défaut(s) dit(s) GOOD")
    ax.text(barre.get_x() + barre.get_width() / 2, valeur + 0.6, texte, ha="center", fontsize=9)
ax.set_ylabel("pénalité moyenne (validation)")
ax.set_ylim(0, max(valeurs) * 1.35)
ax.set_title(f"Mêmes probabilités, autre façon de choisir ({len(ytest)} images)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / "b_penalite_par_regle.png", dpi=130)
plt.close(fig)

# c. Les distances aux voisines : images de validation et images floutées
h = validation["histogramme_distance_sur_seuil"]
centres, largeur = (bords[:-1] + bords[1:]) / 2, bords[1] - bords[0]
fig, ax = plt.subplots(figsize=(8, 4.2))
for cle, couleur, nom in [("validation", BLEU, f"images de validation ({len(ytest)})"),
                          ("flou", ORANGE, f"{len(X_flou)} d'entre elles, floutées")]:
    comptes = np.array(h[cle])
    ax.bar(centres, comptes / comptes.sum(), width=largeur, alpha=0.6, color=couleur, label=nom)
ax.axvline(1, color="black", linestyle="--")
part = 100 * validation["flou"]["detectees"]
fausses = f"{100 * alarme.sum() / len(ytest):.1f}".replace(".", ",")
ax.text(1.03, ax.get_ylim()[1] * 0.85,
        f"seuil : {part:.0f} % des images floues\nau-delà, contre {fausses} % des normales",
        fontsize=9)
ax.set_xlabel("distance aux 5 plus proches voisines / seuil du composant "
              "(dernière barre : 3 et plus)")
ax.set_ylabel("part des images")
ax.set_title("Détecter le Drift sans en avoir jamais vu un seul")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / "c_distances_flou.png", dpi=130)
plt.close(fig)

print(json.dumps(validation["decisions_validation"], indent=2, ensure_ascii=False))
print(json.dumps(reponses, indent=2, ensure_ascii=False))
