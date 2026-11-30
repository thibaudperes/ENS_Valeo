"""Les 3 figures du README, tracées depuis results/validation.json : aucune image du challenge."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from valeo.donnees import CLASSES  # noqa: E402
from valeo.metrique import C  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "figures"
BLEU, GRIS, ORANGE, VERT = "#2f5bd3", "#9a9a94", "#d9822b", "#1f8a4c"


def matrice_couts() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    valeurs = np.where(C > 0, C, np.nan)
    image = ax.imshow(valeurs, cmap="Reds", norm=LogNorm(vmin=1, vmax=10000))
    for i in range(7):
        for j in range(7):
            texte = f"{int(C[i, j]):,}".replace(",", " ")
            ax.text(j, i, texte, ha="center", va="center", fontsize=8,
                    color="white" if C[i, j] >= 1000 else "black")  # fmt: skip
    ax.set_xticks(range(7), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(7), CLASSES)
    ax.set_xlabel("classe prédite")
    ax.set_ylabel("vraie classe")
    ax.set_title("La métrique : toutes les erreurs ne coûtent pas pareil")
    fig.colorbar(image, ax=ax, label="pénalité (échelle log)")
    fig.tight_layout()
    fig.savefig(SORTIE / "a_matrice_couts.png", dpi=130)
    plt.close(fig)


def penalite_par_regle(r: dict) -> None:
    d = r["decisions_validation"]
    noms = ["toujours_missing", "argmax", "cout_minimum", "regle_finale"]
    etiquettes = [
        "Toujours Missing",
        "Classe la plus probable",
        "Réponse la moins chère",
        "Règle finale, jamais GOOD",
    ]
    valeurs = [d[n]["penalite"] for n in noms]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    barres = ax.bar(etiquettes, valeurs, color=[GRIS, GRIS, BLEU, VERT])
    for barre, nom, valeur in zip(barres, noms, valeurs, strict=True):
        graves = d[nom]["defauts_declares_good"]
        texte = f"{valeur:.1f}".replace(".", ",") + f"\n{graves} défaut(s) dit(s) GOOD"
        ax.text(barre.get_x() + barre.get_width() / 2, valeur + 0.6, texte, ha="center", fontsize=9)
    ax.set_ylabel("pénalité moyenne (validation)")
    ax.set_ylim(0, max(valeurs) * 1.35)
    ax.set_title(f"Mêmes probabilités, autre façon de choisir ({r['n_validation']} images)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(SORTIE / "b_penalite_par_regle.png", dpi=130)
    plt.close(fig)


def distances_flou(r: dict) -> None:
    h = r["histogramme_distance_sur_seuil"]
    bords = np.array(h["bords"])
    centres, largeur = (bords[:-1] + bords[1:]) / 2, bords[1] - bords[0]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for cle, couleur, nom in [
        ("validation", BLEU, f"images de validation ({r['n_validation']})"),
        ("flou", ORANGE, f"{r['flou']['n_images']} d'entre elles, floutées"),
    ]:
        comptes = np.array(h[cle])
        ax.bar(centres, comptes / comptes.sum(), width=largeur, alpha=0.6, color=couleur, label=nom)
    ax.axvline(1, color="black", linestyle="--")
    part = 100 * r["flou"]["detectees"]
    fausses = 100 * r["detecteur"]["fausses_alarmes_total"] / r["n_validation"]
    fausses = f"{fausses:.1f}".replace(".", ",")
    texte = f"seuil : {part:.0f} % des images floues\nau-delà, contre {fausses} % des normales"
    ax.text(1.03, ax.get_ylim()[1] * 0.85, texte, fontsize=9)
    ax.set_xlabel(
        "distance aux 5 plus proches voisines / seuil du composant (dernière barre : 3 et plus)"
    )
    ax.set_ylabel("part des images")
    ax.set_title("Détecter le Drift sans en avoir jamais vu un seul")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(SORTIE / "c_distances_flou.png", dpi=130)
    plt.close(fig)


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    r = json.loads((RACINE / "results" / "validation.json").read_text(encoding="utf-8"))
    matrice_couts()
    penalite_par_regle(r)
    distances_flou(r)
    print("figures :", sorted(p.name for p in SORTIE.glob("*.png")))


if __name__ == "__main__":
    main()
