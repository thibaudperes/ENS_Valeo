# Valeo : contrôle qualité visuel et détection de dérive

[![CI](https://github.com/thibaudperes/valeo-controle-qualite/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/valeo-controle-qualite/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Classer des photos de soudures prises sur une chaîne de production, et repérer celles qui ne
ressemblent à rien de connu, à partir des données du
[Challenge Data ENS × Valeo](https://challengedata.ens.fr/challenges/157).

## Le problème

Une caméra photographie des soudures de fils sur des composants électroniques. Chaque image doit
recevoir l'une de 7 réponses : **GOOD**, l'un de 5 défauts, ou **Drift** (une image inhabituelle :
floue, mal éclairée, défaut inconnu). Le piège : **aucune image Drift dans l'entraînement**.
Et toutes les erreurs ne coûtent pas pareil : un défaut déclaré GOOD coûte 10 000, une pièce GOOD
accusée 100, une confusion entre deux défauts 1.

![La matrice de coûts](reports/figures/a_matrice_couts.png)

## 3 résultats clés

Validation : 20 % des images d'entraînement (1 656 images), découpage stratifié par classe
(source : [`results/validation.json`](results/validation.json)).

| | Résultat |
|---|---|
| **Choisir la réponse la moins chère** | pénalité moyenne de **13,0** contre 30,3 en prenant la classe la plus probable, et 15,0 pour « toujours Missing » |
| **Détecter le Drift sans en avoir vu un seul** | **62 %** des images floutées détectées, pour 0,5 % de fausses alarmes sur les images connues |
| **Ne laisser passer aucun défaut** | avec la règle finale, **0** défaut déclaré GOOD (contre 5 en prenant la classe la plus probable) |

Une première version (deux vues par image, autres réglages) a obtenu 0,9926 au classement public,
2e. Cette version-ci n'a pas (encore) été soumise.

## 3 idées fortes

**1. Choisir la réponse la moins chère, pas la plus probable.** Une régression logistique sur les
vecteurs DINOv2 a 99,17 % d'accuracy en validation croisée, et pourtant fait pire qu'une constante :
elle déclare GOOD 5 pièces défectueuses, à 10 000 chacune. En multipliant ses probabilités par la
matrice de coûts (`probas @ C6`, puis `argmin`), la même régression descend à 13,0. Exemple : avec
GOOD à 60 % et un défaut à 40 %, répondre GOOD coûte en moyenne 4 000, répondre le défaut 60.

![Pénalité selon la règle de décision](reports/figures/b_penalite_par_regle.png)

**2. Détecter l'inconnu par la distance.** Chaque image devient un point dans un espace à
768 dimensions. Une image est déclarée Drift si la distance cosinus moyenne à ses 5 plus proches
voisines du même composant dépasse le seuil que seules 0,5 % des images connues dépassent. Testé
sur 200 images de validation floutées (le kNN n'a jamais vu leur version nette) : 62 % sont
détectées, sans qu'aucune image floue n'ait servi à régler le détecteur.

![Distances aux voisines : images normales et floutées](reports/figures/c_distances_flou.png)

**3. Aligner, puis un modèle gelé.** Chaque composant est photographié dans un sens et à une
échelle différents : chaque image est tournée et découpée (angles et boîtes du notebook fourni par
Valeo), et les images agrandies sont d'abord réduites de 0,54 et centrées sur un fond gris. Puis
DINOv2 small, **gelé**, résume chaque bande en 768 nombres (le token [CLS] et la moyenne des
256 carrés), et une régression logistique sert de sonde linéaire. Pas d'entraînement profond :
peu d'images, des classes très rares, et des distances fiables pour le détecteur.

## Pourquoi la règle finale ne dit jamais GOOD

Le test contient du Drift, et le détecteur en laisse passer une partie (38 % des images floues).
Pour une image non signalée, notons q la part de Drift qui reste :

```
répondre GOOD    coûte au moins 10 000 × q
répondre Missing coûte au plus  100 + 1 000 × q
→ GOOD n'est le moins cher que si q < 1,1 %
```

Avec q = 5 %, la décision au coût minimum sur la matrice complète (7 × 7, la règle C7) ne répond
plus jamais GOOD. Sur la validation, qui ne contient aucun Drift, elle coûte un peu plus (14,9
contre 13,0) mais ne laisse passer aucun défaut. C'est la meilleure réponse **à cette métrique** :
sur une vraie chaîne, toutes les pièces partiraient en re-vérification.

## Le notebook pas à pas

[`notebooks/valeo_pas_a_pas.ipynb`](notebooks/valeo_pas_a_pas.ipynb) déroule tout le projet comme
un cours : pour chaque étape, le pourquoi, un mini-exemple avec les formes des tableaux, puis le
code commenté. C'est la meilleure porte d'entrée. Le code de `src/valeo/` en reprend les fonctions,
et `scripts/evaluer.py` retrouve exactement les mêmes chiffres. Les sorties qui montraient des
images ou des noms de fichiers du challenge sont effacées.

## Reproduire

Les données ne sont pas fournies : après inscription au challenge, placer `Y_train_eVW9jym.csv`,
`Y_random_nKwalR1.csv`, `input_train/` et `input_test/` dans `data/raw/`.

```bash
uv sync --group extraction             # torch et transformers, seulement pour calculer les vecteurs
uv run python scripts/pipeline.py      # vecteurs DINOv2 (s'ils manquent), évaluation, soumission
uv run python scripts/figures.py       # les 3 figures, depuis results/
uv run pytest                          # tests sur des données synthétiques, sans torch
```

`pipeline.py` écrit `results/validation.json`, `results/soumission.json` et
`submissions/soumission.csv` (au format du fichier d'exemple, des numéros de 0 à 6). Les vecteurs
sont gardés dans `data/cache/` : seul le premier lancement est long.

## Limites

- **Un seul découpage 80 / 20** : sur 1 656 images, un seul défaut déclaré GOOD ajoute 6 points de
  pénalité moyenne. Les écarts entre règles sont donc à lire avec prudence.
- **Le flou n'est qu'une sorte de Drift** : les défauts inconnus ou les corps étrangers ne sont pas
  testés ici, et le détecteur pourrait en manquer davantage.
- **q est une hypothèse** : la part de Drift du test vient de l'analyse du classement public par la
  première version. La règle C7 tient tant que q dépasse 1,1 %.
- **Le seuil de 0,5 % est un choix** : plus bas, plus de Drift détecté, mais plus de fausses alarmes
  (une pièce GOOD déclarée Drift coûte 10 000).
- **Le redimensionnement en 224 × 224 déforme les bandes**, et le modèle n'est pas affiné sur ces
  images.

## Arborescence

```
notebooks/valeo_pas_a_pas.ipynb    le projet pas à pas (porte d'entrée)
src/valeo/
  donnees.py  metrique.py          classes, lecture des fichiers, matrice de coûts
  alignement.py  embeddings.py     rotation, découpe, remise à l'échelle ; DINOv2 gelé
  classifieur.py                   régression logistique, coût minimum, règle C7
  derive.py                        détecteur kNN par composant
  soumission.py                    fichier de réponses au format de l'exemple
scripts/   pipeline.py  extraire.py  evaluer.py  soumettre.py  figures.py
results/   validation.json  soumission.json
reports/figures/                   3 figures agrégées, aucune image du challenge
tests/     tests pytest sur des données synthétiques
.github/workflows/ci.yml  pyproject.toml  uv.lock
```

## Licence et données

Code sous licence [MIT](LICENSE). Les données et le notebook de référence appartiennent à Valeo et
aux organisateurs du Challenge Data ENS : ils ne sont pas inclus dans ce dépôt et ne sont pas
couverts par cette licence. DINOv2 est un modèle de Meta AI.
