# Valeo – Contrôle qualité visuel et détection d'images anormales

2ᵉ place au classement de l’ENS Challenge Valeo. 

[![CI](https://github.com/thibaudperes/valeo-controle-qualite/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/valeo-controle-qualite/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

## Contexte

Sur une chaîne de production, le contrôle qualité a trois rôles : garantir la qualité du
produit final, empêcher une pièce défectueuse de passer aux étapes suivantes, et repérer au
plus tôt les dérives pour en corriger la cause.

Une méthode courante consiste à photographier chaque pièce avec une caméra, puis à analyser
l'image avec des algorithmes dédiés. Quand le système détecte un défaut, un opérateur doit
souvent recontrôler la pièce à la main. C'est une charge de travail en plus, avec le risque
d'erreur propre à tout contrôle humain.

Les modèles de vision par ordinateur peuvent rejuger automatiquement certaines de ces images,
avec de meilleures performances qu'un opérateur.

## Objectif et évaluation

Le challenge a deux objectifs.

1. **Classer les images** : dire si la pièce est bonne (classe GOOD) ou quel défaut elle
   présente, parmi 5 types de défauts. C'est un problème classique, rendu plus difficile
   par la diversité des prises de vue.
2. **Détecter les images anormales** : sur une image d'un type jamais vu, la classification
   n'est pas fiable. Il faut donc reconnaître ces images, pour ne pas leur attribuer une
   classe au hasard.

En résumé : donner la classe de l'image si elle ressemble aux images connues, et la déclarer
anormale (classe **Drift**) sinon.

Toutes les erreurs n'ont pas le même coût. Chaque réponse est pénalisée selon une matrice de
coûts. Les erreurs les plus graves (10 000) sont de déclarer bonne une pièce qui ne l'est
pas, ou de déclarer anormale une pièce bonne :

| Vraie classe | Réponse donnée | Coût |
|---|---|---:|
| Défaut | GOOD | 10 000 |
| Drift | GOOD | 10 000 |
| GOOD | Drift | 10 000 |
| Drift | un défaut | 1 000 |
| GOOD | un défaut | 100 |
| Défaut | un autre défaut | 1 |
| toute classe | la bonne classe | 0 |

On calcule la pénalité moyenne par image, puis le score :

    score = 1 − pénalité moyenne / 10 000

## Données

### Les images

Le jeu d'entraînement contient **8 278 images**, réparties en 6 classes : GOOD et les 5
défauts. Les classes sont très déséquilibrées :

| Label | Classe | Images |
|---:|---|---:|
| 0 | GOOD | 1 235 |
| 1 | Boucle plate | 71 |
| 2 | Lift-off blanc | 270 |
| 3 | Lift-off noir | 104 |
| 4 | Missing | 6 472 |
| 5 | Short circuit MOS | 126 |

Le jeu de test contient **1 055 images**, réparties en 7 classes : les 6 classes du train,
plus une classe **Drift** (label 6). Elle regroupe des images qui n'appartiennent à aucune
autre classe : des prises de vue ratées (images floues, par exemple) et des défauts rares,
rassemblés dans cette classe « anormale ».

### Les prises de vue

Chaque image est décrite par deux colonnes du fichier d'étiquettes :

| Colonne | Contenu |
|---|---|
| `lib` | le composant photographié, parmi 4 (Die01 à Die04). Chacun a sa propre orientation par rapport à la caméra, et sa propre taille. |
| `window` | la zone d'inspection du composant, parmi 2. |

### Ce que précise l'énoncé

- **Les classes sont très déséquilibrées** : Missing représente 78 % du train, le défaut le
  plus rare n'a que 71 images.
- **La classe Drift n'existe que dans le test** : aucun exemple d'image anormale n'est
  disponible pour l'entraînement.
- **Les coûts sont très inégaux** : laisser passer un défaut coûte 100 fois plus cher que
  d'accuser à tort une pièce bonne.
- **Les prises de vue varient** : chaque composant a son orientation et sa taille.

Chacun de ces points a une conséquence sur la méthode :
- le déséquilibre fait de la réponse constante « Missing » une première référence ;
- l'absence de Drift à l'entraînement impose de détecter les images anormales sans exemple ;
- les coûts inégaux imposent de choisir la réponse la moins chère, pas la plus probable ;
- la variété des prises de vue impose d'aligner les images composant par composant.

## Démarche

J'ai d'abord mesuré ce que valait la réponse la plus simple, puis j'ai construit la méthode
étape par étape. À chaque étape, je pars d'une observation, j'en tire une décision, et je
mesure ce qu'elle apporte.

Pour mesurer, je mets de côté 20 % des images d'entraînement (1 656 images), en gardant la
même proportion de chaque classe. Le modèle ne les voit pas pendant l'apprentissage : c'est
la validation. Elle ne contient pas de Drift, puisque l'entraînement n'en contient pas.

### 1. Une référence : toujours répondre Missing

Avant tout modèle, j'ai calculé la pénalité de réponses constantes, c'est-à-dire la même
réponse pour toutes les images.

- Répondre **Missing** partout donne une pénalité moyenne de 15,0, soit un score de 0,9985.
  Les seules erreurs sont les pièces bonnes accusées à tort, à 100 chacune.
- Répondre **GOOD** partout donne un score de 0,149 : chaque défaut laissé passer coûte
  10 000.

Une réponse qui ne regarde même pas les images est donc déjà très difficile à battre. C'est
le score à dépasser.

### 2. Aligner les images

Chaque composant est photographié sous un angle différent. Le notebook de référence fourni
par Valeo donne, pour chacun des 4 composants, un angle de rotation et une zone de découpe.
J'applique les deux à chaque image : je la tourne, puis je découpe une bande verticale de
160 pixels de large, centrée sur les fils.

En vérifiant les bandes obtenues, j'ai trouvé quelques images prises de beaucoup plus près.
La pièce y apparaît environ 1,85 fois plus grande, et la découpe tombait à côté des fils.
Je réduis donc ces images d'un facteur 0,54, puis je les centre sur un fond gris de taille
normale, avant de les aligner comme les autres.

Après cette étape, le même défaut ressemble au même défaut, quel que soit le composant.

### 3. Résumer chaque image en 768 nombres

Certains défauts n'ont que 71 images d'entraînement. C'est trop peu pour entraîner un réseau
de neurones de zéro. J'utilise donc un modèle de vision déjà entraîné par Meta sur des
millions d'images, DINOv2 (version small), sans le modifier.

Chaque bande est redimensionnée en 224 × 224 pixels, puis découpée en 256 petits carrés.
Le modèle produit 384 nombres pour chaque carré, et un vecteur de synthèse de 384 nombres
pour toute l'image. Je garde ce vecteur de synthèse et la moyenne des 256 carrés. Chaque
image est ainsi résumée par 768 nombres.

Deux images qui se ressemblent obtiennent des vecteurs proches. Cette propriété sert deux
fois : pour classer les images (étape 4), et pour repérer celles qui ne ressemblent à rien
de connu (étape 6).

### 4. Un classifieur très précis, mais coûteux

Sur ces 768 nombres, j'entraîne une régression logistique. Pour chaque image, elle donne une
probabilité pour chacune des 6 classes. Elle atteint 99,17 % de bonnes réponses en
validation croisée.

Pourtant, si on répond simplement la classe la plus probable, la pénalité moyenne monte à
30,3. C'est deux fois plus que la réponse constante. Le modèle déclare GOOD 5 pièces
défectueuses, et chacune coûte 10 000.

Avec cette métrique, avoir presque toujours raison ne suffit pas. Il faut surtout éviter les
erreurs chères.

### 5. Choisir la réponse la moins chère

Au lieu de prendre la classe la plus probable, je calcule pour chaque image le coût moyen de
chaque réponse possible, à partir des probabilités du modèle et de la matrice de coûts. Puis
je garde la réponse la moins chère.

Exemple : une image estimée GOOD à 60 % et défectueuse à 40 %.

```
répondre GOOD   : 40 % de risque × 10 000 = 4 000
répondre défaut : 60 % de risque × 100    = 60
```

On répond le défaut, même s'il est moins probable.

Avec cette règle, la pénalité descend à 13,0, sous la réponse constante. Il ne reste que
2 défauts déclarés GOOD, au lieu de 5.

### 6. Repérer les images anormales sans exemple

Aucune image Drift à l'entraînement : impossible d'apprendre cette classe directement. J'ai
pris le problème dans l'autre sens. Une image anormale, c'est une image qui ne ressemble à
aucune image connue.

Pour chaque image, je cherche ses 5 images d'entraînement les plus proches, parmi celles du
même composant, et je mesure la distance moyenne qui l'en sépare. Si cette distance dépasse
un seuil, l'image est déclarée Drift. C'est la méthode des plus proches voisins (kNN).

Le seuil est fixé composant par composant, de sorte que seulement 0,5 % des images connues le
dépassent.

Pour vérifier que le détecteur fonctionne sans disposer de vraies images Drift, j'ai flouté
200 images de validation. L'énoncé cite justement les images floues comme exemple d'anomalie.

- Le détecteur en repère **62 %**.
- Sans lui, 8 % de ces images floues auraient été déclarées GOOD, à 10 000 chacune.

Le revers : un peu plus de fausses alarmes sur les défauts rares, qui ressemblent à peu
d'images connues. 4,8 % pour Lift-off noir, 1,9 % pour Lift-off blanc, contre 0,7 % pour
Missing.

### 7. La règle finale : ne jamais répondre GOOD

Le détecteur de l'étape 6 n'est pas parfait : il laisse passer environ 38 % des images
floues. Certaines images anormales arrivent donc jusqu'au classifieur sans être signalées.
Et une image anormale peut tout à fait ressembler à une pièce bonne.

Or les coûts sont très différents selon la réponse :

- répondre GOOD à une image anormale coûte 10 000 ;
- répondre un défaut à une image anormale coûte 1 000 ;
- répondre un défaut à une pièce vraiment bonne coûte 100.

Prenons 100 images qui ont l'air bonnes, dont 5 sont en réalité anormales.

```
répondre GOOD aux 100      :  5 × 10 000              = 50 000
répondre un défaut aux 100 :  95 × 100  +  5 × 1 000  = 14 500
```

Répondre un défaut coûte plus de 3 fois moins cher, alors que 95 de ces pièces sont bonnes.

En refaisant le calcul, les deux réponses se valent quand il n'y a qu'une image anormale
cachée sur 100. Dès qu'il y en a plus, répondre GOOD est perdant. Comme l'énoncé annonce des
images anormales dans le test, et que le détecteur en manque une partie, j'ai retenu
l'hypothèse de 5 images anormales cachées sur 100.

J'ajoute donc ce risque au calcul de l'étape 5. Résultat : la réponse la moins chère n'est
plus jamais GOOD.

**Sur la validation, cette règle fait un peu moins bien.** La pénalité passe de 13,0 à 14,9.
C'est normal : la validation ne contient aucune image anormale. La règle y paie sa prudence
(les 247 pièces bonnes sont déclarées en défaut, à 100 chacune) sans rien gagner en échange.

**Sur le test, c'est l'inverse qui est attendu.** Lui contient des images anormales. Chaque
pièce bonne reconnue fait gagner 100, mais chaque image anormale prise pour une pièce bonne
fait perdre 9 000 de plus. Une seule de ces erreurs efface le gain de 90 pièces bonnes.

La validation ne peut donc pas départager les deux règles : il lui manque justement les
images qui font la différence. J'ai choisi la règle finale par ce raisonnement sur les
coûts, pas sur son score de validation.

Sur une vraie chaîne, ce choix serait différent : toutes les pièces partiraient en
recontrôle.

## Résultats

Pénalités mesurées sur les 1 656 images de validation
([`results/validation.json`](results/validation.json)).

| Règle de décision | Pénalité moyenne | Défauts déclarés GOOD |
|---|---:|---:|
| Toujours Missing (référence) | 15,0 | 0 |
| Classe la plus probable | 30,3 | 5 |
| Réponse la moins chère | 13,0 | 2 |
| **Règle finale, jamais GOOD** | **14,9** | **0** |

![Pénalité selon la règle de décision](reports/figures/b_penalite_par_regle.png)

Pour les images anormales, le détecteur repère 62 % des images floutées, sans qu'aucune image
floue n'ait servi à le régler.

![Distances aux voisines : images normales et floutées](reports/figures/c_distances_flou.png)

**Comment lire ce graphique.** Chaque composant a son propre seuil. Je divise chaque
distance par le seuil de son composant : pour les quatre composants, le seuil vaut alors 1.
C'est la ligne pointillée. À gauche de la ligne, l'image est déclarée normale. À droite,
elle est déclarée Drift. La hauteur d'une barre donne la part des images de cette couleur.

En bleu, les 1 656 images de validation. Presque toutes sont loin à gauche. Le seuil vise
0,5 % d'images au-delà, et en pratique 0,7 % le dépassent.

En orange, 200 de ces images, floutées. Elles sont bien plus loin des images connues :
62 % passent à droite de la ligne. Les 38 % restantes ne sont pas détectées.

Pourquoi ne pas placer la ligne plus à gauche, pour attraper plus d'images floues ? Elle
accuserait aussi plus d'images normales, et chaque fausse alarme coûte au moins 1 000,
jusqu'à 10 000 pour une pièce bonne. Je préfère rater quelques images floues : elles
passent ensuite par la règle finale, qui ne répond jamais GOOD.

Pour la soumission, le modèle est réentraîné sur toutes les images d'entraînement, puis
appliqué aux 1 055 images du test. 60 sont déclarées Drift, et aucune n'est déclarée GOOD.

## Du notebook à un pipeline

Un notebook se relance cellule par cellule, à la main. J'ai voulu que le projet se relance en
une seule commande, et qu'il soit vérifié automatiquement.

**Un pipeline en une commande.** Le script `scripts/pipeline.py` enchaîne toutes les étapes :
le calcul des vecteurs DINOv2, l'évaluation, puis le fichier de soumission au format attendu.

**Un cache.** Le calcul des vecteurs DINOv2 prend environ 15 minutes sur un MacBook Air M1.
Les vecteurs sont donc enregistrés sur le disque. Les lancements suivants prennent quelques
secondes.

**Des tests automatiques.** Ce sont de petits programmes qui vérifient que le code fait ce
qu'il doit : la matrice de coûts, l'alignement, la règle de décision, le détecteur et le
format de la soumission. Ils tournent sur des données inventées, puisque les vraies ne
peuvent pas être publiées.

**L'intégration continue.** À chaque modification envoyée sur GitHub, une machine relance
automatiquement les tests. Le badge vert en haut de la page indique que tout passe.

## Le notebook

Toute la démarche est détaillée dans
[`notebooks/valeo_analyse.ipynb`](notebooks/valeo_analyse.ipynb), avec le code et les
résultats de chaque étape. Il se lit directement sur GitHub, sans rien installer.

## Limites

- Je n'ai qu'un seul découpage de validation. Sur 1 656 images, un seul défaut déclaré GOOD
  ajoute 6 points de pénalité moyenne. Les écarts entre règles sont donc à lire avec
  prudence.
- Le flou n'est qu'une forme d'anomalie. Les défauts rares regroupés dans la classe Drift
  n'ont pas pu être testés, et le détecteur pourrait en manquer davantage.
- La règle finale repose sur une hypothèse : 5 images anormales cachées sur 100. S'il y en
  avait moins d'une sur 100, répondre GOOD redeviendrait rentable pour les images les plus
  sûres.
- Le seuil de 0,5 % est un compromis. Plus bas, on repère plus d'images anormales, mais une
  pièce bonne déclarée Drift coûte 10 000.
