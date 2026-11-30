"""Tourner, découper et remettre à l'échelle chaque image, composant par composant."""

from PIL import Image

# Angles et boîtes (gauche, haut, droite, bas) : repris du notebook officiel fourni par Valeo.
REGLAGES = {
    "Die01": (55, (340, 120, 500, 680)),
    "Die02": (-44, (480, 210, 640, 930)),
    "Die03": (134, (460, 200, 620, 920)),
    "Die04": (35, (310, 130, 470, 690)),
}
TAILLE_NORMALE = {
    "Die01": (540, 630),
    "Die02": (720, 840),
    "Die03": (720, 840),
    "Die04": (540, 630),
}
ECHELLE = 0.54  # la pièce des images « géantes » est agrandie d'environ 1,85 : 1 / 1,85 ≈ 0,54
FOND = 239  # la couleur de fond la plus fréquente


def remettre_a_l_echelle(img: Image.Image, lib: str) -> Image.Image:
    """Rétrécir une image géante de 0,54, puis la centrer sur une toile de taille normale."""
    base = TAILLE_NORMALE[lib]
    largeur, hauteur = round(img.width * ECHELLE), round(img.height * ECHELLE)
    petite = img.resize((largeur, hauteur), Image.Resampling.BILINEAR)
    toile = Image.new(img.mode, base, FOND)
    toile.paste(petite, ((base[0] - largeur) // 2, (base[1] - hauteur) // 2))
    return toile


def aligner(img: Image.Image, lib: str) -> Image.Image:
    """Une bande verticale, fils dans le même sens, quel que soit le composant."""
    angle, boite = REGLAGES[lib]
    if img.size != TAILLE_NORMALE[lib]:  # image géante : d'abord la remettre à l'échelle
        img = remettre_a_l_echelle(img, lib)
    return img.rotate(angle, expand=True).crop(boite)
