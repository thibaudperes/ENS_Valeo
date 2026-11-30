"""DINOv2 gelé : une image alignée → 768 nombres.

torch, torchvision et transformers ne sont importés que dans ces fonctions :
le reste du paquet (et les tests) n'en a pas besoin. `uv sync --group extraction`.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from valeo.alignement import aligner

MODELE = "facebook/dinov2-small"
TAILLE_LOT = 32
RAYON_FLOU = 4  # le faux Drift : une mise au point ratée


def preparer():
    """Resize 224 × 224, 3 canaux de gris, normalisation ImageNet."""
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize((224, 224)),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def charger_dino():
    """DINOv2 small, sur le GPU du Mac s'il est disponible."""
    import torch
    from transformers import AutoModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dino = AutoModel.from_pretrained(MODELE).to(device)
    dino.eval()  # mode prédiction ; rien n'entraîne DINOv2, ses poids ne bougent pas
    return dino, device


def extraire(chemins: list[Path], libs: list[str], flou: bool = False) -> np.ndarray:
    """Le vecteur de chaque image : [CLS] + moyenne des 256 carrés = 768 nombres."""
    import torch

    dino, device = charger_dino()
    prep = preparer()
    vecteurs = []
    with torch.no_grad():
        for i in range(0, len(chemins), TAILLE_LOT):
            lot = []
            for chemin, lib in zip(
                chemins[i : i + TAILLE_LOT], libs[i : i + TAILLE_LOT], strict=True
            ):
                img = Image.open(chemin)
                if flou:
                    img = img.filter(ImageFilter.GaussianBlur(RAYON_FLOU))  # avant l'alignement
                lot.append(prep(aligner(img, lib)))
            h = dino(pixel_values=torch.stack(lot).to(device)).last_hidden_state  # (n, 257, 384)
            v = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)  # (n, 768)
            vecteurs.append(v.cpu().numpy())
            if i % 1600 == 0:
                print(i, "/", len(chemins), flush=True)
    return np.concatenate(vecteurs)
