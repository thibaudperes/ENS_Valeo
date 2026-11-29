import numpy as np
import pytest
from PIL import Image

from valeo.alignement import FOND, REGLAGES, TAILLE_NORMALE, aligner, remettre_a_l_echelle


@pytest.mark.parametrize("lib", sorted(REGLAGES))
def test_une_bande_de_la_taille_de_la_boite(lib):
    gauche, haut, droite, bas = REGLAGES[lib][1]
    img = Image.fromarray(np.full(TAILLE_NORMALE[lib][::-1], 100, dtype=np.uint8))
    assert aligner(img, lib).size == (droite - gauche, bas - haut)


def test_une_geante_est_ramenee_a_la_taille_normale_et_centree():
    geante = Image.fromarray(np.full((1365, 1170), 50, dtype=np.uint8))  # Die02 géante
    toile = remettre_a_l_echelle(geante, "Die02")
    assert toile.size == (720, 840)
    pixels = np.asarray(toile)
    # 1170 × 0,54 = 632 de large : une marge de (720 − 632) // 2 = 44 pixels de fond à gauche
    assert (pixels[:, :44] == FOND).all()
    assert pixels[420, 44] == 50 and pixels[420, 360] == 50


def test_une_geante_donne_la_meme_bande_qu_une_normale():
    lib = "Die04"
    geante = Image.fromarray(np.full((1155, 990), 100, dtype=np.uint8))
    assert aligner(geante, lib).size == aligner(Image.new("L", TAILLE_NORMALE[lib]), lib).size
