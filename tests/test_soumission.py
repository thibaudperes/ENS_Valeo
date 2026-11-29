import numpy as np
import pandas as pd
import pytest

from valeo.donnees import EXEMPLE_CSV
from valeo.soumission import ecrire, verifier


@pytest.fixture
def raw(tmp_path):
    exemple = pd.DataFrame(
        {
            "filename": ["a.png", "b.png", "c.png"],
            "window": [2003, 2005, 2003],
            "lib": ["Die01", "Die02", "Die04"],
            "Label": [5, 1, 6],  # au hasard, comme le vrai fichier d'exemple
        }
    )
    exemple.to_csv(tmp_path / EXEMPLE_CSV)
    return tmp_path


def test_soumission_en_entiers_avec_les_colonnes_de_l_exemple(raw, tmp_path):
    ecrite = ecrire(np.array([4, 0, 6]), tmp_path / "sortie" / "soumission.csv", raw)
    relue = pd.read_csv(tmp_path / "sortie" / "soumission.csv", index_col=0)
    assert list(relue.columns) == ["filename", "window", "lib", "Label"]
    assert relue["Label"].tolist() == [4, 0, 6]
    assert relue["filename"].equals(ecrite["filename"])


@pytest.mark.parametrize(
    "modifier, message",
    [
        (lambda s: s.assign(Label=["Missing", "GOOD", "Drift"]), "entier"),  # des noms : refusé
        (lambda s: s.assign(Label=[4, 0, 7]), "entre 0 et 6"),
        (lambda s: s.iloc[::-1], "lignes"),
        (lambda s: s.drop(columns="window"), "colonnes"),
    ],
)
def test_les_soumissions_invalides_sont_refusees(raw, modifier, message):
    exemple = pd.read_csv(raw / EXEMPLE_CSV, index_col=0)
    with pytest.raises(ValueError, match=message):
        verifier(modifier(exemple.assign(Label=[4, 0, 6])), exemple)
