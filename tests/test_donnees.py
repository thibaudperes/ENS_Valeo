import pandas as pd
import pytest

from valeo.donnees import CLASSES, TRAIN_CSV, lire_train, nom_vers_id


def ecrire_train(dossier, labels):
    pd.DataFrame(
        {
            "filename": [f"{i}.png" for i in range(len(labels))],
            "window": 2003,
            "lib": "Die01",
            "Label": labels,
        }
    ).to_csv(dossier / TRAIN_CSV)


def test_des_noms_aux_numeros(tmp_path):
    ecrire_train(tmp_path, ["Missing", "GOOD", "Short circuit MOS"])
    df = lire_train(tmp_path)
    assert df["y"].tolist() == [4, 0, 5]
    assert len(df.columns) == 5  # index_col=0 : pas de colonne « Unnamed: 0 »


def test_classe_inconnue_refusee(tmp_path):
    ecrire_train(tmp_path, ["Missing", "Rayure"])
    with pytest.raises(ValueError, match="Rayure"):
        lire_train(tmp_path)


def test_sept_classes_dans_l_ordre_de_la_matrice():
    assert len(CLASSES) == 7 and nom_vers_id["GOOD"] == 0 and nom_vers_id["Drift"] == 6
