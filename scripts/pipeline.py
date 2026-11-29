"""Tout, en une commande : embeddings (seulement s'ils manquent), évaluation, soumission.

uv run python scripts/pipeline.py
"""

import evaluer
import soumettre
from extraire import cache_complet


def main() -> None:
    if not cache_complet():
        from extraire import main as extraire  # torch n'est nécessaire qu'ici

        extraire()
    evaluer.main()
    soumettre.main()


if __name__ == "__main__":
    main()
