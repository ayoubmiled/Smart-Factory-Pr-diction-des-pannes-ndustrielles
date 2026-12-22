"""Constantes partagées par les scripts du registry."""

import os

NOM_EXPERIENCE = "maintenance-predictive"
TAG_MEILLEUR = "meilleur_modele"  # posé par training/lire_runs.py --retenir

NOM_MODELE = "smart-factory-failure"
ALIAS_CHAMPION = "champion"
URI_CHAMPION = f"models:/{NOM_MODELE}@{ALIAS_CHAMPION}"

# Même convention que les scripts d'entraînement.
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
