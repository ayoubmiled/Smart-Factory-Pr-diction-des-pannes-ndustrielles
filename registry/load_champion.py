"""Charge le modèle "champion" depuis le registry et fait deux prédictions.

Exemple :
    python registry/load_champion.py
"""

from __future__ import annotations

import mlflow
import mlflow.sklearn
import pandas as pd

from config_registry import TRACKING_URI, URI_CHAMPION

# Mêmes noms de colonnes que le jeu de données préparé (commun.py).
EXEMPLES = pd.DataFrame(
    [
        # Fonctionnement normal.
        {"type": "L", "air_temp": 298.1, "process_temp": 308.6,
         "rot_speed": 1551.0, "torque": 42.8, "tool_wear": 0.0},
        # Outil très usé et couple élevé : machine à risque.
        {"type": "L", "air_temp": 300.0, "process_temp": 310.0,
         "rot_speed": 1300.0, "torque": 65.0, "tool_wear": 230.0},
    ]
)

if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    # sklearn.load_model (et non pyfunc) : on récupère le Pipeline complet,
    # donc predict_proba est disponible pour l'API.
    modele = mlflow.sklearn.load_model(URI_CHAMPION)
    probabilites = modele.predict_proba(EXEMPLES)[:, 1]
    for (_, ligne), proba in zip(EXEMPLES.iterrows(), probabilites):
        print(f"{ligne.to_dict()} -> probabilité de panne = {proba:.3f}")
