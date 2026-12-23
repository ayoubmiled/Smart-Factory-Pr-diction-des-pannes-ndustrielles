"""Exporte le modèle "champion" dans api/model/ pour l'API et Docker.

mlflow.db n'est pas versionné dans Git : l'API ne peut donc pas lire le
registry en dehors de cette machine. On exporte le modèle (dossier MLflow
complet : MLmodel, modèle sérialisé, signature, exemple d'entrée) dans
api/model/, que l'API charge directement.

Exemple :
    python registry/exporter_modele.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import mlflow
import mlflow.artifacts
import mlflow.sklearn
import pandas as pd

from config_registry import TRACKING_URI, URI_CHAMPION

DESTINATION = Path(__file__).resolve().parents[1] / "api" / "model"

if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)

    with tempfile.TemporaryDirectory() as dossier_temp:
        source = mlflow.artifacts.download_artifacts(
            artifact_uri=URI_CHAMPION, dst_path=dossier_temp
        )
        if DESTINATION.exists():
            shutil.rmtree(DESTINATION)
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, DESTINATION)
        # Le dossier temporaire est en 700 : sans ceci, l'API (non-root) ne peut pas le lire.
        DESTINATION.chmod(0o755)

    taille_mo = sum(f.stat().st_size for f in DESTINATION.rglob("*") if f.is_file()) / 1e6
    print(f"[export] modèle copié dans {DESTINATION} ({taille_mo:.1f} Mo)")

    # Contrôle : le modèle exporté se recharge et prédit.
    modele = mlflow.sklearn.load_model(str(DESTINATION))
    test = pd.DataFrame(
        [{"type": "L", "air_temp": 300.0, "process_temp": 310.0,
          "rot_speed": 1300.0, "torque": 65.0, "tool_wear": 230.0}]
    )
    print(f"[export] test de rechargement : proba = {modele.predict_proba(test)[0, 1]:.3f}")
