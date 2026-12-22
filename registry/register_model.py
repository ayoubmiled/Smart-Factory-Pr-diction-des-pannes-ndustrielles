"""Enregistre dans le registry MLflow le modèle retenu en Partie 3.

Étapes :
1. retrouve le run tagué meilleur_modele=true (training/lire_runs.py --retenir) ;
2. enregistre son modèle sous le nom "smart-factory-failure" (une nouvelle
   version, sauf si ce run est déjà enregistré) ;
3. place l'alias "champion" sur cette version.

Exemple :
    python registry/register_model.py
"""

from __future__ import annotations

import mlflow
from mlflow.tracking import MlflowClient

from config_registry import (
    ALIAS_CHAMPION,
    NOM_EXPERIENCE,
    NOM_MODELE,
    TAG_MEILLEUR,
    TRACKING_URI,
)


def trouver_run_retenu(client: MlflowClient):
    experience = client.get_experiment_by_name(NOM_EXPERIENCE)
    if experience is None:
        raise SystemExit(
            f"Expérience '{NOM_EXPERIENCE}' introuvable sur {TRACKING_URI}.\n"
            "Lancez d'abord : python training/train_mlflow.py"
        )
    runs = client.search_runs(
        experiment_ids=[experience.experiment_id],
        filter_string=f"tags.{TAG_MEILLEUR} = 'true'",
        max_results=5,
    )
    if not runs:
        raise SystemExit(
            "Aucun run retenu. Lancez d'abord : "
            "python training/lire_runs.py --retenir"
        )
    return runs[0]


def version_deja_enregistree(client: MlflowClient, run_id: str):
    """Évite de créer une nouvelle version à chaque exécution du script."""
    for version in client.search_model_versions(f"name = '{NOM_MODELE}'"):
        if version.run_id == run_id:
            return version
    return None


if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    run = trouver_run_retenu(client)
    run_id = run.info.run_id
    print(f"[registry] run retenu : {run_id} (modèle {run.data.params.get('modele')})")

    version = version_deja_enregistree(client, run_id)
    if version is None:
        version = mlflow.register_model(f"runs:/{run_id}/model", NOM_MODELE)
        print(f"[registry] nouvelle version enregistrée : v{version.version}")
    else:
        print(f"[registry] run déjà enregistré : v{version.version}")

    # Traçabilité : métrique de sélection recopiée sur la version.
    client.set_model_version_tag(
        NOM_MODELE, version.version, "pr_auc", str(run.data.metrics.get("pr_auc"))
    )
    client.set_registered_model_alias(NOM_MODELE, ALIAS_CHAMPION, version.version)
    print(f"[registry] alias '{ALIAS_CHAMPION}' -> {NOM_MODELE} v{version.version}")
