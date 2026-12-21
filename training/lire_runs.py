"""Lecture et comparaison des runs MLflow de l'expérience.

Utilise MlflowClient.search_runs pour lister les essais de l'expérience
"maintenance-predictive", affiche un tableau comparatif trié par F1
(ou PR-AUC) décroissant, puis désigne et imprime le meilleur run_id.

Exemples :
    python training/lire_runs.py
    python training/lire_runs.py --sort pr_auc
    MLFLOW_TRACKING_URI=http://localhost:5000 python training/lire_runs.py
"""

from __future__ import annotations

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

NOM_EXPERIENCE = "maintenance-predictive"

# Colonnes affichées dans le tableau comparatif.
COLONNES = [
    "run_id",
    "modele",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "variante",
]


def analyser_arguments() -> argparse.Namespace:
    parseur = argparse.ArgumentParser(description="Compare les runs MLflow")
    parseur.add_argument(
        "--sort",
        choices=["f1", "pr_auc", "recall", "roc_auc"],
        default="f1",
        help="Métrique de tri (défaut : f1)",
    )
    return parseur.parse_args()


def recuperer_runs(client: MlflowClient, id_experience: str) -> list[dict]:
    """Extrait les métriques et paramètres utiles de chaque run terminé.

    Le tri est fait côté Python (et non via order_by SQL) pour rester
    robuste aux métriques manquantes sur certains runs.
    """
    runs = []
    for run in client.search_runs(
        experiment_ids=[id_experience],
        filter_string="attributes.status = 'FINISHED'",
        run_view_type=mlflow.entities.ViewType.ACTIVE_ONLY,
        max_results=1000,
    ):
        metriques = {cle: round(valeur, 4) for cle, valeur in run.data.metrics.items()}
        params = run.data.params
        runs.append(
            {
                "run_id": run.info.run_id,
                "modele": params.get("modele", params.get("model", "?")),
                "variante": params.get("variante", "explicite"),
                "accuracy": metriques.get("accuracy"),
                "precision": metriques.get("precision"),
                "recall": metriques.get("recall"),
                "f1": metriques.get("f1"),
                "roc_auc": metriques.get("roc_auc"),
                "pr_auc": metriques.get("pr_auc"),
            }
        )
    return runs


def afficher_tableau(runs: list[dict], critere: str) -> None:
    """Tri décroissant sur le critère demandé puis impression alignée."""
    runs_tries = sorted(
        runs,
        key=lambda r: (r[critere] if r[critere] is not None else -1.0),
        reverse=True,
    )

    largeurs = {
        colonne: max(
            len(str(colonne)),
            *(len(str(run[colonne])) for run in runs_tries) if runs_tries else [0],
        )
        for colonne in COLONNES
    }
    entete = " | ".join(colonne.ljust(largeurs[colonne]) for colonne in COLONNES)
    print(entete)
    print("-" * len(entete))
    for run in runs_tries:
        print(
            " | ".join(
                str(run[colonne]).ljust(largeurs[colonne]) for colonne in COLONNES
            )
        )

    if runs_tries:
        meilleur = runs_tries[0]
        print("\n>>> Meilleur run (critère : %s)" % critere)
        print(">>> run_id = %s (modèle %s, %s)"
              % (meilleur["run_id"], meilleur["modele"], meilleur["variante"]))
        print(">>> métriques : " + ", ".join(
            f"{c}={meilleur[c]}" for c in ["precision", "recall", "f1", "roc_auc", "pr_auc"]
        ))
    else:
        print("Aucun run terminé trouvé : lancez training/train_mlflow.py d'abord.")


if __name__ == "__main__":
    args = analyser_arguments()

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(NOM_EXPERIENCE)
    if experiment is None:
        raise SystemExit(
            f"Expérience '{NOM_EXPERIENCE}' introuvable sur {tracking_uri}.\n"
            "Lancez d'abord : python training/train_mlflow.py"
        )

    runs = recuperer_runs(client, experiment.experiment_id)
    afficher_tableau(runs, args.sort)
