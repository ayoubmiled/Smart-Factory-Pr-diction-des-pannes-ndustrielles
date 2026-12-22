"""Lecture, comparaison et sélection des runs MLflow de l'expérience.

Liste les runs terminés de l'expérience "maintenance-predictive", affiche un
tableau comparatif trié par la métrique choisie et désigne le meilleur run.

Avec --retenir, le meilleur run est marqué dans MLflow par le tag
meilleur_modele=true (les autres runs : false). Le script d'enregistrement
dans le registry (Partie 4) peut ainsi retrouver le modèle retenu sans
recopier un run_id à la main :
    client.search_runs(..., filter_string="tags.meilleur_modele = 'true'")

Par défaut seuls les runs "explicites" (train_mlflow.py) sont comparés : les
runs autolog donnent les mêmes résultats et servent uniquement à illustrer
la différence entre suivi manuel et suivi automatique.

Exemples :
    python training/lire_runs.py
    python training/lire_runs.py --sort f1
    python training/lire_runs.py --variante toutes
    python training/lire_runs.py --retenir
    MLFLOW_TRACKING_URI=http://localhost:5000 python training/lire_runs.py
"""

from __future__ import annotations

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

NOM_EXPERIENCE = "maintenance-predictive"
TAG_MEILLEUR = "meilleur_modele"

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
    parseur = argparse.ArgumentParser(
        description="Compare les runs MLflow et retient le meilleur"
    )
    parseur.add_argument(
        "--sort",
        choices=["pr_auc", "f1", "recall", "roc_auc"],
        default="pr_auc",
        help="Métrique de tri et de sélection (défaut : pr_auc)",
    )
    parseur.add_argument(
        "--variante",
        choices=["explicite", "autolog", "toutes"],
        default="explicite",
        help="Runs comparés (défaut : explicite)",
    )
    parseur.add_argument(
        "--retenir",
        action="store_true",
        help="Pose le tag meilleur_modele=true sur le meilleur run dans MLflow",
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


def afficher_tableau(runs: list[dict], critere: str) -> dict | None:
    """Tri décroissant sur le critère, impression alignée, retourne le meilleur."""
    runs_tries = sorted(
        runs,
        key=lambda r: (r[critere] if r[critere] is not None else -1.0),
        reverse=True,
    )

    largeurs = {
        colonne: max([len(colonne)] + [len(str(run[colonne])) for run in runs_tries])
        for colonne in COLONNES
    }
    entete = " | ".join(colonne.ljust(largeurs[colonne]) for colonne in COLONNES)
    print(entete)
    print("-" * len(entete))
    for run in runs_tries:
        print(" | ".join(str(run[c]).ljust(largeurs[c]) for c in COLONNES))

    if not runs_tries:
        print("Aucun run terminé trouvé : lancez training/train_mlflow.py d'abord.")
        return None

    meilleur = runs_tries[0]
    print("\n>>> Meilleur run (critère : %s)" % critere)
    print(">>> run_id = %s (modèle %s, %s)"
          % (meilleur["run_id"], meilleur["modele"], meilleur["variante"]))
    print(">>> métriques : " + ", ".join(
        f"{c}={meilleur[c]}" for c in ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    ))
    return meilleur


def retenir_meilleur(
    client: MlflowClient, tous_les_runs: list[dict], meilleur: dict, critere: str
) -> None:
    """Marque le meilleur run (true) et remet les autres à false."""
    for run in tous_les_runs:
        est_meilleur = run["run_id"] == meilleur["run_id"]
        client.set_tag(run["run_id"], TAG_MEILLEUR, "true" if est_meilleur else "false")
    client.set_tag(meilleur["run_id"], "critere_selection", critere)
    print(f">>> Tag {TAG_MEILLEUR}=true posé sur le run {meilleur['run_id']}")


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

    tous = recuperer_runs(client, experiment.experiment_id)
    if args.variante == "toutes":
        candidats = tous
    else:
        candidats = [r for r in tous if r["variante"] == args.variante]

    meilleur = afficher_tableau(candidats, args.sort)

    if args.retenir:
        if meilleur is None:
            raise SystemExit("Aucun run à retenir.")
        retenir_meilleur(client, tous, meilleur, args.sort)
