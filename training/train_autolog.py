"""Variante de l'entraînement avec mlflow.sklearn.autolog().

Objectif pédagogique : comparer le suivi explicite (train_mlflow.py,
log_params/log_metrics/log_model manuels) au suivi automatique.
autolog capture automatiquement :
- les hyperparamètres du Pipeline (tous les paramètres des étapes),
- les métriques de l'estimateur (accuracy du fit),
- le modèle sérialisé (sans signature explicite ici).

On ajoute quand même à la main precision/recall/F1/ROC-AUC/PR-AUC et la
matrice de confusion : autolog ne connaît que la métrique native de fit
(accuracy), trompeuse sur classes déséquilibrées.

Exemples :
    python training/train_autolog.py
    python training/train_autolog.py --model gb
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import (  # noqa: E402
    MODELES,
    RANDOM_STATE,
    calculer_metriques,
    charger_donnees,
    instancier_modele,
    poids_echantillons,
    separer_features_target,
    tracer_matrice_confusion,
)
from train_mlflow import NOM_EXPERIENCE, preparer_donnees, essais_a_lancer  # noqa: E402


def analyser_arguments() -> argparse.Namespace:
    parseur = argparse.ArgumentParser(
        description="Entraînement avec mlflow.sklearn.autolog (comparatif)"
    )
    parseur.add_argument(
        "--model",
        choices=sorted(MODELES),
        default=None,
        help="Modèle à entraîner (défaut : tous les essais du catalogue)",
    )
    return parseur.parse_args()


def lancer() -> None:
    args = analyser_arguments()

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"[mlflow] tracking_uri = {tracking_uri}")
    mlflow.set_experiment(NOM_EXPERIENCE)

    # Activation de l'autolog AVANT les appels à fit().
    # log_models=True : le Pipeline complet est enregistré automatiquement,
    # exactement comme dans train_mlflow.py (mais sans signature).
    mlflow.sklearn.autolog(
        log_models=True,
        silent=True,  # limite le bruit console, les runs restent complets
    )

    X_train, X_test, y_train, y_test = preparer_donnees()

    for nom_modele, hyperparams in essais_a_lancer(args.model, []):
        pipeline, _ = instancier_modele(nom_modele, hyperparams)

        # autolog crée un run par appel de fit : on le nomme pour le
        # retrouver facilement dans lire_runs.py.
        mlflow.start_run(run_name=f"autolog-{nom_modele}")
        try:
            poids = poids_echantillons(y_train, nom_modele)
            if poids is not None:
                pipeline.fit(
                    X_train,
                    y_train,
                    classifieur__sample_weight=poids.to_numpy(),
                )
            else:
                pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            # Métriques déséquilibre-compatibles ajoutées manuellement :
            # autolog ne logge que l'accuracy de fit, insuffisante ici.
            metriques = calculer_metriques(y_test, y_pred, y_proba)
            mlflow.log_metrics(metriques)
            mlflow.log_param("variante", "autolog")
            mlflow.log_param("modele", nom_modele)

            dossier_temp = Path("artifacts_tmp") / mlflow.active_run().info.run_id
            png_confusion = tracer_matrice_confusion(
                y_test, y_pred, dossier_temp / "confusion_matrix.png"
            )
            mlflow.log_artifact(str(png_confusion))

            print(
                f"[autolog] {nom_modele} {hyperparams} -> "
                f"f1={metriques['f1']:.3f} recall={metriques['recall']:.3f} "
                f"pr_auc={metriques['pr_auc']:.3f}"
            )
            print(classification_report(y_test, y_pred, zero_division=0))
        finally:
            mlflow.end_run()

    if Path("artifacts_tmp").exists():
        shutil.rmtree("artifacts_tmp", ignore_errors=True)


if __name__ == "__main__":
    lancer()
