"""Entraînement des modèles de maintenance prédictive, suivi par MLflow.

Boucle sur tous les couples (modèle, jeu d'hyperparamètres) du catalogue,
avec UN RUN MLflow par essai :
- log_params : nom du modèle + hyperparamètres + version du split ;
- log_metrics : accuracy, balanced_accuracy, precision, recall, f1,
  roc_auc, pr_auc (average precision) ;
- log_model : le Pipeline COMPLET (prétraitement inclus) avec signature et
  input_example, directement chargeable par l'API FastAPI ;
- log_artifact : matrice de confusion en PNG.

Le tracking URI est configurable via MLFLOW_TRACKING_URI
(défaut : sqlite:///mlflow.db).

Exemples :
    python training/train_mlflow.py
    python training/train_mlflow.py --model rf --param n_estimators=200 --param max_depth=8
    python training/train_mlflow.py --model logreg --param C=0.5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Les scripts sont lancés depuis la racine du projet ; on ajoute leur
# dossier au path pour importer le module partagé.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import (  # noqa: E402
    COLONNE_CIBLE,
    MODELES,
    RANDOM_STATE,
    calculer_metriques,
    charger_donnees,
    generer_signature_et_exemple,
    instancier_modele,
    poids_echantillons,
    separer_features_target,
    tracer_matrice_confusion,
    tracer_courbe_precision_recall,
)

NOM_EXPERIENCE = "maintenance-predictive"
TAILLE_TEST = 0.2  # 80 % entraînement / 20 % test


def analyser_arguments() -> argparse.Namespace:
    parseur = argparse.ArgumentParser(
        description="Entraîne un modèle de maintenance prédictive sous MLflow"
    )
    parseur.add_argument(
        "--model",
        choices=sorted(MODELES),
        default=None,
        help="Modèle à entraîner (défaut : TOUS les essais du catalogue)",
    )
    parseur.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="CLE=VALEUR",
        help="Hyperparamètre additionnel, répéable (ex. --param C=0.5)",
    )
    return parseur.parse_args()


def convertir_valeur(brute: str):
    """Convertit 'C=0.5' en (C, 0.5) avec int/float automatique."""
    cle, valeur = brute.split("=", 1)
    for convertisseur in (int, float):
        try:
            return cle, convertisseur(valeur)
        except ValueError:
            continue
    return cle, valeur


def essais_a_lancer(nom_modele: str | None, params_cli: list[str]):
    """Détermine la liste des essais (modèle, hyperparams) demandés."""
    if nom_modele is None and not params_cli:
        # Cas par défaut : tout le catalogue (>= 6 essais).
        for nom, spec in MODELES.items():
            for grille in spec["grilles"]:
                yield nom, dict(grille)
        return

    if nom_modele is None:
        parseur_error = "--param exige aussi --model"
        raise SystemExit(parseur_error)

    spec = MODELES[nom_modele]
    if params_cli:
        hyperparams = dict(convertir_valeur(p) for p in params_cli)
        yield nom_modele, hyperparams
    else:
        # Sans --param : lancer les grilles prédéfinies du modèle (>= 2 essais).
        for grille in spec["grilles"]:
            yield nom_modele, dict(grille)


def preparer_donnees():
    """Charge le dataset et réalise le split stratifié train/test."""
    df = charger_donnees()
    X, y = separer_features_target(df)

    # stratify=y : conserve ~3,4 % de pannes dans le train ET le test.
    # Sans stratification, le tirage aléatoire pourrait presque vider le
    # test de ses exemples de pannes et rendre l'évaluation non significative.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TAILLE_TEST,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"[train] {len(X_train)} lignes en entraînement, {len(X_test)} en test ; "
        f"taux de pannes train={y_train.mean():.2%}, test={y_test.mean():.2%}"
    )
    return X_train, X_test, y_train, y_test


def entrainer_modele(pipeline, nom_modele, X_train, y_train):
    """Fit avec gestion du déséquilibre selon le modèle."""
    poids = poids_echantillons(y_train, nom_modele)
    if poids is not None:
        # Sample weights "balanced" pour le GradientBoosting (pas de
        # class_weight disponible sur cet estimateur).
        pipeline.fit(
            X_train,
            y_train,
            classifieur__sample_weight=poids.to_numpy(),
        )
    else:
        pipeline.fit(X_train, y_train)
    return pipeline


def lancer() -> None:
    args = analyser_arguments()

    # Tracking URI configurable : local par défaut, compatible serveur distant
    # ou MLflow MR prérempli via l'environnement (sans secret dans le code).
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"[mlflow] tracking_uri = {tracking_uri}")
    mlflow.set_experiment(NOM_EXPERIENCE)

    X_train, X_test, y_train, y_test = preparer_donnees()

    resultats = []
    for nom_modele, hyperparams in essais_a_lancer(args.model, args.param):
        pipeline, params_classifieur = instancier_modele(nom_modele, hyperparams)

        with mlflow.start_run(run_name=f"{nom_modele}-{sorted(hyperparams.items())}"):
            mlflow.log_params({"modele": nom_modele, **params_classifieur})
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("taille_test", TAILLE_TEST)
            mlflow.log_param("cible", COLONNE_CIBLE)

            pipeline = entrainer_modele(pipeline, nom_modele, X_train, y_train)

            y_pred = pipeline.predict(X_test)
            try:
                y_proba = pipeline.predict_proba(X_test)[:, 1]
            except AttributeError:
                y_proba = y_pred.astype(float)

            metriques = calculer_metriques(y_test, y_pred, y_proba)
            mlflow.log_metrics(metriques)

            # Artefacts : matrice de confusion + courbe precision-recall.
            dossier_temp = Path("artifacts_tmp") / mlflow.active_run().info.run_id
            png_confusion = tracer_matrice_confusion(
                y_test, y_pred, dossier_temp / "confusion_matrix.png"
            )
            png_pr = tracer_courbe_precision_recall(
                y_test, y_proba, dossier_temp / "precision_recall_curve.png"
            )
            mlflow.log_artifact(str(png_confusion))
            mlflow.log_artifact(str(png_pr))

            # Signature + exemple d'entrée : les données brutes (type inclus)
            # documentent le contrat d'entrée du Pipeline complet.
            signature, input_example = generer_signature_et_exemple(
                pipeline, X_test
            )
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                # cloudpickle évite la sérialisation skops, qui refuse les
                # types internes du ColumnTransformer (_RemainderColsList)
                # sur les versions récentes de MLflow.
                serialization_format="cloudpickle",
            )

            resultats.append(
                {"run_id": mlflow.active_run().info.run_id,
                 "modele": nom_modele, **metriques}
            )
            print(
                f"[run] {nom_modele} {hyperparams} -> "
                f"f1={metriques['f1']:.3f} recall={metriques['recall']:.3f} "
                f"pr_auc={metriques['pr_auc']:.3f}"
            )
            print(classification_report(y_test, y_pred, zero_division=0))

    # Nettoyage des PNG temporaires (ils restent dans les artefacts MLflow).
    if Path("artifacts_tmp").exists():
        import shutil

        shutil.rmtree("artifacts_tmp", ignore_errors=True)


if __name__ == "__main__":
    lancer()
