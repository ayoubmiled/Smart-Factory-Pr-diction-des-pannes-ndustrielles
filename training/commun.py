"""Fonctions partagées : chargement, pipeline, évaluation, modèles.

Ce module centralise toute la logique réutilisée par :
- training/train_mlflow.py   (entraînement suivi par MLflow)
- training/train_autolog.py  (variante avec mlflow.sklearn.autolog)
- ci/entrainer_ci.py         (version légère pour GitHub Actions)
- notebooks/maintenance_model.ipynb (même logique en exploration)

Choix structurants :
- les colonnes TWF/HDF/PWF/OSF/RNF et les identifiants udi/product_id sont
  exclus des features (voir plus bas, justification de la fuite de données) ;
- l'encodage (OneHotEncoder sur "type") et la normalisation (StandardScaler)
  vivent DANS un Pipeline scikit-learn unique : le modèle MLflow enregistré
  accepte donc directement les données brutes côté API FastAPI ;
- random_state=42 partout pour la reproductibilité.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu sans écran (CI, serveurs)

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Reproductibilité globale du projet.
RANDOM_STATE = 42

# Chemin par défaut du dataset préparé.
DOSSIER_DATA = Path(__file__).resolve().parents[1] / "data"
CHEMIN_DATA = DOSSIER_DATA / "maintenance_data.csv"
CHEMIN_DATA_BRUT = DOSSIER_DATA / "ai4i2020.csv"

# Colonne cible : classification binaire (0 = machine OK, 1 = panne).
COLONNE_CIBLE = "machine_failure"

# Features numériques (noms courts, sans crochets ni espaces).
COLONNES_NUM = ["air_temp", "process_temp", "rot_speed", "torque", "tool_wear"]
# Feature catégorielle unique : le type de produit (L/M/H).
COLONNES_CAT = ["type"]

# Colonnes volontairement EXCLUES du modèle :
# - udi, product_id : simples identifiants, aucune valeur explicative ;
# - twf, hdf, pwf, osf, rnf : modes de défaillance DÉTAILLÉS de la panne.
#   Fuite de données (data leakage) : ces colonnes sont des conséquences de la
#   variable cible, elles sont remplies au moment (ou après) la panne. Un
#   modèle qui les utilise apprendrait "la machine est en panne quand le
#   système de diagnostic a déjà identifié la cause", ce qui est impossible
#   en production au moment de la prédiction et gonfle artificiellement les
#   métriques. On les garde uniquement pour l'exploration du notebook.
COLONNES_EXCLUES = ["udi", "product_id", "twf", "hdf", "pwf", "osf", "rnf"]


def charger_donnees(chemin: Path | None = None) -> pd.DataFrame:
    """Charge maintenance_data.csv (ou le CSV brut si le premier manque)."""
    chemin = chemin or CHEMIN_DATA
    if not chemin.exists():
        chemin = CHEMIN_DATA_BRUT
    df = pd.read_csv(chemin)

    renommage_inverse = {
        "Air temperature [K]": "air_temp",
        "Process temperature [K]": "process_temp",
        "Rotational speed [rpm]": "rot_speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": COLONNE_CIBLE,
        "Product ID": "product_id",
        "Type": "type",
        "UDI": "udi",
        "TWF": "twf",
        "HDF": "hdf",
        "PWF": "pwf",
        "OSF": "osf",
        "RNF": "rnf",
    }
    df = df.rename(columns=renommage_inverse)

    colonnes_finales = (
        COLONNES_NUM + COLONNES_CAT + COLONNES_EXCLUES + [COLONNE_CIBLE]
    )
    manquantes = {c for c in colonnes_finales} - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes du dataset : {sorted(manquantes)}")

    df[COLONNE_CIBLE] = df[COLONNE_CIBLE].astype(int)
    df["type"] = df["type"].astype(str)
    return df


def separer_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne X (features brutes utilisables par le Pipeline) et y (cible).

    X ne contient QUE les colonnes d'entrée du Pipeline : les numériques
    renommées + la colonne catégorielle "type". Toutes les colonnes exclues
    (identifiants et modes de défaillance) sont neutralisées ici.
    """
    X = df[COLONNES_NUM + COLONNES_CAT].copy()
    # float64 : la signature MLflow décrit des "double", l'API peut donc
    # recevoir des valeurs décimales sans erreur de schéma.
    X[COLONNES_NUM] = X[COLONNES_NUM].astype("float64")
    y = df[COLONNE_CIBLE].copy()
    return X, y


def construire_pipeline(classifieur) -> Pipeline:
    """Assemble le Pipeline complet : prétraitement + modèle.

    Le ColumnTransformer applique :
    - StandardScaler aux variables numériques (utile pour la régression
      logistique et le gradient boosting ; sans effet négatif pour les arbres) ;
    - OneHotEncoder à la variable "type" (L/M/H), encodage robuste aux
      catégories inconnues en production (handle_unknown="ignore").

    Comme tout est dans le même Pipeline, la signature MLflow décrit des
    données BRUTES : l'API FastAPI pourra envoyer directement le JSON reçu.
    """
    pretraitement = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), COLONNES_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLONNES_CAT),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("pretraitement", pretraitement),
            ("classifieur", classifieur),
        ]
    )


# --- Catalogue de modèles et de grilles d'hyperparamètres ---------------
# Chaque entrée : nom -> (fabrique de modèle, liste de dictionnaires
# d'hyperparamètres). Au moins 2 jeux d'hyperparamètres par modèle.

MODELES: dict[str, dict] = {
    "logreg": {
        "classe": LogisticRegression,
        "grilles": [
            {"C": 0.1, "max_iter": 500},
            {"C": 1.0, "max_iter": 500},
        ],
        # class_weight="balanced" : pondère les erreurs en fonction de la
        # rareté de chaque classe (~3,4 % de pannes), indispensable ici.
        "params_fixes": {"class_weight": "balanced", "random_state": RANDOM_STATE},
    },
    "rf": {
        "classe": RandomForestClassifier,
        "grilles": [
            {"n_estimators": 100, "max_depth": None},
            {"n_estimators": 300, "max_depth": 10},
        ],
        "params_fixes": {"class_weight": "balanced", "random_state": RANDOM_STATE},
    },
    "gb": {
        "classe": GradientBoostingClassifier,
        "grilles": [
            {"n_estimators": 100, "learning_rate": 0.1},
            {"n_estimators": 200, "learning_rate": 0.05},
        ],
        "params_fixes": {"random_state": RANDOM_STATE},
        # GradientBoosting n'accepte pas class_weight : on compense par des
        # sample_weights "balanced" calculés à l'entraînement (voir
        # entrainer_modele).
        "sample_weight": True,
    },
}


def instancier_modele(nom_modele: str, hyperparams: dict) -> tuple[Pipeline, dict]:
    """Construit le Pipeline complet pour un modèle et un jeu d'hyperparams.

    Retourne (pipeline, dictionnaire complet des paramètres du classifieur).
    """
    if nom_modele not in MODELES:
        raise ValueError(
            f"Modèle inconnu '{nom_modele}'. Choix : {sorted(MODELES)}"
        )
    spec = MODELES[nom_modele]
    params_classifieur = {**spec["params_fixes"], **hyperparams}
    classifieur = spec["classe"](**params_classifieur)
    return construire_pipeline(classifieur), params_classifieur


def poids_echantillons(y_entrainement: pd.Series, nom_modele: str) -> pd.Series | None:
    """Poids d'échantillons équilibrés pour les modèles sans class_weight."""
    if MODELES[nom_modele].get("sample_weight"):
        # Réplication de class_weight="balanced" pour le GradientBoosting :
        # chaque ligne de la classe rare (panne) pèse davantage dans la perte.
        nb = len(y_entrainement)
        poids = y_entrainement.map(
            lambda c: nb / (2 * (y_entrainement == c).sum())
        )
        return pd.Series(poids.values, index=y_entrainement.index)
    return None


def calculer_metriques(y_vrai: pd.Series, y_pred, y_proba) -> dict[str, float]:
    """Calcule les métriques adaptées au déséquilibre des classes.

    accuracy seule serait trompeuse : un modèle trivial "tout va bien"
    atteint ~96,6 % d'accuracy tout en rate 100 % des pannes. On privilégie
    donc precision/recall/F1 de la classe "panne", ROC-AUC et PR-AUC
    (average precision), cette dernière étant plus discriminante sur des
    classes très déséquilibrées.
    """
    return {
        "accuracy": float(accuracy_score(y_vrai, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_vrai, y_pred)),
        "precision": float(precision_score(y_vrai, y_pred, zero_division=0)),
        "recall": float(recall_score(y_vrai, y_pred, zero_division=0)),
        "f1": float(f1_score(y_vrai, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_vrai, y_proba)),
        "pr_auc": float(average_precision_score(y_vrai, y_proba)),
    }


def tracer_matrice_confusion(y_vrai, y_pred, chemin_png: Path) -> Path:
    """Sauvegarde la matrice de confusion en PNG et retourne son chemin."""
    matrice = confusion_matrix(y_vrai, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrice, cmap="Blues")
    ax.set_xticks([0, 1], ["OK (0)", "Panne (1)"])
    ax.set_yticks([0, 1], ["OK (0)", "Panne (1)"])
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réalité")
    ax.set_title("Matrice de confusion (classe 1 = panne)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrice[i, j]), ha="center", va="center",
                    color="white" if matrice[i, j] > matrice.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    chemin_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin_png, dpi=120)
    plt.close(fig)
    return chemin_png


def tracer_courbe_precision_recall(y_vrai, y_proba, chemin_png: Path) -> Path:
    """Sauvegarde la courbe precision-recall (utile en classe déséquilibrée)."""
    from sklearn.metrics import precision_recall_curve

    precision, rappel, _ = precision_recall_curve(y_vrai, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rappel, precision, marker=".")
    ax.set_xlabel("Recall (panne)")
    ax.set_ylabel("Precision (panne)")
    ax.set_title("Courbe precision-recall")
    ax.grid(True, alpha=0.3)
    chemin_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin_png, dpi=120)
    plt.close(fig)
    return chemin_png


def generer_signature_et_exemple(pipeline: Pipeline, X_exemple: pd.DataFrame):
    """Signature et input_example pour log_model (contrats d'API explicites).

    MLflow n'est importé qu'ici : la Partie 1 (notebook, exploration)
    fonctionne ainsi sans MLflow installé.
    """
    import mlflow

    exemple = X_exemple.head(5)
    prediction = pipeline.predict(exemple)
    try:
        proba = pipeline.predict_proba(exemple)[:, 1]
    except AttributeError:  # modèle sans predict_proba
        proba = prediction.astype(float)
    signature = mlflow.models.infer_signature(exemple, proba)
    return signature, exemple
