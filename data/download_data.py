"""Téléchargement et préparation du dataset AI4I 2020 Predictive Maintenance.

Sources possibles, dans cet ordre :
1. Fichier brut déjà présent localement : data/ai4i2020.csv (téléchargé
   manuellement depuis UCI ou fourni avec le sujet).
2. Package `ucimlrepo` (UCI Machine Learning Repository, id=601).

Le fichier final est écrit dans data/maintenance_data.csv avec des noms de
colonnes simplifiés (sans crochets ni espaces) afin de faciliter la suite du
projet (pipeline scikit-learn puis API FastAPI).

Usage :
    python data/download_data.py
    python data/download_data.py --csv chemin/vers/ai4i2020.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Colonnes du fichier brut -> noms simplifiés utilisés dans tout le projet.
# NB : twf, hdf, pwf, osf, rnf sont conservées dans le CSV pour l'exploration,
# mais elles sont systématiquement EXCLUES des features d'entraînement
# (fuite de données : ce sont les causes détaillées de la panne).
RENOMMAGE = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rot_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}


def charger_depuis_fichier_brut(chemin: Path) -> pd.DataFrame:
    """Charge le CSV brut AI4I 2020 et renomme les colonnes."""
    df = pd.read_csv(chemin)
    return df.rename(columns=RENOMMAGE)


def charger_depuis_ucimlrepo() -> pd.DataFrame:
    """Télécharge le dataset id=601 via le package ucimlrepo."""
    from ucimlrepo import fetch_ucirepo

    donnees = fetch_ucirepo(id=601)
    # features + targets renvoyés séparément par ucimlrepo
    df = pd.concat([donnees.data.features, donnees.data.targets], axis=1)
    return df.rename(columns=RENOMMAGE)


def preparer_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Contrôles de base et normalisation des types."""
    colonnes_attendues = set(RENOMMAGE.values())
    manquantes = colonnes_attendues - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes du dataset : {sorted(manquantes)}")

    df = df.copy()
    df["type"] = df["type"].astype(str)
    for col in colonnes_attendues - {"type", "product_id"}:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def main() -> None:
    parseur = argparse.ArgumentParser(description="Prépare data/maintenance_data.csv")
    parseur.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Chemin d'un CSV brut AI4I 2020 (optionnel, évite le téléchargement)",
    )
    args = parseur.parse_args()

    dossier_data = Path(__file__).resolve().parent
    sortie = dossier_data / "maintenance_data.csv"
    brut_local = dossier_data / "ai4i2020.csv"

    df: pd.DataFrame | None = None
    if args.csv is not None and args.csv.exists():
        print(f"[download_data] Lecture du CSV fourni : {args.csv}")
        df = charger_depuis_fichier_brut(args.csv)
    elif brut_local.exists():
        print(f"[download_data] Lecture du CSV local : {brut_local}")
        df = charger_depuis_fichier_brut(brut_local)
    else:
        print("[download_data] Téléchargement via ucimlrepo (id=601)...")
        df = charger_depuis_ucimlrepo()

    df = preparer_dataset(df)
    df.to_csv(sortie, index=False)

    taux = df["machine_failure"].mean()
    print(f"[download_data] {len(df)} lignes écrites dans {sortie}")
    print(f"[download_data] Taux de pannes (machine_failure=1) : {taux:.2%}")


if __name__ == "__main__":
    main()
