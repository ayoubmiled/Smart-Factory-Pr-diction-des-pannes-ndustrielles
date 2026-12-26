# Smart Factory — Prédiction des pannes industrielles

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub_Actions%20%7C%20Jenkins-2088FF)

Projet MLOps réalisé dans le cadre du module MLOps à l'École Polytechnique
de Sousse. Il couvre l'exploration des données, l'entraînement, le suivi
MLflow, l'export du modèle, une API FastAPI, les conteneurs Docker et les
pipelines CI/CD.

**Objectif** : prédire si une machine industrielle risque de tomber en panne
à partir de ses mesures de fonctionnement.

- **Cible** : `machine_failure` — `0` = machine normale, `1` = panne.
- **Dataset** : AI4I 2020 Predictive Maintenance, UCI 601, 10 000 lignes.
- **Classes** : environ 3,4 % de pannes, donc jeu de données fortement déséquilibré.
- **Variables de production** : `type`, `air_temp`, `process_temp`,
  `rot_speed`, `torque` et `tool_wear`.

## Fonctionnalités

- Notebook d'exploration et comparaison de trois familles de modèles.
- Pipeline scikit-learn complet : encodage, mise à l'échelle et classification.
- Suivi des runs, des métriques et des artefacts avec MLflow.
- Sélection du modèle champion et promotion dans le MLflow Model Registry.
- API FastAPI avec validation Pydantic et réponse JSON structurée.
- Conteneurs Docker pour l'API, MLflow et l'entraînement.
- Tests automatisés, smoke tests Docker et publication GHCR.
- Pipelines GitHub Actions et Jenkins.

## Résultats du modèle

Le **Random Forest** est retenu avec `n_estimators=100` et
`max_depth=None`.

| Métrique | Résultat |
| --- | ---: |
| Precision | 0,688 |
| Recall | 0,647 |
| F1 | 0,667 |
| ROC-AUC | 0,963 |
| PR-AUC | 0,740 |

Sur les 68 pannes du jeu de test, le modèle détecte environ 44 pannes avec
une vingtaine de fausses alertes. Le recall est privilégié côté métier, tout
en conservant un niveau de précision acceptable. Les détails sont disponibles
dans [docs/MLFLOW.md](docs/MLFLOW.md).

> La métrique accuracy n'est pas utilisée comme critère principal : une
> prédiction toujours normale atteindrait déjà environ 96,6 % d'accuracy.

## Architecture

```text
Notebook / scripts d'entraînement
              │
              ▼
       MLflow Tracking
              │
              ├── runs et artefacts
              ├── métriques et paramètres
              └── Model Registry
                        │
                        ▼
                 Export du modèle
                  api/model/
                        │
                        ▼
        FastAPI ── /health ── /predict
                        │
                        ▼
                   Docker + CI/CD
```

## Structure du dépôt

```text
.
├── api/
│   ├── app.py                    # routes FastAPI
│   └── model/                    # Pipeline MLflow exporté
├── ci/
│   └── entrainer_ci.py           # contrôle de non-régression CI
├── data/
│   ├── download_data.py          # préparation / téléchargement des données
│   └── maintenance_data.csv      # dataset préparé
├── docs/
│   ├── MLFLOW.md                 # expériences et résultats
│   ├── REFLEXION.md              # choix techniques et limites
│   └── img/                      # captures MLflow
├── notebooks/
│   └── maintenance_model.ipynb
├── registry/
│   ├── register_model.py         # promotion du modèle dans le registry
│   ├── load_champion.py          # chargement de l'alias champion
│   └── exporter_modele.py        # export vers api/model
├── training/
│   ├── commun.py                 # chargement, pipeline et métriques
│   ├── train_mlflow.py           # entraînement avec suivi manuel
│   ├── train_autolog.py          # entraînement avec autolog
│   └── lire_runs.py              # comparaison et sélection
├── tests/
│   └── test_api.py
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── Jenkinsfile
└── requirements*.txt
```

## Installation locale

Python 3.12 est recommandé et utilisé par les images Docker.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -r requirements-dev.txt
```

`requirements.txt` fixe les versions d'entraînement, tandis que
`requirements-api.txt` fournit une image API plus légère. Le bon
empaquetage des versions est important, notamment pour scikit-learn :
un pipeline picklé peut être incompatible avec une version différente.

### Préparer les données

```powershell
python data/download_data.py
jupyter lab notebooks/maintenance_model.ipynb
```

Le script lit `data/ai4i2020.csv` lorsqu'il est disponible. Sinon, il
télécharge le dataset depuis le dépôt UCI.

## Entraîner et suivre avec MLflow

```powershell
python training/train_mlflow.py
python training/train_autolog.py
python training/lire_runs.py
python training/lire_runs.py --sort f1 --variante toutes
python training/lire_runs.py --retenir

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

MLflow est accessible sur `http://127.0.0.1:5000`. L'entraînement produit six
runs : trois familles de modèles, chacune avec deux jeux d'hyperparamètres.

## API FastAPI

L'API charge le Pipeline depuis `api/model/` au démarrage.

### Routes

| Méthode | Route | Réponse |
| --- | --- | --- |
| `GET` | `/health` | état du service et chargement du modèle |
| `POST` | `/predict` | prédiction, probabilité et seuil |

`POST /predict` attend :

```json
{
  "type": "L",
  "air_temp": 300,
  "process_temp": 310,
  "rot_speed": 1300,
  "torque": 65,
  "tool_wear": 230
}
```

Réponse exemple :

```json
{
  "failure": 1,
  "probability": 0.91,
  "seuil": 0.5
}
```

Les champs supplémentaires sont refusés. `type` doit être `L`, `M` ou `H`,
les températures et vitesses doivent être strictement positives, et le couple
ainsi que l'usure doivent être positifs ou nuls.

### Démarrer l'API

```powershell
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Exemple PowerShell :

```powershell
$body = @{
  type = "L"
  air_temp = 300
  process_temp = 310
  rot_speed = 1300
  torque = 65
  tool_wear = 230
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/predict" `
  -Method Post `
  -Body $body `
  -ContentType "application/json"
```

## Registry et Docker

### Promouvoir et exporter le modèle

```powershell
python registry/register_model.py
python registry/load_champion.py
python registry/exporter_modele.py
```

Le modèle est enregistré sous le nom `smart-factory-failure` puis associé à
l'alias `champion` avant d'être exporté dans `api/model/`.

### Démarrer avec Docker Compose

```powershell
# API seule
docker compose up -d --build api

# API + MLflow + trainer
docker compose --profile mlops up -d --build
```

Pipeline complet dans Docker :

```powershell
docker compose --profile mlops run --rm trainer python training/train_mlflow.py
docker compose --profile mlops run --rm trainer python training/lire_runs.py --retenir
docker compose --profile mlops run --rm trainer python registry/register_model.py
docker compose --profile mlops run --rm trainer python registry/exporter_modele.py
docker compose restart api
```

Arrêter les services :

```powershell
docker compose --profile mlops down
```

## Tests

```powershell
pytest -v
python ci/entrainer_ci.py
ruff check .
```

Les tests couvrent `/health`, les prédictions valides, les champs invalides,
les champs inconnus, les valeurs hors limites et la configuration du seuil.

## CI/CD

### GitHub Actions

Le workflow [ci.yml](.github/workflows/ci.yml) déclenche les jobs suivants
sur les branches `develop` et `main` :

| Job | Contenu |
| --- | --- |
| `tests` | Python 3.12, pytest et contrôle de non-régression |
| `docker` | build de l'image API et smoke tests des routes |
| `publish` | publication GHCR sur un push de `develop` |

### Jenkins

Le [Jenkinsfile](Jenkinsfile) fournit un pipeline équivalent :

1. tests Python dans un conteneur ;
2. build et smoke test de l'image Docker ;
3. publication vers GHCR depuis `develop` avec les credentials Jenkins.

Le contrôle CI entraîne une version allégée sur 4 000 lignes, puis vérifie
des seuils minimum de recall, F1 et PR-AUC. Un échec fait échouer le pipeline.

## Configuration

| Variable | Défaut | Utilisation |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | emplacement des runs et du registry |
| `MODEL_DIR` | `api/model` | dossier du modèle chargé par l'API |
| `SEUIL_DECISION` | `0.5` | seuil de classification |

## Choix techniques

Les justifications détaillées sont disponibles dans [docs/REFLEXION.md](docs/REFLEXION.md).

- suppression des identifiants `udi` et `product_id` ;
- exclusion de `twf`, `hdf`, `pwf`, `osf` et `rnf` pour éviter une fuite de données ;
- split train/test 80/20 stratifié avec `random_state=42` ;
- `OneHotEncoder` pour `type` et `StandardScaler` pour les variables numériques ;
- gestion du déséquilibre avec `class_weight="balanced"` ou `sample_weight` ;
- priorité donnée au recall, complété par le F1 et la PR-AUC ;
- random seeds fixes pour améliorer la reproductibilité.

## Dépannage

| Symptôme | Solution |
| --- | --- |
| 503 ou `model_loaded: false` | vérifiez `api/model/model.pkl`, puis lancez `python registry/exporter_modele.py` |
| colonnes absentes | relancez `python data/download_data.py` |
| modèle impossible à recharger | réinstallez les versions figées de `requirements.txt` |
| expérience MLflow absente | lancez `python training/train_mlflow.py` |
| aucun run retenu | lancez `python training/lire_runs.py --retenir` |
| port 8000 déjà utilisé | arrêtez le service concurrent ou publiez l'API sur un autre port |
| nom de conteneur déjà utilisé | lancez `docker rm -f api` |
| Jenkins ne trouve pas Docker | vérifiez l'accès au socket Docker `/var/run/docker.sock` |
