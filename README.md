# Smart Factory — Prédiction des pannes industrielles

Projet MLOps (École Polytechnique de Sousse, module MLOps) : prédire la
panne d'une machine industrielle à partir de ses mesures de fonctionnement,
du notebook d'exploration jusqu'à l'API servie dans Docker et intégrée dans
un pipeline CI/CD (GitHub Actions + Jenkins).

- **Cible** : `machine_failure`, classification binaire (0 = machine OK,
  1 = panne).
- **Dataset** : AI4I 2020 Predictive Maintenance (UCI Machine Learning
  Repository, id 601), 10 000 lignes, ~3,4 % de pannes : classes très
  déséquilibrées.
- **Features utilisées en production** : `type` (L/M/H), `air_temp`,
  `process_temp`, `rot_speed`, `torque`, `tool_wear`.

## Organisation du projet

| Partie | Contenu | État |
| --- | --- | --- |
| 1. Modèle | préparation des données, notebook, comparaison de modèles | ✅ livrée |
| 2. API | service FastAPI + tests pytest/httpx | ✅ livrée |
| 3. Suivi MLflow | runs, métriques, sélection du champion | ✅ livrée |
| 4. Registry + Docker | promotion du champion, export, images, compose | ✅ livrée |
| 5. Monitoring | dérive des données, qualité en production | 🔜 à venir |
| 6. CI/CD | GitHub Actions + Jenkins | ✅ livrée |

## Structure du dépôt

```
projet-maintenance/
├── README.md
├── .gitignore / .dockerignore
├── Dockerfile                    # cibles api (production) et training
├── docker-compose.yml            # api ; profile "mlops" : mlflow + trainer
├── Jenkinsfile                   # pipeline Jenkins (tests → smoke → GHCR)
├── .github/
│   └── workflows/ci.yml          # pipeline GitHub Actions (tests → docker → GHCR)
├── requirements.txt              # entraînement / registry (versions figées)
├── requirements-api.txt          # image API légère (mlflow-skinny)
├── requirements-dev.txt          # pytest, httpx, ruff
├── pytest.ini
├── data/
│   ├── download_data.py          # prépare data/maintenance_data.csv
│   ├── ai4i2020.csv              # CSV brut (source UCI)
│   └── maintenance_data.csv      # dataset préparé (colonnes renommées)
├── notebooks/
│   ├── maintenance_model.ipynb   # exploration + comparaison des modèles
│   └── figures/                  # matrices de confusion, courbes PR
├── training/
│   ├── commun.py                 # fonctions partagées (données, pipeline, métriques)
│   ├── train_mlflow.py           # entraînement suivi par MLflow (runs explicites)
│   ├── train_autolog.py          # variante avec mlflow.sklearn.autolog
│   └── lire_runs.py              # comparatif des runs + tag du meilleur (--retenir)
├── registry/
│   ├── config_registry.py        # constantes (nom du modèle, alias champion)
│   ├── register_model.py         # enregistre le run retenu dans le registry
│   ├── exporter_modele.py        # exporte le champion dans api/model/
│   └── load_champion.py          # recharge le champion depuis le registry
├── api/
│   ├── app.py                    # FastAPI : /health, /predict
│   └── model/                    # modèle MLflow exporté (chargé par l'API)
├── tests/
│   └── test_api.py               # pytest : health, predict, validations 422/503
├── ci/
│   └── entrainer_ci.py           # entraînement léger (< 1 min) pour CI
└── docs/
    ├── REFLEXION.md              # choix, métriques, limites, pistes
    ├── MLFLOW.md                 # suivi des expériences (Partie 3)
    └── img/                      # captures de l'UI MLflow
```

## Installation

Python 3.12 (version de l'image Docker `python:3.12-slim`). Les dépendances
sont figées dans `requirements.txt` pour garantir la reproductibilité entre
entraînement, registry, tests et API (un modèle picklé se recharge mal avec
une autre version de scikit-learn).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt          # entraînement + registry
pip install -r requirements-api.txt      # API seule (image légère)
pip install -r requirements-dev.txt      # tests / lint (inclut le runtime)
```

Variables d'environnement reconnues (aucune ne contient de secret) :

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | tracking des runs et registry |
| `MODEL_DIR` | `api/model` | dossier du modèle chargé par l'API |
| `SEUIL_DECISION` | `0.5` | seuil appliqué à la probabilité de panne |

## Partie 1 — Données et modèle

```powershell
python data/download_data.py                      # crée data/maintenance_data.csv
jupyter lab notebooks/maintenance_model.ipynb     # exploration + comparaison
```

`data/download_data.py` lit le CSV brut local en priorité, sinon télécharge
via `ucimlrepo` (id=601). `training/commun.py` centralise la logique
partagée (chargement, renommage, split stratifié, Pipeline, catalogue de
modèles, métriques) ; le notebook l'importe pour éviter toute duplication.

Décisions structurantes (justifications complètes dans `docs/REFLEXION.md`) :

- identifiants `udi`/`product_id` supprimés : aucune valeur explicative ;
- `twf/hdf/pwf/osf/rnf` exclus : fuite de données — causes détaillées de la
  panne, remplies au moment de l'incident et inconnues au moment de prédire ;
- split 80/20 stratifié (`stratify=y`, `random_state=42`) ;
- Pipeline unique `OneHotEncoder(type)` + `StandardScaler(numériques)` +
  classifieur : le modèle accepte les données brutes, l'API n'a aucun
  prétraitement à répliquer ;
- colonnes numériques castées en `float64` : signature MLflow en double,
  l'API reçoit des décimales sans erreur de schéma ;
- déséquilibre géré par `class_weight="balanced"` ou `sample_weight`
  équilibrés (gradient boosting) ;
- 3 familles × 2 jeux d'hyperparamètres : LogisticRegression,
  RandomForestClassifier, GradientBoostingClassifier ;
- métriques : precision, recall, F1, ROC-AUC, PR-AUC. Le **recall de la
  classe panne est prioritaire** : une panne non détectée coûte un arrêt non
  planifié, une fausse alarme coûte une inspection.

## Partie 3 — Suivi MLflow

```powershell
python training/train_mlflow.py                   # 6 runs explicites
python training/train_autolog.py                  # variante autolog (comparatif)
python training/lire_runs.py                      # tableau trié par PR-AUC
python training/lire_runs.py --sort f1 --variante toutes
python training/lire_runs.py --retenir            # tag meilleur_modele=true
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Modèle retenu : **Random Forest (n_estimators=100, max_depth=None)**, meilleure
PR-AUC (0,740) et meilleur F1 (0,667), ~44 pannes détectées sur 68 avec une
vingtaine de fausses alarmes. `docs/MLFLOW.md` contient le tableau complet
des résultats et les captures de l'UI.

## Partie 2 — API FastAPI

L'application `api/app.py` charge le Pipeline exporté dans `api/model/` et
expose deux routes :

- `GET /health` — `{"status":"ok","model_loaded":true}` (503 si modèle absent) ;
- `POST /predict` — validation pydantic (`type` limité à L/M/H, bornes sur
  chaque mesure, champ inconnu refusé), retourne `{"failure":0|1,"probability":0.xx,"seuil":0.5}`.

```powershell
uvicorn api.app:app --port 8000       # charge api/model/ par défaut
pytest                                # tests health, predict, validations 422/503
```

Exemple de prédiction :

```powershell
$corps = @{type="L"; air_temp=300; process_temp=310; rot_speed=1300; torque=65; tool_wear=230} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -Body $corps -ContentType 'application/json'
# -> {"failure":1,"probability":0.91,"seuil":0.5}
```

## Partie 4 — Registry et Docker

Promotion du champion :

```powershell
python registry/register_model.py     # enregistre "smart-factory-failure" v1, alias champion
python registry/load_champion.py      # recharge via models:/smart-factory-failure@champion
python registry/exporter_modele.py    # copie dans api/model/ (test de rechargement inclus)
```

Conteneurisation :

```powershell
# API seule (production)
docker compose up -d --build api
# Stack MLflow complète (serveur + trainer + API)
docker compose --profile mlops up -d --build
# Enchaînement pipeline MLOps dans Docker
docker compose --profile mlops run --rm trainer python training/train_mlflow.py
docker compose --profile mlops run --rm trainer python training/lire_runs.py --retenir
docker compose --profile mlops run --rm trainer python registry/register_model.py
docker compose --profile mlops run --rm trainer python registry/exporter_modele.py
docker compose restart api
# Équivalent docker run (volume lecture seule)
docker run -d --name api -p 127.0.0.1:8000:8000 -v "${PWD}/api/model:/app/api/model:ro" smart-factory-api
```

L'image `api` utilise `requirements-api.txt` (`mlflow-skinny`), tourne sous
un utilisateur non root, et embarque un `HEALTHCHECK` sur `/health`. La cible
`training` sert au serveur MLflow (artefacts proxifiés via
`mlflow-artifacts:/`) et au trainer. Le serveur MLflow est accessible sur
`http://127.0.0.1:5000` ; ses données persistent dans le volume `mlflow-data`.

## Partie 6 — CI/CD

### GitHub Actions (`.github/workflows/ci.yml`)

Déclenché sur chaque push et pull request vers `develop` ou `main`.

| Job | Contenu |
| --- | --- |
| `tests` | Python 3.12, `pytest`, `ci/entrainer_ci.py` (contrôle de non-régression) |
| `docker` | Build image `api`, démarrage du conteneur, smoke test `/health` + `/predict` |
| `publish` | Push vers GHCR (`ghcr.io/<owner>/smart-factory-api`) sur push dans `develop` uniquement |

### Jenkins (`Jenkinsfile`)

Pipeline équivalent à GitHub Actions, conçu pour un Jenkins fonctionnant
lui-même dans Docker (accès au daemon via `--volumes-from jenkins`).

| Stage | Contenu |
| --- | --- |
| `Tests` | `python:3.12` via `docker run`, venv CI isolé, cache pip dans le volume Jenkins |
| `Docker smoke test` | Build + démarrage sur le réseau `jenkins_default`, test `/health` et `/predict` |
| `Publish GHCR` | Déclenché uniquement sur `develop`, credentials via `ghcr-credentials` Jenkins |

### Contrôle de non-régression (`ci/entrainer_ci.py`)

Exécuté à chaque run CI : sous-échantillon stratifié de 4 000 lignes,
LogisticRegression et RandomForest allégés, durée < 1 min.

Seuils planchers :

| Métrique | Seuil global | Seuil logreg |
| --- | --- | --- |
| recall | 0,25 | 0,25 |
| f1 | 0,25 | **0,20** (F1 structurellement plafonné à ~0,24 sur données déséquilibrées) |
| pr_auc | 0,20 | 0,20 |

Le script sort en erreur (`SystemExit(1)`) si un seuil n'est pas atteint,
ce qui fait échouer le job CI.

## Conventions Git

- Branches : `develop` (intégration) et `main` (livrables figés) ; une
  branche par partie, fusionnée dans `develop` par pull request.
- Messages : préfixe `Projet : ...`.
- Reproductibilité : `random_state=42` partout, dépendances figées, aucun
  secret dans le dépôt (`.env` ignoré, tokens via secrets GitHub/Jenkins).

## Dépannage rapide

| Symptôme | Solution |
| --- | --- |
| `Colonnes absentes du dataset` | `python data/download_data.py` |
| `ModuleNotFoundError: commun` (notebook) | Ouvrir depuis `notebooks/` |
| `/health` → 503 ou `model_loaded:false` | Vérifier `api/model/model.pkl`, sinon `python registry/exporter_modele.py` puis `docker compose restart api` |
| Erreur de rechargement du modèle | Réinstaller les dépendances figées de `requirements.txt` |
| `Conflict. The container name "/api" is already in use` | `docker rm -f api` ou `docker rename api autre-nom` |
| Port 8000 occupé | Arrêter le conteneur concurrent ou changer le port hôte |
| `Expérience 'maintenance-predictive' introuvable` | `python training/train_mlflow.py` |
| `Aucun run retenu` | `python training/lire_runs.py --retenir` avant `registry/register_model.py` |
| Workflow GitHub Actions ignoré | Vérifier l'extension du fichier (`.yml`, pas `.ylm`) |
| Jenkins : `docker: not found` | Installer le plugin Docker ou monter le socket `/var/run/docker.sock` |
