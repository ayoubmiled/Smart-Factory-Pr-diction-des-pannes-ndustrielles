# Smart Factory — Prédiction des pannes industrielles

Projet MLOps (École Polytechnique de Sousse, module MLOps) : prédire la
panne d'une machine industrielle à partir de ses mesures de fonctionnement,
du notebook d'exploration jusqu'à l'API servie dans Docker.

- **Cible** : `machine_failure`, classification binaire (0 = machine OK,
  1 = panne).
- **Dataset** : AI4I 2020 Predictive Maintenance (UCI Machine Learning
  Repository, id 601), 10 000 lignes, ~3,4 % de pannes : classes très
  déséquilibrées.
- **Features utilisées en production** : `type` (L/M/H), `air_temp`,
  `process_temp`, `rot_speed`, `torque`, `tool_wear`.

## Organisation du projet (livrables successifs)

| Partie | Contenu | État |
| --- | --- | --- |
| 1. Modèle | préparation des données, notebook d'exploration, comparaison de modèles | **livrée** |
| 2. API | service de prédiction FastAPI + tests pytest/httpx | **livrée** |
| 3. Suivi MLflow | runs, métriques, modèles, comparaison et sélection des essais | **livrée** |
| 4. Registry + Docker | promotion du champion, export, image et compose | **livrée** |
| 5. Monitoring | dérive des données, qualité en production | à venir |
| 6. CI/CD | GitHub Actions | à venir |

## Structure du dépôt

```
projet-maintenance/
├── README.md
├── .gitignore / .dockerignore
├── Dockerfile                 # cibles api (production) et training
├── docker-compose.yml         # api ; profile "mlops" : mlflow + trainer
├── requirements.txt           # entraînement / registry (versions figées)
├── requirements-api.txt       # image API légère (mlflow-skinny)
├── requirements-dev.txt       # pytest, httpx, ruff
├── pytest.ini
├── data/
│   ├── download_data.py       # prépare data/maintenance_data.csv
│   ├── ai4i2020.csv           # CSV brut (source)
│   └── maintenance_data.csv   # dataset préparé (colonnes renommées)
├── notebooks/
│   ├── maintenance_model.ipynb   # exploration + comparaison des modèles
│   └── figures/                  # matrices de confusion, courbes PR
├── training/
│   ├── commun.py             # fonctions partagées (données, pipeline, métriques)
│   ├── train_mlflow.py       # entraînement suivi par MLflow (runs explicites)
│   ├── train_autolog.py      # variante avec mlflow.sklearn.autolog
│   └── lire_runs.py          # comparatif des runs + tag du meilleur (--retenir)
├── registry/
│   ├── config_registry.py    # constantes (nom du modèle, alias champion)
│   ├── register_model.py     # enregistre le run retenu dans le registry
│   ├── exporter_modele.py    # exporte le champion dans api/model/
│   └── load_champion.py      # recharge le champion depuis le registry
├── api/
│   ├── app.py                # FastAPI : /health, /predict (validation pydantic)
│   └── model/                # modèle MLflow exporté (chargé par l'API)
├── tests/
│   └── test_api.py           # pytest : health, predict, validations 422/503
├── ci/
│   └── entrainer_ci.py       # entraînement léger (< 1 min) pour GitHub Actions
└── docs/
    ├── REFLEXION.md          # choix, métriques, limites, pistes
    ├── MLFLOW.md              # suivi des expériences (Partie 3)
    └── img/                   # captures de l'UI MLflow
```

## Installation

Python 3.12 (version de l'image Docker `python:3.12-slim`). Les dépendances
sont figées dans `requirements.txt` : un modèle picklé se recharge mal avec
une autre version de scikit-learn, ce pinning garantit la reproductibilité
entre entraînement, registry, tests et API.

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
via `ucimlrepo` (id=601). `training/commun.py` centralise la logique partagée
(chargement, renommage, split stratifié, Pipeline, catalogue de modèles,
métriques) ; le notebook l'importe pour éviter toute duplication.

Décisions structurantes (justifications complètes dans `docs/REFLEXION.md`) :

- identifiants `udi`/`product_id` supprimés : aucune valeur explicative ;
- `twf/hdf/pwf/osf/rnf` exclus des features : fuite de données — ce sont
  les causes détaillées de la panne, remplies au moment de l'incident et
  inconnues au moment où l'on prédit ;
- split 80/20 stratifié (`stratify=y`, `random_state=42`) ;
- Pipeline unique `OneHotEncoder(type)` + `StandardScaler(numériques)` +
  classifieur : le modèle accepte les données brutes, l'API n'a aucun
  prétraitement à répliquer (pas d'écart entraînement/inférence) ;
- colonnes numériques castées en `float64` : la signature MLflow décrit des
  doubles, l'API reçoit des décimales sans erreur de schéma ;
- déséquilibre géré par `class_weight="balanced"` (ou `sample_weight`
  équilibrés pour le gradient boosting) ;
- 3 familles comparées × 2 jeux d'hyperparamètres : LogisticRegression,
  RandomForestClassifier, GradientBoostingClassifier ;
- métriques : precision, recall, F1, ROC-AUC, PR-AUC (average precision),
  matrices de confusion. Le **recall de la classe « panne » est prioritaire** :
  une panne non détectée coûte un arrêt non planifié, une fausse alarme
  coûte une inspection.

## Partie 3 — Suivi MLflow

```powershell
python training/train_mlflow.py            # 6 runs explicites (params, 7 métriques, modèle, artefacts PNG)
python training/train_autolog.py           # variante autolog (comparatif manuel/automatique)
python training/lire_runs.py                # tableau comparatif trié par PR-AUC
python training/lire_runs.py --sort f1 --variante toutes
python training/lire_runs.py --retenir      # pose le tag meilleur_modele=true sur le meilleur run
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

`docs/MLFLOW.md` contient le tableau complet des résultats, la justification
des métriques (accuracy trompeuse à ~3,4 % de pannes) et les captures de
l'interface (`docs/img/`). Modèle retenu : **Random Forest
(n_estimators=100, max_depth=None)** — meilleure PR-AUC (0,740) et meilleur
F1 (0,667), avec environ 44 pannes détectées sur 68 pour une vingtaine de
fausses alertes. L'API renvoyant la probabilité, le seuil reste abaisssable
côté métier (`SEUIL_DECISION`).

## Partie 2 — API FastAPI

L'application `api/app.py` charge le Pipeline complet exporté dans
`api/model/` et expose deux routes : `/health` (statut + modèle chargé, 503
sinon) et `/predict`. La requête est validée par pydantic : `type` limité à
L/M/H, bornes strictes sur chaque mesure, champ inconnu refusé
(`extra="forbid"`), erreurs 422 exploitables par les tests.

Lancement local et tests :

```powershell
uvicorn api.app:app --port 8000        # charge api/model/ par défaut
pytest                                   # tests API (health, predict, validations)
```

Exemple d'appel :

```powershell
$corps = @{type="L"; air_temp=298.1; process_temp=308.6; rot_speed=1551; torque=42.8; tool_wear=0} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -Body $corps -ContentType 'application/json'
# -> {"failure":0,"probability":0.0,"seuil":0.5}
```

## Partie 4 — Registry et Docker

Promotion du champion (depuis le run tagué en Partie 3) :

```powershell
python registry/register_model.py     # enregistre "smart-factory-failure", alias champion
python registry/load_champion.py      # recharge via models:/smart-factory-failure@champion
python registry/exporter_modele.py    # copie le champion dans api/model/ (rechargement testé)
```

`mlflow.db` n'est pas versionné : l'export dans `api/model/` est ce qui rend
l'API autonome hors de la machine d'entraînement.

Conteneurisation :

```powershell
docker compose up -d --build api                       # API seule sur 127.0.0.1:8000
docker compose --profile mlops up -d --build           # + serveur MLflow (5000) et trainer
docker compose logs -f api
```

Équivalent en `docker run` (volume du modèle en lecture seule) :

```powershell
docker run -d --name api -p 127.0.0.1:8000:8000 -v "${PWD}/api/model:/app/api/model:ro" smart-factory-api
```

L'image `api` (cible du `Dockerfile`) n'embarque que le strict nécessaire
(`requirements-api.txt`, avec `mlflow-skinny`), tourne sous un utilisateur
non root et embarque un `HEALTHCHECK` sur `/health`. La cible `training`
sert au serveur MLflow et au trainer du profile `mlops`.

## Conventions Git

- Branches : `develop` (intégration) et `main` (livrables figés) ; une
  branche par partie (`projet-modele`, `projet-api`...), fusionnée dans
  `develop` par pull request.
- Messages de commit : préfixe « Projet : ... ».
- Reproductibilité : `random_state=42` partout, versions figées, aucun
  secret dans le dépôt (`.env` ignoré).

## Dépannage rapide

- `Colonnes absentes du dataset : [...]` — lancer
  `python data/download_data.py` d'abord.
- Notebook : `ModuleNotFoundError: commun` — l'ouvrir depuis `notebooks/`
  (la première cellule ajoute `training/` au chemin).
- `/health` en 503 ou `model_loaded:false` — vérifier que `api/model/`
  contient bien `model.pkl` et `MLmodel` (sinon
  `python registry/exporter_modele.py`), puis relancer le conteneur.
- Échec de rechargement du modèle (`mlflow.sklearn.load_model`) — versions
  de scikit-learn/cloudpickle différentes de celles de `requirements.txt` :
  réinstaller les versions figées.
- Docker `Conflict. The container name "/api" is already in use` — un
  conteneur homonyme existe déjà : `docker rm -f api` (ou `docker rename api
  autre-nom` pour le conserver) avant de relancer.
- Port 8000 occupé — un autre conteneur le mappe (ex. ancien projet churn) :
  le relancer sur un autre port ou arrêter l'API courante.
- `Expérience 'maintenance-predictive' introuvable` — lancer d'abord
  `python training/train_mlflow.py`.
- `Aucun run retenu` — lancer `python training/lire_runs.py --retenir`
  avant `registry/register_model.py`.
