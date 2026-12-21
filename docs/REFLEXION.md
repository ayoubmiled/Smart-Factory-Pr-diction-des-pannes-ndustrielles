# Réflexion MLOps — Maintenance prédictive (AI4I 2020)

## Contexte et objectif

Prédire la variable binaire `machine_failure` (1 = panne) à partir des
seules mesures disponibles **avant** l'incident : température de l'air,
température du processus, vitesse de rotation, couple, usure de l'outil et
type de produit (L/M/H). Le dataset AI4I 2020 contient 10 000 lignes, dont
environ 3,4 % de pannes : le problème est un problème de classification
binaire fortement déséquilibrée.

## Choix de données (et surtout ce qu'on écarte)

- `udi` et `product_id` sont des identifiants : aucune valeur explicative,
  et un risque de mémorisation (le modèle apprendrait des numéros de série).
  Supprimés.
- `twf`, `hdf`, `pwf`, `osf`, `rnf` décrivent la **cause détaillée** de la
  panne. Les utiliser comme features serait une fuite de données
  (data leakage) : elles sont remplies au moment de la panne et ne sont pas
  connaissables en production au moment où l'on prédit. Un modèle qui les
  inclut obtient des métriques quasi parfaites en test et s'effondre en
  conditions réelles. Elles servent uniquement à l'exploration (comprendre
  quels modes de défaillance dominent), jamais à l'entraînement.
- Renommage des colonnes (`air_temp`, `process_temp`, `rot_speed`,
  `torque`, `tool_wear`, `type`) : noms valides partout (sklearn, MLflow,
  FastAPI), sans crochets ni espaces.

## Prétraitement

- Split train/test 80/20 **stratifié** (`stratify=y`, `random_state=42`) :
  sans stratification, le test pourrait contenir trop peu de pannes pour
  évaluer le rappel.
- Un seul `Pipeline` scikit-learn embarquant `StandardScaler` (variables
  numériques) et `OneHotEncoder` (variable `type`). Conséquence : le modèle
  MLflow loggé accepte des données **brutes**, et l'API FastAPI n'a aucun
  prétraitement à répliquer — suppression d'une source classique d'écart
  entraînement/inférence (training-serving skew).

## Gestion du déséquilibre

- `class_weight="balanced"` pour la régression logistique et le random
  forest.
- Le gradient boosting de sklearn n'accepte pas `class_weight` : on utilise
  des `sample_weight` équilibrés équivalents.
- Aucun sur-échantillonnage (SMOTE) à ce stade : les gains sur ce dataset
  sont modestes face à l'ajout de complexité et au risque de sur-apprentissage
  de la classe rare. À réévaluer proprement avec une validation croisée
  stratifiée.

## Choix des modèles (au moins 3, au moins 2 jeux d'hyperparamètres chacun)

| Modèle | Jeux testés | Motif |
| --- | --- | --- |
| LogisticRegression | C=0.1 ; C=1.0 | baseline interprétable, rapidement entraînée, calibration naturelle des probabilités |
| RandomForestClassifier | (100, depth=None) ; (300, depth=10) | non-linéarités et interactions sans prétraitement lourd, tolère le bruit |
| GradientBoostingClassifier | (100, lr=0.1) ; (200, lr=0.05) | souvent le meilleur compromis precision/recall sur tabulaire |

## Pourquoi ces métriques

L'accuracy est trompeuse ici : prédire « tout va bien » en permanence
donne ~96,6 % d'accuracy tout en ratant 100 % des pannes. Nous suivons donc :

- **recall (classe panne)** : prioritaire. Une panne non détectée signifie
  une ligne de production arrêtée, des réparations non planifiées, voire des
  dégâts matériels ou des risques pour les opérateurs ; une fausse alarme
  coûte une inspection, c'est-à-dire bien moins cher.
- **precision** : à surveiller pour que le recall ne soit pas acheté par un
  déluge de fausses alarmes qui éroderait la confiance des équipes de
  maintenance.
- **F1-score** : compromis des deux, utilisé comme critère de tri des runs.
- **ROC-AUC** : qualité globale du score, mais trop optimiste sur classes
  très déséquilibrées.
- **PR-AUC (average precision)** : plus discriminante que ROC-AUC quand la
  classe positive est rare ; c'est notre seconde métrique de référence.
- Matrice de confusion en artefact PNG : lecture immédiate des faux
  négatifs (pannes ratées), notre erreur la plus coûteuse.

## Résultats mesurés (test 20 % stratifié, seuil 0.5, random_state=42)

| Essai | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| rf (300 arbres, depth=10) | 0,976 | 0,661 | 0,603 | **0,631** | 0,963 | 0,677 |
| rf (100 arbres, depth=None) | 0,980 | 0,967 | 0,427 | 0,592 | 0,964 | **0,764** |
| gb (100, lr=0.1) | 0,935 | 0,326 | **0,868** | 0,474 | 0,966 | 0,670 |
| gb (200, lr=0.05) | 0,934 | 0,324 | 0,868 | 0,472 | 0,967 | 0,660 |
| logreg (C=1.0) | 0,825 | 0,142 | 0,824 | 0,242 | 0,907 | 0,382 |
| logreg (C=0.1) | 0,823 | 0,139 | 0,809 | 0,237 | 0,907 | 0,380 |

Lecture des résultats :

- le random forest borné (depth=10) donne le meilleur F1 (0,63) avec un
  compromis precision 0,66 / recall 0,60 : matrice de confusion
  21 fausses alarmes et 27 pannes ratées sur 2 000 lignes de test ;
- le random forest non borné maximise la PR-AUC (0,76) et la precision
  (0,97) mais rate plus de la moitié des pannes (recall 0,43) : inadapté à
  notre priorité métier au seuil 0.5 ;
- le gradient boosting offre le meilleur recall (0,87) au prix de beaucoup
  de fausses alarmes (precision 0,33) : bon candidat pour un ajustement du
  seuil de décision sur la courbe precision-recall ;
- la régression logistique confirme sa fonction de baseline linéaire :
  recall honorable grâce à la pondération, mais PR-AUC ~0,38.

Conclusion provisoire : retenir le random forest borné pour le meilleur F1,
et garder le gradient boosting comme challenger à seuil abaissé. Le choix
final entre les deux sera tranché avec la validation croisée stratifiée et
la matrice de coûts métier (Partie 3 et suivantes).

## Suivi MLflow et CI (Parties 3 et 6, hors périmètre de ce livrable)

L'expérience `maintenance-predictive` (un run par couple modèle/hyperparamètres,
params + métriques + modèle + matrice de confusion en artefact) et la
comparaison des runs seront mises en place dans la Partie 3 ; `ci/entrainer_ci.py`
servira de contrôle de non-régression en Partie 6. Ce document sera complété
avec le `run_id` retenu à ce moment-là.

## Limites actuelles

- Sélection modèle/hyperparamètres effectuée une seule fois sur le test
  final : le ranking devrait passer par une validation croisée stratifiée
  (RepeatedStratifiedKFold) pour limiter la variance, surtout pour la
  classe rare.
- Seuil de décision fixé à 0,5 alors que la métrique métier privilégie le
  recall : le seuil devrait être choisi sur la courbe precision-recall
  (ex. plus petit seuil gardant precision >= 0,30) et exposé dans l'API.
- Pas d'analyse des coûts réels (matrice de coûts explicite), pas de
  calibration des probabilités vérifiée, pas de suivi de dérive des données.
- Le dataset est synthétique et statique : aucune contrainte temporelle,
  donc pas de validation « temporelle » réaliste.

## Pistes d'amélioration

1. Feature engineering métier : écart de température
   (`process_temp - air_temp`), puissance mécanique
   (`torque * rot_speed`), usure relative au type de produit, puis
   sélection de features.
2. Validation croisée stratifiée + `GridSearchCV`/`Optuna` ciblant
   directement le recall ou le F1, et ajustement du seuil de décision.
3. XGBoost/LightGBM avec `scale_pos_weight` pour comparer au gradient
   boosting sklearn, et calibration (`CalibratedClassifierCV`).
4. Équilibrage par SMOTE/undersampling évalué honnêtement en CV.
5. MLflow Model Registry : promouvoir le meilleur run en `Production`,
   charger ce modèle dans l'API FastAPI (Partie 2), tests pytest/httpx sur
   le contrat de prédiction.
6. CI/CD : `ci/entrainer_ci.py` comme contrôle de non-régression
   (seuils planchers recall/F1/PR-AUC) à chaque push.
7. Monitoring futur : drift des features ( evidently ou PSI), suivi des
   taux de faux négatifs en production, réentraînement planifié.
