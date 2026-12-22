# Suivi des expériences avec MLflow (Partie 3)

## Principe

- Expérience MLflow : `maintenance-predictive` (backend SQLite `mlflow.db`, non versionné).
- `training/train_mlflow.py` : 1 run par essai, soit 6 essais (3 modèles × 2 jeux d'hyperparamètres).
  Chaque run enregistre : paramètres, 7 métriques, matrice de confusion, courbe precision-recall
  et le Pipeline complet (prétraitement inclus) avec signature et exemple d'entrée.
- `training/train_autolog.py` : même entraînement avec `mlflow.sklearn.autolog()`, pour comparer
  le suivi manuel (contrôle total de ce qui est enregistré) au suivi automatique (rapide, mais
  il ne calcule que l'accuracy, trompeuse ici).
- `training/lire_runs.py` : tableau comparatif et sélection du meilleur run
  (`--retenir` pose le tag `meilleur_modele=true` dans MLflow).

## Commandes

```bash
python training/train_mlflow.py
python training/train_autolog.py          # variante autolog (comparatif)
python training/lire_runs.py --retenir    # compare et retient le meilleur run
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Résultats (jeu de test : 2 000 lignes dont 68 pannes)

| Modèle | Hyperparamètres | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | n_estimators=100, max_depth=None | 0,688 | 0,647 | **0,667** | 0,963 | **0,740** |
| Random Forest | n_estimators=300, max_depth=10 | 0,531 | 0,750 | 0,622 | 0,962 | 0,696 |
| Gradient Boosting | n_estimators=100, learning_rate=0,1 | 0,326 | 0,868 | 0,474 | 0,966 | 0,670 |
| Gradient Boosting | n_estimators=200, learning_rate=0,05 | 0,324 | 0,868 | 0,472 | 0,967 | 0,660 |
| Régression logistique | C=1,0 | 0,142 | 0,824 | 0,242 | 0,907 | 0,382 |
| Régression logistique | C=0,1 | 0,139 | 0,809 | 0,237 | 0,907 | 0,380 |

Captures de l'interface MLflow : `docs/img/mlflow_runs.png` (liste des runs) et
`docs/img/mlflow_comparaison.png` (comparaison de runs).

## Choix des métriques

Seulement 3,4 % de pannes : l'accuracy est trompeuse (un modèle qui répond toujours
« pas de panne » obtient environ 96,6 %). On suit donc :

- **PR-AUC** (average precision) : critère principal de sélection. Elle ne dépend pas du seuil
  de décision et reste discriminante sur des classes très déséquilibrées ;
- **F1** : départage les modèles au seuil 0,5 ;
- **Recall** : suivi comme métrique métier (une panne manquée coûte cher) ;
- **Precision** : mesure le coût des fausses alertes.

## Modèle retenu : Random Forest (n_estimators=100, max_depth=None)

Il a la meilleure PR-AUC (0,740) et le meilleur F1 (0,667), avec un compromis équilibré :
environ 44 pannes détectées sur 68 pour une vingtaine de fausses alertes. À titre de comparaison,
le Gradient Boosting détecte environ 59 pannes mais déclenche environ 120 fausses alertes, et la
régression logistique environ 340. Le tag `meilleur_modele=true` est posé sur ce run.

## Limites et pistes

- Le test ne contient que 68 pannes : les écarts entre les deux meilleurs modèles restent
  fragiles. Une validation croisée stratifiée sur l'entraînement consoliderait le choix.
- Le modèle est sélectionné sur le jeu de test : l'estimation finale est légèrement optimiste.
- Au seuil 0,5 le rappel du Random Forest est de 0,65. L'API renvoyant la probabilité,
  le seuil pourra être abaissé pour détecter davantage de pannes.
