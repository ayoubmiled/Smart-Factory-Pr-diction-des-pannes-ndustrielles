"""Tests de l'API de prédiction des pannes (Partie 4).

Le modèle chargé est celui exporté dans api/model/. Les tests couvrent :
- /health (modèle chargé, puis modèle absent) ;
- /predict sur des cas valides (machine normale, machine à risque) ;
- la validation des entrées (type, champs manquants, bornes, champ inconnu) ;
- la configuration du seuil de décision.

Lancement : pytest -v
"""

import pytest
from fastapi.testclient import TestClient

import api.app as api_module

# Machine en fonctionnement normal : probabilité de panne proche de 0.
MACHINE_NORMALE = {
    "type": "L",
    "air_temp": 298.1,
    "process_temp": 308.6,
    "rot_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
}

# Outil très usé et couple élevé : probabilité de panne proche de 0,91.
MACHINE_A_RISQUE = {
    "type": "L",
    "air_temp": 300,
    "process_temp": 310,
    "rot_speed": 1300,
    "torque": 65,
    "tool_wear": 230,
}


@pytest.fixture(scope="module")
def client():
    """Un seul chargement du modèle pour tout le module de tests."""
    with TestClient(api_module.app) as c:
        yield c


def champs_en_erreur(reponse) -> set[str]:
    """Noms des champs rejetés dans une réponse 422 de FastAPI."""
    return {erreur["loc"][-1] for erreur in reponse.json()["detail"]}


# --- /health -----------------------------------------------------------

def test_health_modele_charge(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok", "model_loaded": True}


def test_health_503_sans_modele(monkeypatch, tmp_path):
    """Sans modèle, le service démarre mais /health et /predict répondent 503."""
    # Le lifespan écrase app.state.modele sur l'application partagée par tous
    # les tests : on sauvegarde l'état puis on le restaure à la fin.
    modele_initial = getattr(api_module.app.state, "modele", None)
    monkeypatch.setattr(api_module, "DOSSIER_MODELE", tmp_path / "absent")
    try:
        with TestClient(api_module.app) as client_sans_modele:
            reponse = client_sans_modele.get("/health")
            assert reponse.status_code == 503
            assert reponse.json()["detail"]["model_loaded"] is False
            # /predict refuse aussi proprement, sans erreur 500.
            assert client_sans_modele.post("/predict", json=MACHINE_NORMALE).status_code == 503
    finally:
        api_module.app.state.modele = modele_initial


# --- /predict : cas valides -------------------------------------------

def test_predict_machine_normale(client):
    reponse = client.post("/predict", json=MACHINE_NORMALE)
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["failure"] == 0
    assert corps["probability"] < 0.1


def test_predict_machine_a_risque(client):
    reponse = client.post("/predict", json=MACHINE_A_RISQUE)
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["failure"] == 1
    assert corps["probability"] > 0.5


def test_predict_format_de_la_reponse(client):
    corps = client.post("/predict", json=MACHINE_A_RISQUE).json()
    assert set(corps) == {"failure", "probability", "seuil"}
    assert corps["failure"] in (0, 1)
    assert 0.0 <= corps["probability"] <= 1.0


@pytest.mark.parametrize("type_produit", ["L", "M", "H"])
def test_predict_accepte_les_trois_types(client, type_produit):
    reponse = client.post("/predict", json={**MACHINE_NORMALE, "type": type_produit})
    assert reponse.status_code == 200
    assert 0.0 <= reponse.json()["probability"] <= 1.0


def test_predict_seuil_configurable(client, monkeypatch):
    """Avec un seuil à 0,99, la machine à risque (proba ~0,91) n'est plus annoncée."""
    monkeypatch.setattr(api_module, "SEUIL", 0.99)
    corps = client.post("/predict", json=MACHINE_A_RISQUE).json()
    assert corps["failure"] == 0
    assert corps["seuil"] == 0.99
    assert corps["probability"] > 0.5


# --- /predict : validation des entrées ---------------------------------

def test_predict_type_invalide(client):
    reponse = client.post("/predict", json={**MACHINE_NORMALE, "type": "X"})
    assert reponse.status_code == 422
    assert champs_en_erreur(reponse) == {"type"}


def test_predict_champs_manquants(client):
    reponse = client.post("/predict", json={"type": "L", "air_temp": 300})
    assert reponse.status_code == 422
    assert champs_en_erreur(reponse) == {
        "process_temp", "rot_speed", "torque", "tool_wear"
    }


def test_predict_usure_negative(client):
    reponse = client.post("/predict", json={**MACHINE_NORMALE, "tool_wear": -5})
    assert reponse.status_code == 422
    assert champs_en_erreur(reponse) == {"tool_wear"}


def test_predict_vitesse_nulle(client):
    reponse = client.post("/predict", json={**MACHINE_NORMALE, "rot_speed": 0})
    assert reponse.status_code == 422
    assert champs_en_erreur(reponse) == {"rot_speed"}


def test_predict_valeur_non_numerique(client):
    reponse = client.post("/predict", json={**MACHINE_NORMALE, "air_temp": "chaud"})
    assert reponse.status_code == 422
    assert champs_en_erreur(reponse) == {"air_temp"}


def test_predict_champ_inconnu_refuse(client):
    reponse = client.post("/predict", json={**MACHINE_NORMALE, "vibration": 1.2})
    assert reponse.status_code == 422
    assert champs_en_erreur(reponse) == {"vibration"}


def test_predict_corps_vide(client):
    assert client.post("/predict").status_code == 422
