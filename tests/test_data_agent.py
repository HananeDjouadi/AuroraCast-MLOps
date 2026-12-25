"""Vérifie les décisions de l'agent Données, sans base et sans rien télécharger."""
from agents import data_agent

KP_VIEUX = {"nom": "Kp", "detail": "dernière donnée il y a 29 h", "reparable": True, "conseil": "voir le GFZ"}
DIRECT_COUPE = {"nom": "vent solaire en direct", "detail": "dernière donnée il y a 5 h",
                "reparable": False, "conseil": "relancer Docker"}


def lancer(monkeypatch, controles):
    """Lance l'agent avec de faux contrôles. Renvoie son statut et le nombre de réparations."""
    suite = iter(controles)
    reparations = []

    def faux_controler(state):
        return {"problemes": next(suite)}

    def faux_reparer(state):
        reparations.append(1)
        return {"repare": True}

    # LangGraph utilise le nom des fonctions comme nom des étapes
    faux_controler.__name__ = "controler"
    faux_reparer.__name__ = "reparer"
    monkeypatch.setattr(data_agent, "controler", faux_controler)
    monkeypatch.setattr(data_agent, "reparer", faux_reparer)
    return data_agent.build_agent().invoke({})["statut"], len(reparations)


def test_tout_va_bien(monkeypatch):
    # Aucun problème : pas de réparation
    assert lancer(monkeypatch, [[]]) == ("ok", 0)


def test_reparation_reussie(monkeypatch):
    # Le Kp est trop vieux, l'agent répare, et le 2e contrôle est bon
    assert lancer(monkeypatch, [[KP_VIEUX], []]) == ("ok", 1)


def test_reparation_ratee_une_seule_fois(monkeypatch):
    # Le Kp est toujours vieux après la réparation : alerte, sans réparer en boucle
    assert lancer(monkeypatch, [[KP_VIEUX], [KP_VIEUX]]) == ("alerte", 1)


def test_direct_coupe(monkeypatch):
    # L'agent ne peut pas rallumer Docker : alerte tout de suite
    assert lancer(monkeypatch, [[DIRECT_COUPE]]) == ("alerte", 0)