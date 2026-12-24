"""Boîte à outils commune au cours WM (world models et JEPA, v2).

1. Affichage des diagrammes interactifs du site (affiche inline + lien vers l'animation en ligne).
2. Les mesures réelles faites sur le modèle LeWM pré-entraîné publié par ses auteurs, pour ne jamais
   présenter de chiffres inventés : chargées depuis resultats_reels/ (rapports d'évaluation d'origine).
3. Affichage, graines, résultats pré-calculés.
"""
import base64
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_RESULTATS = os.path.join(ICI, "resultats")
DOSSIER_REELS = os.path.join(ICI, "resultats_reels")
POSTERS = os.path.join(ICI, "web", "posters")   # affiches v2 (français, chiffres vérifiés), voir web/
URL_DIAGRAMMES = "https://cogspace.org/resources/world_models/diagrams/"

COULEURS = {
    "encodeur": "#633188",     # violet du site
    "predicteur": "#e07b39",
    "cible": "#1f9e89",
    "reel": "#222222",          # observation réelle, vérité terrain
    "imagine": "#3b6fb6",       # prédiction dans l'espace latent
    "accent": "#c0392b",
    "neutre": "#7f7f7f",
}
PALETTE = ["#633188", "#e07b39", "#1f9e89", "#3b6fb6", "#c0392b", "#8c6d31"]


def style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.titlesize": 11,
        "legend.frameon": False,
    })


def fixer_graines(graine=0):
    """Fixe la graine de NumPy et, si PyTorch est déjà importé, celle de PyTorch (limité à 1 cœur)."""
    np.random.seed(graine)
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        torch.manual_seed(graine)
        torch.set_num_threads(1)


def montrer_diagramme(nom, legende=""):
    """Affiche l'affiche statique d'un diagramme du site et un lien vers sa version animée en ligne.

    Diagrammes disponibles en ligne : canonical_loop, collapse, comparison_radar, lewm_architecture,
    loss_location, pixels_vs_state, real_vs_imagined. Affiches statiques : canonical_loop,
    lewm_architecture, loss_location, real_vs_imagined.
    """
    from IPython.display import HTML, display
    affiche = os.path.join(POSTERS, f"{nom}.png")
    if os.path.exists(affiche):
        b64 = base64.b64encode(open(affiche, "rb").read()).decode("ascii")
        display(HTML(f'<img src="data:image/png;base64,{b64}" alt="{legende}" '
                     'style="display:block;width:100%;max-width:1040px;margin:0 auto;border-radius:12px">'))
    display(HTML(f'<p style="margin:.4em 0 1.2em"><a href="{URL_DIAGRAMMES}{nom}.html" target="_blank" '
                 f'rel="noopener">Ouvrir l\'animation interactive</a>'
                 + (f' : {legende}' if legende else "") + "</p>"))


def charger_reel(nom):
    """Charge un rapport de mesure réelle sur LeWM (voir resultats_reels/SOURCE.md)."""
    with open(os.path.join(DOSSIER_REELS, nom + ".json"), encoding="utf-8") as f:
        return json.load(f)


def resultat_ou_calcul(nom, fonction, reentrainer=False):
    """Charge resultats/<nom>.json s'il existe, sinon exécute fonction() et l'enregistre."""
    chemin = os.path.join(DOSSIER_RESULTATS, nom + ".json")
    if os.path.exists(chemin) and not reentrainer:
        with open(chemin, encoding="utf-8") as f:
            contenu = json.load(f)
        return contenu["resultat"], {"charge": True, "duree_s": contenu["duree_s"], "coeurs": contenu.get("coeurs", 1)}
    t0 = time.time()
    resultat = fonction()
    duree = round(time.time() - t0, 1)
    coeurs = sys.modules["torch"].get_num_threads() if "torch" in sys.modules else 1
    os.makedirs(DOSSIER_RESULTATS, exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump({"duree_s": duree, "coeurs": coeurs, "resultat": resultat}, f, ensure_ascii=False)
    # Même forme qu'au rechargement : clés de dictionnaire en chaînes, tuples en listes.
    resultat = json.loads(json.dumps(resultat, ensure_ascii=False))
    return resultat, {"charge": False, "duree_s": duree, "coeurs": coeurs}


def annoncer(infos):
    d = infos["duree_s"]
    duree = f"{d:.0f} s" if d < 60 else f"{d / 60:.1f} min"
    coeurs = "1 cœur" if infos.get("coeurs", 1) == 1 else f"{infos['coeurs']} cœurs"
    if infos["charge"]:
        return f"Résultats pré-calculés chargés (calcul d'origine : {duree} sur {coeurs} de CPU)."
    return f"Calcul effectué en {duree} sur {coeurs} de CPU."
