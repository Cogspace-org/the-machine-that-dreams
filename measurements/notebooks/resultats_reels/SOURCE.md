# Mesures réelles sur LeWM

Rapports d'évaluation d'origine, obtenus avec le modèle LeWM pré-entraîné publié par ses auteurs (code
publié sous licence MIT), évalué sur CPU. Le cours les lit avec `wm_utils.charger_reel`.

| Fichier | Contenu |
|---|---|
| `eval_pusht.json` | planification CEM réduite (100 échantillons, 15 itérations) sur PushT : 9 réussites sur **10 épisodes** |
| `eval_tworoom.json` | même protocole sur Two-Room : 8 réussites sur **10 épisodes** |
| `decodeur_lineaire.json` | sonde linéaire latent → position sur PushT : R² de test 0,46 |

Précautions :
- 10 épisodes seulement : l'intervalle de confiance à 95 % autour de 90 % va d'environ 55 % à 100 %.
  Il est donné à chaque usage.
- Le R² du décodeur linéaire dépend fortement du protocole de la sonde ; une autre version du même
  script donnait une valeur nettement plus haute. Le cours ne cite pas ce chiffre sans cette réserve.
- Architecture comptée sur le code publié : 18 034 478 paramètres (encodeur ViT-Tiny 5 501 376,
  prédicteur 10 791 360, deux projecteurs MLP 192 → 2 048 → 192, encodeur d'action) ; latent de
  dimension 192 ; perte : écart quadratique moyen entre latent prédit et latent cible, plus SIGReg
  (λ = 0,09 dans le code, 0,1 dans l'article). Aucun arrêt du gradient sur la cible : c'est SIGReg
  seul qui empêche l'effondrement.
