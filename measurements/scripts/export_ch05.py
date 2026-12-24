"""Export the data of chapter 05 (Planning with CEM) for the WM course website.

Run with Python 3.11 (numpy, scipy, torch, nbformat):

    python scripts/export_ch05.py

What it does
1. Re-executes, in order, every code cell of the executed notebook notebooks/05_cem_planning.ipynb
   (world, small JEPA of chapter 04 reloaded from resultats/04_mini_jepa.pt, distance maps, one CEM
   decision, the 500 cached episodes of resultats/05_episodes.json, the failure analysis, the real LeWM
   measurements) on one CPU core, and stops unless each printed output is identical to the stored one.
   The only exception is the wall-clock time of one decision (cell 16), which is masked before comparing.
2. Reads the variables of those cells (latents of the grid positions, the CEM journal, the episodes) and
   computes the arrays the figures need with the notebook's own functions.
3. Parses the verified numbers of the exercise solutions (markdown) and of the WM 04 notebook that this
   chapter quotes, and checks them against outputs where possible.
4. Writes data/ch05.json and scripts/fixtures/ch05_check.json (arrays used only by
   scripts/check_ch05.ts to test the TypeScript code of the figures).

Nothing is typed by hand from the notebook: every value is computed by the re-executed cells or parsed.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exportlib import Exporter, r, wilson, REELS, WM, sha256  # noqa: E402

ex = Exporter("05", "05_cem_planning.ipynb")
check = ex.check


def num(text):
    """French decimal string to float: '0,38' -> 0.38, '10 000' -> 10000."""
    return float(text.replace("\u202f", "").replace("\u00a0", "").replace(" ", "").replace(",", "."))


# --------------------------------------------------------------------------- 1. re-execute the notebook
ns = ex.run(["from scipy.sparse.csgraph import dijkstra", "def pas_monde(", "class MiniJEPA(",
             'modele.load_state_dict(torch.load("resultats/04_mini_jepa.pt"))',
             "depart, but, teinte = np.array([7.0, 12.0])", "PAS_GRILLE = 0.25", "def latents_grille(",
             "def cem(cout, H=10"])
import torch  # noqa: E402  (imported by the notebook cells; same module)

check(torch.get_num_threads() == 1, "PyTorch limited to one CPU core")
cell_ex = ex.find_cell("depart, but, teinte = np.array([7.0, 12.0])")

# cell 16: one CEM decision. Masked before comparing: the wall-clock time of the decision in its last printed
# line ("une décision : 10000 pas imaginés, 0.7 s sur 1 cœur"), which depends on the machine.
i16 = ex.find_cell("plan = cem(cout_imagine(images, actions, z_but)")
timing = re.compile(r"(une décision : \d+ pas imaginés, )[\d.]+( s sur 1 cœur)")
out16 = ex.exec_code(ex.source(i16), f"cell {i16} (one decision)", compare_with=i16,
                     normalize=lambda t: timing.sub(r"\1T\2", t))
stored16 = ex.stored_stream(i16)
stored_seconds = float(timing.search(stored16).group(0).split(", ")[1].split(" s")[0])
journal, plan_retenu = ns["journal"], ns["plan"]
reel_decision = [np.asarray(p, float) for p in ns["reel"]]
imagine_decision = np.asarray(ns["imagine"], float)

ns = ex.run(["def simuler(p, plans):", "def tirer_episodes(", "TRANCHES = [(0, 6)", "def fin(nom, k):",
             "def contre_mur(p):", 'for tache, fichier in [("PushT", "eval_pusht")'])

# --------------------------------------------------------------------------- 2. the world and the model
POSITIONS, GRILLE, NG, LIBRE = ns["POSITIONS"], ns["GRILLE"], int(ns["NG"]), ns["LIBRE"]
check(len(POSITIONS) == 6205 and NG == 85, "grid of 6,205 free positions spaced 0.25 pixel (85 x 85 nodes)")
modele = ns["modele"]
n_params = sum(p.numel() for p in modele.parameters())
source_md = open(os.path.join(REELS, "SOURCE.md"), encoding="utf-8").read()
m = re.search(r"(\d{1,3}(?:[ \u00a0\u202f]\d{3})+) paramètres", source_md)
lewm_total = int(re.sub(r"\D", "", m.group(1)))
check(lewm_total == 18034478 and n_params == 227632, "LeWM 18,034,478 parameters (SOURCE.md), small JEPA 227,632 (cell 5)")
check(round(lewm_total / n_params) == 79 and "79 fois plus gros" in ex.markdown("Réglages : 100 candidats"),
      "LeWM is 79 times larger (computed; stated in the CEM section)")

md18 = ex.markdown("## 5. Commande prédictive")
drift = re.search(r"de (\d+(?:,\d+)?) pixel au premier pas et de (\d+(?:,\d+)?) pixel au quinzième", md18)
check(drift is not None, "imagination drift quoted from chapter 04 found")
drift_first, drift_15 = num(drift.group(1)), num(drift.group(2))
import nbformat  # noqa: E402

nb04 = nbformat.read(os.path.join(WM, "04_training_loop.ipynb"), as_version=4)
out04 = "".join(o.text for c in nb04.cells if c.cell_type == "code" for o in c.get("outputs", [])
                if o.output_type == "stream" and "écart de position" in o.text)
check(f" 1 pas : erreur relative" in out04 and f"écart de position {drift_first:.2f} px" in out04
      and f"écart de position {drift_15:.2f} px" in out04,
      "drift 0.18 and 0.88 pixel equal the stored output of the chapter 04 notebook")

lewm_predictor = int(re.sub(r"\D", "", re.search(r"prédicteur (\d{1,3}(?:[   ]\d{3})+)", source_md).group(1)))
lewm_latent = int(re.search(r"latent de\s+dimension (\d+)", source_md).group(1))
out04_params = "".join(o.text for c in nb04.cells if c.cell_type == "code" for o in c.get("outputs", [])
                       if o.output_type == "stream" and "prédicteur (blocs et couches d'entrée)" in o.text)
m = re.search(r"prédicteur \(blocs et couches d'entrée\)\s+(\d{1,3}(?:[   ]\d{3})*)", out04_params)
mini_predictor = int(re.sub(r"\D", "", m.group(1)))
check(lewm_predictor == 10791360 and lewm_latent == 192 and mini_predictor == 150656
      and "227 632" in out04_params.replace(" ", " ").replace(" ", " "),
      "predictors: LeWM 10,791,360 (SOURCE.md), small JEPA 150,656 (chapter 04 output); LeWM latent 192")
world = {
    "lewmPredictor": lewm_predictor, "miniPredictor": mini_predictor, "lewmLatent": lewm_latent,
    "size": int(ns["TAILLE"]), "radius": float(ns["RAYON"]), "speed": float(ns["VITESSE"]),
    "wallX": [float(v) for v in ns["MUR_X"]], "doorY": [float(v) for v in ns["PORTE_Y"]],
    "wallColumns": [11, 12], "doorRows": [9, 14], "wallGrey": 0.5, "tintRange": [0.6, 1.0],
    "budget": 40, "horizon": 10, "successRadius": 1.5, "contextImages": 3,
    "latentDim": int(ns["D"]), "params": n_params, "lewmParams": lewm_total,
    "lewmOverMini": round(lewm_total / n_params), "driftFirst": drift_first, "driftFifteenth": drift_15,
}
check(world["wallColumns"] == [11, 12] and np.all(ns["FOND"][:, 11:13][:9] == 0.5) and np.all(ns["FOND"][9:15, 11:13] == 0)
      and world["doorRows"] == [9, 14], "wall on columns 11 and 12, door on rows 9 to 14")
src_jouer = ex.source(ex.find_cell("def jouer(nom, depart, but, teinte, graine, budget=40, H=10, rayon=1.5)"))
check("budget=40, H=10, rayon=1.5" in src_jouer, "budget 40 steps, plans of 10 actions, success radius 1.5 pixels")
check("uniform(0.6, 1.0" in ex.source(ex.find_cell("def pas_monde(")) and "uniform(0.6, 1.0)" in ex.source(ex.find_cell("def tirer_episodes(")),
      "brightness drawn between 0.6 and 1 (training data and episodes)")
check("images[-3:]" in ex.source(ex.find_cell("def cem(cout, H=10")) and "[rendre(depart, teinte)] * 3" in src_jouer,
      "context of 3 images, the start image repeated 3 times")
check("planifie avec une seule image de contexte" in ex.markdown("**La tâche.**") and "`history_size: 1`" in ex.markdown("**La tâche.**"),
      "LeWM plans from a single context image (history_size: 1), stated in the notebook")

# --------------------------------------------------------------------------- 3. section 1: the example and the cost
encoder_images, rendre, lire_position = ns["encoder_images"], ns["rendre"], ns["lire_position"]
depart, but, teinte = ns["depart"], ns["but"], ns["teinte"]
z_depart, z_but = ns["z_depart"], ns["z_but"]
out7 = ex.stored_stream(cell_ex)
check(f"distance en pixels {np.linalg.norm(but - depart):.1f}, carré de la distance latente {float(((z_depart - z_but) ** 2).sum()):.2f}" in out7,
      "example: pixel distance 8.2 and squared latent distance 17.56 recomputed")
carte_trajet, distance_trajet = ns["carte_trajet"], ns["distance_trajet"]
imaginer, cout_imagine = ns["imaginer"], ns["cout_imagine"]
images0 = [rendre(depart, teinte)] * 3
actions0 = [np.zeros(2, np.float32)] * 2
cout0 = cout_imagine(images0, actions0, z_but)

# a typical random candidate of iteration 1 (median cost), and the plan CEM retains
c1 = journal[0]["couts"]
order1 = torch.argsort(c1)
k_med = int(order1[len(order1) // 2])
plans_shown = {}
for key, actions in [("random", journal[0]["plans"][k_med]), ("retained", plan_retenu)]:
    z_im = imaginer(actions[None])[0]
    pos = lire_position(z_im)
    cost = float(cout0(actions[None])[0])
    plans_shown[key] = {"actions": r(actions.numpy(), 4), "latents": r(z_im.numpy(), 5),
                        "readBack": r(pos, 4), "cost": r(cost, 6)}
check(abs(plans_shown["random"]["cost"] - float(c1[k_med])) < 1e-4, "cost of the median random candidate equals its journal cost")
check(np.allclose(np.asarray(plans_shown["retained"]["readBack"])[-1], imagine_decision[-1], atol=1e-3),
      "imagined arrival of the retained plan equals the notebook's (14.9, 9.9)")

example = {
    "start": r(depart, 6), "goal": r(but, 6), "tint": r(float(teinte), 6),
    "pixelDistance": r(float(np.linalg.norm(but - depart)), 6),
    "pathDistance": r(float(distance_trajet(carte_trajet(but), depart)), 6),
    "latentSq": r(float(((z_depart - z_but) ** 2).sum()), 6),
    "zStart": r(z_depart.numpy(), 5), "zGoal": r(z_but.numpy(), 5),
    "plans": plans_shown, "randomRank": len(order1) // 2,
}
check(f"distance de trajet du départ au but : {example['pathDistance']:.1f} pixels" in ex.stored_stream(ex.find_cell("PAS_GRILLE = 0.25")),
      "example path distance 8.8 pixels equals cell output")

# --------------------------------------------------------------------------- 4. section 2: latent distance maps
Z_GRILLE = ns["Z_GRILLE"]
idx_grid = -np.ones((NG, NG), int)
idx_grid[LIBRE] = np.arange(len(POSITIONS))
sub = idx_grid[::2, ::2]                                   # nodes of the 0.5-pixel subgrid, -1 in the wall
sub_coords = GRILLE[::2]
check(len(sub_coords) == 43 and sub_coords[0] == 1.0 and sub_coords[-1] == 22.0, "0.5-pixel subgrid from 1 to 22 (43 values)")
sub_free = sub >= 0
sub_idx = sub[sub_free]
check(np.allclose(POSITIONS[sub_idx], np.stack(np.meshgrid(sub_coords, sub_coords), -1)[sub_free]),
      "subgrid positions are grid positions (row = y, column = x)")
lat_sub = Z_GRILLE[sub_idx].numpy()

goals_maps = {"A": but, "B": np.array([20.0, 20.0])}
check(list(ns["buts"].values())[1].tolist() == [20.0, 20.0], "goal B of the maps is (20, 20)")
fixture_maps = {}
for name, g in goals_maps.items():
    z_g = encoder_images(rendre(g, teinte)[None])[0]
    d_lat_full = (Z_GRILLE - z_g).norm(dim=1).numpy()
    carte = carte_trajet(g)
    fixture_maps[name] = {"goal": g.tolist(), "latent": d_lat_full[sub_idx].tolist(),
                          "path": carte.reshape(NG, NG)[::2, ::2][sub_free].tolist()}

# the 600 pairs of cell 11, and its printed bins
d_lat_pairs, d_traj_pairs, hasard = ns["d_lat"], ns["d_traj"], float(ns["hasard"])
out11 = ex.stored_stream(ex.find_cell("def latents_grille("))
bins = []
for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 10), (10, 20), (20, 40)]:
    msk = (d_traj_pairs >= lo) & (d_traj_pairs < hi)
    b = {"lo": lo, "hi": hi, "count": int(msk.sum()), "mean": float(d_lat_pairs[msk].mean()),
         "perPixel": float(np.mean(d_lat_pairs[msk] / d_traj_pairs[msk]))}
    line = (f"distance de trajet {lo:>2} à {hi:>2} px : {b['count']:>3} paires, distance latente moyenne {b['mean']:.2f}, "
            f"soit {b['perPixel']:.2f} par pixel")
    check(line in out11, f"pairs {lo} to {hi} px: bin recomputed equals the printed line")
    bins.append(r(b, 6))
rank = float(re.search(r"une seule teinte\) : ([\d.]+) sur", out11).group(1))
check(f"{hasard:.2f}" in out11 and len(d_lat_pairs) == 600, "600 pairs and random-latent distance 3.80 equal cell output")

maps = {
    "gridStep": float(ns["PAS_GRILLE"]), "gridPositions": len(POSITIONS), "step": 0.5,
    "coords": r(sub_coords, 6), "free": [int(v) for v in sub_free.ravel()],
    "latents100": [int(v) for v in np.round(100 * lat_sub).astype(int).ravel()], "tint": r(float(teinte), 6),
    "goals": {k: v.tolist() for k, v in goals_maps.items()},
    "pairs": {"path": r(d_traj_pairs, 4), "latent": r(d_lat_pairs, 4)},
    "bins": bins, "randomDistance": r(hasard, 6), "effectiveRank": rank,
    "colorMax": 5.5,
}

# --------------------------------------------------------------------------- 5. section 4: one CEM decision
src_cem = ex.source(ex.find_cell("def cem(cout, H=10"))
check("n_candidats=100, n_elite=10, n_iterations=10" in src_cem, "CEM settings: 100 candidates, elite of 10, 10 iterations")
its = []
sigma = torch.ones(10, 2)
for k, j in enumerate(journal):
    plans, couts, elite = j["plans"], j["couts"], j["elite"]
    ends = lire_position(imaginer(plans)[:, -1])
    paths = lire_position(imaginer(plans[elite]).reshape(-1, ns["D"])).reshape(len(elite), 10, 2)
    its.append({"ends": r(ends, 3), "costs": r(couts.numpy(), 4), "elite": elite.tolist(),
                "elitePaths": r(paths, 3), "best": r(float(couts.min()), 6),
                "eliteMean": r(float(couts[elite].mean()), 6), "sigma": r(float(sigma.mean()), 6),
                "mean": r(plans[0].numpy(), 4)})
    sigma = plans[elite].std(0)
out16_lines = {int(mm.group(1)): (float(mm.group(2)), float(mm.group(3)))
               for mm in re.finditer(r"itération\s+(\d+) : meilleur coût ([\d.]+), coût moyen de l'élite ([\d.]+)", stored16)}
check(all(f"{its[k - 1]['best']:.2f}" == f"{v[0]:.2f}" and f"{its[k - 1]['eliteMean']:.2f}" == f"{v[1]:.2f}"
          for k, v in out16_lines.items()) and len(out16_lines) == 6, "best and elite costs of the 6 printed iterations")
real_end, im_end = reel_decision[-1], imagine_decision[-1]
check(f"arrivée imaginée du plan retenu ({im_end[0]:.1f} ; {im_end[1]:.1f}), arrivée réelle ({real_end[0]:.1f} ; {real_end[1]:.1f}), "
      f"à {np.linalg.norm(real_end - but):.2f} pixel du but" in stored16, "retained plan: imagined and real arrivals equal cell output")
cem = {
    "candidates": 100, "elite": 10, "iterations": 10, "horizon": 10,
    "imaginedSteps": 100 * 10 * 10, "plansSorted": 100 * 10, "secondsStored": stored_seconds,
    "its": its,
    "imagined": r(imagine_decision, 4), "real": r(np.array(reel_decision), 4),
    "realEnd": r(real_end, 6), "imaginedEnd": r(im_end, 6), "distanceToGoal": r(float(np.linalg.norm(real_end - but)), 6),
}
check(f"une décision : {cem['imaginedSteps']} pas imaginés" in stored16, "one decision = 10,000 imagined steps (cell output)")

# --------------------------------------------------------------------------- 6. sections 5 and 6: 100 episodes
NOMS, SUCCES, EPISODES = ns["NOMS"], ns["SUCCES"], ns["EPISODES"]
resultats, D0, AUTRE, n = ns["resultats"], ns["D0"], ns["AUTRE"], int(ns["n"])
ids = ["random", "model", "worldLatent", "worldStraight", "worldPath"]
names = ["Random actions", "CEM + small JEPA", "CEM + real world, latent cost", "CEM + real world, straight line",
         "CEM + real world, path distance"]
d_fin = ns["d_fin"]
out21 = ex.stored_stream(ex.find_cell("def tirer_episodes("))
out23 = ex.stored_stream(ex.find_cell("TRANCHES = [(0, 6)"))


def traj_tenths(t):
    """Trajectory as a flat list of integers, tenths of a pixel (display only)."""
    return [int(round(10 * v)) for v in np.asarray(t, float).ravel()]


planners = []
for pid, name, nom in zip(ids, names, NOMS):
    succ = SUCCES[nom]
    k = int(succ.sum())
    lo, hi = wilson(k, n)
    check(f"{k:>7}/{n}   [{lo:.2f} ; {hi:.2f}]" in out21, f"{pid}: {k}/100 and its Wilson interval equal cell output")
    eps = resultats[nom]["episodes"]
    planners.append({
        "id": pid, "name": name, "success": [int(v) for v in succ],
        "secondsPerEpisode": r(resultats[nom]["duree_s"] / n, 6),
        "finalPath": r(d_fin(nom), 4),
        "steps": [len(e["trajet"]) - 1 for e in eps],
        "traj": [] if pid == "random" else [traj_tenths(e["trajet"]) for e in eps],   # random walks: outcome only
    })
check(all(np.allclose(np.array(resultats[nom]["episodes"][k]["trajet"][0]), EPISODES[k][0], atol=1e-3)
          for nom in NOMS for k in range(n)), "every trajectory starts at its episode's start")

reach = {}
for nom, pid in [("CEM + mini-JEPA", "model"), ("CEM + vrai monde, distance de trajet", "worldPath")]:
    pas = np.array([len(e["trajet"]) - 1 for e in resultats[nom]["episodes"] if e["succes"]])
    reach[pid] = np.bincount((pas - 1) // 10, minlength=4).tolist()
    check(f"{nom} : but atteint pendant la décision 1, 2, 3, 4 : {reach[pid]}" in out23,
          f"{pid}: goals reached per decision {reach[pid]} equal cell output")
for nom in NOMS:
    parts = [f"{SUCCES[nom][(D0 >= lo) & (D0 < hi)].sum():>2}/{((D0 >= lo) & (D0 < hi)).sum()}" for lo, hi in [(0, 6), (6, 12), (12, 40)]]
    check(f"{nom:<38}" + "   ".join(parts) in out23, f"{nom}: per-distance successes equal cell output")
check(f"{AUTRE.sum()} buts dans l'autre pièce ; distance de trajet initiale : médiane {np.median(D0):.1f} px, "
      f"de {D0.min():.1f} à {D0.max():.1f}" in out21, "63 goals in the other room; initial path distances 15.6 (3.9 to 24.2)")
src21 = ex.source(ex.find_cell("def tirer_episodes("))
check("ecart_min=3.0" in src21 and "graine=5" in src21, "episodes drawn with seed 5, start and goal at least 3 pixels apart")

episodes = {
    "n": n, "minGap": 3.0, "otherRoom": int(AUTRE.sum()),
    "d0": r(D0, 6), "other": [int(v) for v in AUTRE],
    "starts": r(np.array([e[0] for e in EPISODES]), 6), "goals": r(np.array([e[1] for e in EPISODES]), 6),
    "tints": r(np.array([e[2] for e in EPISODES]), 4),
    "d0Median": r(float(np.median(D0)), 6), "d0Min": r(float(D0.min()), 6), "d0Max": r(float(D0.max()), 6),
    "bins": [[0, 6], [6, 12], [12, 40]], "planners": planners, "reachedPerDecision": reach,
    "originalMinutes": r(json.load(open(os.path.join(WM, "resultats", "05_episodes.json"), encoding="utf-8"))["duree_s"] / 60, 4),
}
check("5.9 min" in out21 and f"{episodes['originalMinutes']:.1f}" == "5.9", "500 episodes took 5.9 min on one core (cached)")

# --------------------------------------------------------------------------- 7. section 7: failures
out26 = ex.stored_stream(ex.find_cell("def fin(nom, k):"))
mj, mo = SUCCES["CEM + mini-JEPA"], SUCCES[NOMS[2]]
same, only_model, only_world = int((mj == mo).sum()), int((mj & ~mo).sum()), int((~mj & mo).sum())
from scipy.stats import binomtest  # noqa: E402

p_mcnemar = float(binomtest(only_model, only_model + only_world).pvalue)
check(f"même issue dans {same}/{n} épisodes (réussi par le seul mini-JEPA : {only_model}, par la seule imagination parfaite : {only_world})" in out26
      and f"p = {p_mcnemar:.2f}" in out26, "paired comparison 96/100, 1 and 3, McNemar p = 0.62")
paires = ns["paires"]
optimism = {}
for nom, pid in [("CEM + mini-JEPA", "model"), (NOMS[2], "worldLatent")]:
    pp = paires[nom]
    line = (f"{nom} : {len(pp)} plans exécutés en entier ; distance latente au but imaginée {np.median(pp[:, 0]):.2f}, "
            f"atteinte {np.median(pp[:, 1]):.2f} (médianes) ; atteinte supérieure de plus de 1 : {np.mean(pp[:, 1] > pp[:, 0] + 1):.0%}")
    check(line in out26, f"{pid}: {len(pp)} executed plans, medians and share above +1 equal cell output")
    optimism[pid] = {"imagined": r(pp[:, 0], 4), "reached": r(pp[:, 1], 4)}
reel_push, imag_push = np.array(ns["reel"], float), np.asarray(ns["imag"], float)
check(f"l'agent réel s'arrête en ({reel_push[-1][0]:.1f} ; {reel_push[-1][1]:.1f}) ; le modèle l'imagine en ({imag_push[4, 0]:.1f} ; "
      f"{imag_push[4, 1]:.1f}) après 5 pas, en ({imag_push[-1, 0]:.1f} ; {imag_push[-1, 1]:.1f}) après 10" in out26,
      "push to the right: real stop (9.5, 14.0), imagined (10.8, 13.4) and (17.4, 12.6)")

out28 = ex.stored_stream(ex.find_cell("def contre_mur(p):"))
contre_mur, fin = ns["contre_mur"], ns["fin"]
wall = {}
for nom, pid in [(NOMS[3], "worldStraight"), ("CEM + mini-JEPA", "model")]:
    e = np.where(~SUCCES[nom])[0]
    murs = np.array([contre_mur(fin(nom, k)) for k in e])
    bouge = np.array([np.linalg.norm(fin(nom, k) - EPISODES[k][0]) for k in e])
    w = {"fails": len(e), "otherRoom": int(AUTRE[e].sum()), "atWall": int(murs.sum()),
         "further": int((d_fin(nom)[e] > D0[e]).sum()), "medianMove": float(np.median(bouge))}
    check(f"{nom} : {w['fails']} échecs, dont {w['otherRoom']} avec le but dans l'autre pièce ; {w['atWall']} finissent contre "
          f"une face pleine du mur ; {w['further']} finissent plus loin du but qu'au départ ; l'agent finit à "
          f"{w['medianMove']:.1f} px de son départ (médiane)" in out28, f"{pid}: failure analysis equals cell output")
    wall[pid] = r(w, 6)
near_wall_share = float(contre_mur(POSITIONS).mean())
check(f"{near_wall_share:.0%}" in out28, "11% of free positions lie within a pixel of a solid face of the wall")
exemples = ns["exemples"]
check([int(k) for _, k in exemples] == [82, 7, 2], "example episodes 82, 7 and 2 (figure of cell 28)")
ld = SUCCES[NOMS[3]]
check(bool(mj[82] and ld[82] and SUCCES[NOMS[4]][82]) and (not mj[7] and not ld[7]) and (not mj[2] and ld[2]),
      "episode 82 reached by the three planners, 7 missed by both, 2 missed by the small JEPA only")

# mean move per step and per axis of the small JEPA on far goals (exercise 3 quotes 0.55)
far = np.where(D0 >= 12)[0]
steps_far = np.concatenate([np.abs(np.diff(np.array(resultats["CEM + mini-JEPA"]["episodes"][k]["trajet"]), axis=0)).ravel()
                            for k in far])
move_cem_far = float(steps_far.mean())

failure = {
    "sameOutcome": same, "onlyModel": only_model, "onlyWorld": only_world, "mcnemarP": r(p_mcnemar, 6),
    "optimism": optimism,
    "push": {"start": r(reel_push[0], 6), "real": r(reel_push, 4), "imagined": r(imag_push, 4), "pushes": 10},
    "wall": wall, "nearWallShare": r(near_wall_share, 6),
    "examples": {"reachable": 82, "behindWall": 7, "farSameRoom": 2},
    "moveCemFar": r(move_cem_far, 6),
}

# --------------------------------------------------------------------------- 8. section 8: the real LeWM
out31 = ex.stored_stream(ex.find_cell('for tache, fichier in [("PushT", "eval_pusht")'))
tasks = []
for name, fichier in [("PushT", "eval_pusht"), ("Two-Room", "eval_tworoom")]:
    rep = json.load(open(os.path.join(REELS, fichier + ".json"), encoding="utf-8"))
    succ = rep["metrics"]["episode_successes"]
    k, m_ = sum(succ), len(succ)
    lo, hi = wilson(k, m_)
    steps = rep["num_samples"] * 5 * rep["n_steps"]
    check(f"{k}/{m_} réussites, IC à 95 % [{lo:.2f} ; {hi:.2f}], {rep['time_s'] / m_:.0f} s par épisode, "
          f"{rep['num_samples']} x 5 x {rep['n_steps']} = {steps} pas imaginés par décision" in out31, f"real LeWM {name} equals cell output")
    tasks.append({"name": name, "k": k, "n": m_, "ciLow": lo, "ciHigh": hi, "candidates": rep["num_samples"],
                  "iterations": rep["n_steps"], "elite": rep["num_samples"] // 10, "imaginedSteps": steps,
                  "secondsPerEpisode": rep["time_s"] / m_})
k_mj = int(mj.sum())
lo_mj, hi_mj = wilson(k_mj, n)
check(f"mini-JEPA, ce notebook : {k_mj}/{n} réussites, IC à 95 % [{lo_mj:.2f} ; {hi_mj:.2f}]" in out31, "small JEPA line of cell 31")

md30 = ex.markdown("## 8. Encadré : la planification du vrai LeWM")
check("300 candidats, une élite de 30" in md30 and "30 itérations sur PushT et 10 sur les autres" in md30
      and "$300 \\times 5 \\times 30 = 45\\,000$" in md30 and "$15\\,000$ ailleurs" in md30,
      "published CEM settings (300, 30, 30 on PushT, 10 elsewhere; 45,000 and 15,000 steps) stated in section 8")
check("(*frameskip* 5)" in md30 and "bloc de 5 actions 2D, soit 10 nombres" in md30 and "$H = 5$ blocs" in md30
      and "$5 \\times 10 = 50$ nombres, et couvre 25 pas" in md30 and "l'agent dispose de 50 pas" in md30
      and "2 décisions par épisode" in md30,
      "LeWM plans: frame skip 5, blocks of 5 actions (10 numbers), H = 5, 50 numbers, 25 steps, 50-step episodes, 2 decisions")
check(len(reel_push) == 11 and imag_push.shape == (10, 2) and "range(10)" in ex.source(ex.find_cell("def fin(nom, k):")),
      "push experiment: 10 pushes to the right")
nb00 = nbformat.read(os.path.join(WM, "00_world_models_and_jepa.ipynb"), as_version=4)
check(any(c.cell_type == "markdown" and "**PushT**" in c.source and "**Two-Room**" in c.source and "l'agent dispose de 50 pas" in c.source
          for c in nb00.cells),
      "50-step episodes on both tasks in the evaluation of the pretrained LeWM for this course (chapter 00 notebook)")
lewm = {
    "blockSize": 5, "horizonBlocks": 5, "numbersPerPlan": 5 * 5 * 2, "envStepsPerPlan": 25, "episodeSteps": 50,
    "decisionsPerEpisode": 50 // 25,
    "published": {"candidates": 300, "elite": 30, "iterationsPushT": 30, "iterationsOther": 10},
    "stepsPushT": 300 * 5 * 30, "stepsOther": 300 * 5 * 10,
    "tasks": r(tasks, 6), "mini": {"k": k_mj, "n": n, "ciLow": r(lo_mj, 6), "ciHigh": r(hi_mj, 6)},
}

# --------------------------------------------------------------------------- 9. exercise solutions (verified text)
md_ex = ex.markdown("**1. Sur le papier.**")
sol = {}
mm = re.search(r"Aucune réussite sur (\d+), même pour les (\d+) buts à moins de 6 pixels.*?il finit à (\d+(?:,\d+)?) pixel de son départ", md_ex, re.S)
check(mm is not None, "exercise 2 solution: 0 of 35, 1.14 pixel")
sol["noSelection"] = {"successes": 0, "episodes": int(mm.group(1)), "nearest": int(mm.group(2)), "medianMove": num(mm.group(3))}
mm = re.search(r"de 1 à environ (\d+(?:,\d+)?) en 10 itérations", md_ex)
sol["noSelection"]["sigmaEnd"] = num(mm.group(1))
mm = re.search(r"Adam réussit les (\d+) épisodes, contre (\d+) pour CEM\. Sur les (\d+) épisodes à 12 pixels ou plus, il en réussit (\d+), contre (\d+) pour CEM", md_ex)
check(mm is not None, "exercise 3 solution: Adam 35 of 35 (CEM 28), 19 of 65 (CEM 3)")
sol["adam"] = {"near": int(mm.group(1)), "cemNear": int(mm.group(2)), "farN": int(mm.group(3)), "far": int(mm.group(4)), "cemFar": int(mm.group(5))}
mm = re.search(r"une décision d'Adam a pris (\d+(?:,\d+)?) fois plus de temps", md_ex)
sol["adam"]["timeRatio"] = num(mm.group(1))
mm = re.search(r"sur (\d+) épisodes lointains", md_ex)
sol["adam"]["timeEpisodes"] = int(mm.group(1))
mm = re.search(r"de (\d+(?:,\d+)?) pixel par pas et par axe avec Adam, contre (\d+(?:,\d+)?) avec CEM", md_ex)
sol["adam"]["moveAdam"], sol["adam"]["moveCem"] = num(mm.group(1)), num(mm.group(2))
mm = re.search(r"échoue encore (\d+) fois sur (\d+)", md_ex)
sol["adam"]["farFails"] = int(mm.group(1))
mm = re.search(r"10 plans optimisés en parallèle pendant (\d+) itérations, avec un pas de (\d+(?:,\d+)?)", md_ex)
sol["adam"]["plans"], sol["adam"]["iterations"], sol["adam"]["lr"] = 10, int(mm.group(1)), num(mm.group(2))

near = np.where(D0 < 12)[0]
check(len(near) == sol["noSelection"]["episodes"] == sol["adam"]["near"] and int(SUCCES["CEM + mini-JEPA"][near].sum()) == sol["adam"]["cemNear"]
      and len(far) == sol["adam"]["farN"] and int(SUCCES["CEM + mini-JEPA"][far].sum()) == sol["adam"]["cemFar"]
      and sol["noSelection"]["nearest"] == int((D0 < 6).sum()) and sol["adam"]["farFails"] == len(far) - sol["adam"]["far"],
      "exercise counts (35 near, 28 and 3 for CEM, 11 under 6 pixels, 46 failures) agree with the cached episodes")
check(f"{move_cem_far:.2f}" == f"{sol['adam']['moveCem']:.2f}",
      "CEM moves 0.55 pixel per step and per axis on far goals (recomputed from the cached episodes)")
sol["paper"] = {}
mm = re.search(r"96,0\s?% de réussite avec CEM, (\d+)\s?% avec Adam, (\d+)\s?% avec RMSProp, (\d+)\s?% avec la descente de gradient stochastique",
               ex.markdown("**Pourquoi pas la descente de gradient ?**"))
check(mm is not None, "paper table 10 values quoted in section 3")
sol["paper"] = {"cem": 96.0, "adam": int(mm.group(1)), "rmsprop": int(mm.group(2)), "sgd": int(mm.group(3))}
mm = re.search(r"PLDM fait (\d+)\s?% avec Adam et (\d+)\s?% avec CEM", md_ex)
sol["paper"]["pldmAdam"], sol["paper"]["pldmCem"] = int(mm.group(1)), int(mm.group(2))
exercises = sol

# --------------------------------------------------------------------------- 10. optional: re-run exercises 2 and 3
if "--exercises" in sys.argv:
    blocks = ex.code_blocks("**1. Sur le papier.**")
    check(len(blocks) == 2, "two exercise code blocks found")
    out_ex2 = ex.exec_code(blocks[0], "exercise 2 code")
    mm = re.match(r"(\d+) réussites sur (\d+) ; déplacement médian : ([\d.]+)", out_ex2.strip())
    check(mm is not None and int(mm.group(1)) == 0 and int(mm.group(2)) == 35 and abs(float(mm.group(3)) - 1.14) < 0.005,
          f"exercise 2 re-run: {out_ex2.strip()}")
    out_ex3 = ex.exec_code(blocks[1], "exercise 3 code (near goals)")
    check(out_ex3.strip() == "35 réussites sur 35", f"exercise 3 re-run on near goals: {out_ex3.strip()}")
    reruns = {"noSelection": out_ex2.strip(), "adamNear": out_ex3.strip()}
    if "--exercises-far" in sys.argv:   # the far goals with Adam: 20 to 30 min on one core
        ex.exec_code("\n".join([
            "cout_cem, cem_cem = cout_imagine, cem",
            "cout_imagine = lambda images, actions, z_but: cout_cem(images, actions, z_but, avec_gradient=True)",
            "cem = lambda cout, H=10, generateur=None, **options: planifier_adam(cout, H, generateur=generateur)",
            "issues_loin = [jouer('CEM + mini-JEPA', *EPISODES[k], graine=int(k)) for k in np.where(D0 >= 12)[0]]",
            "cout_imagine, cem = cout_cem, cem_cem",
        ]), "exercise 3 code (far goals)")
        issues = ns["issues_loin"]
        k_far = sum(bool(ok) for ok, _, _ in issues)
        move_adam = float(np.concatenate([np.abs(np.diff(t, axis=0)).ravel() for _, t, _ in issues]).mean())
        check(k_far == sol["adam"]["far"], f"exercise 3 re-run on far goals: {k_far} of {len(issues)}")
        check(f"{move_adam:.2f}" == f"{sol['adam']['moveAdam']:.2f}", f"exercise 3 re-run: Adam moves {move_adam:.3f} pixel per step and per axis")
        reruns["adamFar"] = f"{k_far} of {len(issues)}; {move_adam:.3f} pixels per step and per axis"
    # kept in a small file that default runs read back, so that the JSON records which solutions were re-executed
    reruns["notebookSha256"] = sha256(ex.notebook_path)
    with open(os.path.join(os.path.dirname(ex.out_check), "ch05_reruns.json"), "w", encoding="utf-8") as f:
        json.dump(reruns, f, ensure_ascii=False, indent=1)
path_reruns = os.path.join(os.path.dirname(ex.out_check), "ch05_reruns.json")
if os.path.exists(path_reruns):
    reruns = json.load(open(path_reruns, encoding="utf-8"))
    check(reruns.get("notebookSha256") == sha256(ex.notebook_path), "re-run record of the exercises made on the current notebook")
    # the record stays in scripts/fixtures (internal printouts, in French); nothing of it goes to the public JSON

# --------------------------------------------------------------------------- 11. write
data = {
    "world": world, "example": example, "maps": maps, "cem": cem, "episodes": episodes,
    "failure": failure, "lewm": lewm, "exercises": exercises,
}
fixture = {
    # internal provenance: kept out of the published JSON
    "sources": {"05_episodes.json": sha256(os.path.join(WM, "resultats", "05_episodes.json")),
                "04_mini_jepa.pt": sha256(os.path.join(WM, "resultats", "04_mini_jepa.pt"))},
    "maps": fixture_maps,
    "startImage": rendre(depart, teinte).tolist(), "goalImage": rendre(but, teinte).tolist(),
    "costs": {"random": plans_shown["random"]["cost"], "retained": plans_shown["retained"]["cost"]},
    "wilson": {pid: list(wilson(int(SUCCES[nom].sum()), n)) for pid, nom in zip(ids, NOMS)},
    "binsWilson": {pid: [list(wilson(int(SUCCES[nom][(D0 >= lo) & (D0 < hi)].sum()), int(((D0 >= lo) & (D0 < hi)).sum())))
                         for lo, hi in [(0, 6), (6, 12), (12, 40)]] for pid, nom in zip(ids, NOMS)},
    "binCounts": {pid: [[int(SUCCES[nom][(D0 >= lo) & (D0 < hi)].sum()), int(((D0 >= lo) & (D0 < hi)).sum())]
                        for lo, hi in [(0, 6), (6, 12), (12, 40)]] for pid, nom in zip(ids, NOMS)},
    "optimismMedians": {pid: [float(np.median(paires[nom][:, 0])), float(np.median(paires[nom][:, 1])),
                              float(np.mean(paires[nom][:, 1] > paires[nom][:, 0] + 1))]
                        for nom, pid in [("CEM + mini-JEPA", "model"), (NOMS[2], "worldLatent")]},
}
ex.write(data, fixture=fixture)
