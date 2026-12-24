"""Export the data of chapter 06 (Emergent properties) for the WM course website.

Run with Python 3.11 (numpy, scipy, scikit-learn, torch, nbformat):

    python scripts/export_ch06.py

What it does
1. Re-executes, in order, every code cell of the executed notebook notebooks/06_emergent_properties.ipynb
   (world, small JEPA of chapter 04, the cached model trained without SIGReg, probes, latent maps, distance curves,
   surprise, the wall) on one CPU core, and stops unless each printed output is identical to the stored one.
   Nothing is masked: no cell of this notebook prints a wall-clock time.
2. Reads the variables of those cells and computes the arrays the figures need with the notebook's own functions.
3. Executes the solution code of exercises 2 and 3 (markdown cell) and checks it against the numbers of the
   solutions; parses the paper's probe table quoted in section 6.
4. Writes data/ch06.json and scripts/fixtures/ch06_check.json (arrays used only by scripts/check_ch06.ts).

Nothing is typed by hand from the notebook: every value is computed by the re-executed cells or parsed, and the
few set-up values written in this script (speeds, image indices, brightness 0.8, ...) are checked against the
notebook's code or printed outputs. The summary table of the series is read from data/ch00 to ch05.json
(written by the other exports) and checked against the notebook's own summary.
"""
import base64
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exportlib import Exporter, r, sha256, WM, ROOT  # noqa: E402

ex = Exporter("06", "06_emergent_properties.ipynb")
check = ex.check


def num(text):
    """French decimal string to float: '0,38' -> 0.38, '1 000' -> 1000, '−51,0' -> -51.0."""
    t = text.replace("\u202f", "").replace("\u00a0", "").replace(" ", "").replace("$", "").replace("{,}", ",")
    return float(t.replace("−", "-").replace(",", "."))


# --------------------------------------------------------------------------- 1. world, models, controls
ns = ex.run(["from sklearn.decomposition import PCA", "def pas_monde(", "class MiniJEPA(",
             'CHEMIN_SANS = "resultats/06_sans_sigreg.pt"', "def charger(chemin):"])
import torch  # noqa: E402

check(torch.get_num_threads() == 1, "PyTorch limited to one CPU core")
LAT = ns["LAT"]
names = {"non entraîné": "untrained", "sans SIGReg": "noSigreg", "référence": "trained"}
variances = {names[k]: float(v[1].var(0).sum()) for k, v in LAT.items()}
out7 = ex.stored_stream(ex.find_cell("def charger(chemin):"))
wm04 = float(re.search(r"mesurée en WM 04 pour le modèle sans SIGReg : ([\d.e+-]+)", out7).group(1))
check(f"{variances['noSigreg']:.2e}" == "5.09e-05" and f"{wm04:.2e}" == "5.10e-05",
      "model without SIGReg retrained: 5.09e-05 against 5.10e-05 measured in chapter 04")
POS_APP, POS_VAL = ns["POS_APP"], ns["POS_VAL"]
world = {"size": int(ns["TAILLE"]), "radius": float(ns["RAYON"]), "speed": float(ns["VITESSE"]),
         "wallX": [float(v) for v in ns["MUR_X"]], "doorY": [float(v) for v in ns["PORTE_Y"]],
         "wallColumns": [11, 12], "doorRows": [9, 14], "wallGrey": 0.5, "latentDim": int(ns["D"])}
check(np.all(ns["FOND"][:9, 11:13] == 0.5) and np.all(ns["FOND"][9:15, 11:13] == 0) and np.all(ns["FOND"][15:, 11:13] == 0.5),
      "wall on columns 11 and 12, door on rows 9 to 14 (same world as chapters 04 and 05)")
controls = {
    "variances": r(variances, 6), "noSigregWm04": wm04,
    "trainImages": int(POS_APP.shape[0] * POS_APP.shape[1]), "trainTrajectories": int(POS_APP.shape[0]),
    "valImages": int(POS_VAL.shape[0] * POS_VAL.shape[1]), "valTrajectories": int(POS_VAL.shape[0]),
    "retrainMinutes": 2.0,
}
check("2.0 min" in ex.stored_stream(ex.find_cell('CHEMIN_SANS = "resultats/06_sans_sigreg.pt"')),
      "retraining without SIGReg took 2.0 min on one core (cached)")
check(controls["trainImages"] == 10000 and controls["valImages"] == 4000, "probes: 10,000 training and 4,000 validation images")

# --------------------------------------------------------------------------- 2. experiment 1: probes
ns = ex.run(["def sonder(za, zv):", "M = np.array([[SCORES[n][c] for c in MESURES] for n in REPR])"])
SCORES, REPR, MESURES, CIBLES = ns["SCORES"], ns["REPR"], ns["MESURES"], ns["CIBLES"]
x_val, choix = ns["x_val"], np.asarray(ns["choix"])
rep_ids = {"pixels (576)": "pixels", "ACP des pixels (8)": "pca", "non entraîné (8)": "untrained",
           "sans SIGReg (8)": "noSigreg", "référence (8)": "trained"}
measure_ids = {"x": "x", "y": "y", "pièce": "room", "porte": "door", "teinte": "tint",
               "position, voisins": "posNeighbours", "teinte, voisins": "tintNeighbours"}
check(list(REPR) == list(rep_ids) and MESURES == list(measure_ids), "five representations, seven measures")
out10 = ex.stored_stream(ex.find_cell("def sonder(za, zv):"))
for nom in REPR:
    line = f"{nom:<22}" + "".join(f"{SCORES[nom][c]:>15.3f}" for c in MESURES)
    check(line in out10, f"probe scores of {nom!r} equal the printed table")
scores = {rep_ids[n]: {measure_ids[c]: r(float(SCORES[n][c]), 6) for c in MESURES} for n in REPR}
s_ref = SCORES["référence (8)"]
right_share = float(CIBLES["pièce"][1].mean())
door_share = float(CIBLES["porte"][1].mean())
check(f"x {s_ref['r x']:.3f}, y {s_ref['r y']:.3f}" in out10 and f"{right_share:.2f} des images à droite, {door_share:.1%} dans la porte" in out10,
      "correlations r 0.500 and 0.782; 0.54 of images on the right, 3.7% in the door")
check(len(choix) == 800, "the scatter shows the notebook's 800 validation images")
check("KNeighborsRegressor(10)" in ex.source(ex.find_cell("def sonder(za, zv):")), "non-linear probe: 10 nearest neighbours")
probes = {
    "scores": scores, "rX": r(float(s_ref["r x"]), 6), "rY": r(float(s_ref["r y"]), 6),
    "rightShare": r(right_share, 6), "doorShare": r(door_share, 6), "pixels": 24 * 24, "neighbours": 10,
    "sampleX": [int(round(10 * v)) for v in x_val[choix]],
    "read": {rep_ids[n]: {"linear": [int(round(10 * v)) for v in SCORES[n]["lu x"][choix]],
                          "neighbours": [int(round(10 * v)) for v in SCORES[n]["voisins x"][choix]]} for n in REPR},
}

# --------------------------------------------------------------------------- 3. experiment 2: the shape of the latent
ns = ex.run(["grille = np.arange(1, 22.01, 0.5)", "bornes = np.array([0, 0.5, 1"])
P_GRILLE, LIBRE, MODELES, latents = ns["P_GRILLE"], ns["LIBRE"], ns["MODELES"], ns["latents"]
check(len(P_GRILLE) == 1611 and LIBRE.shape == (43, 43), "0.5-pixel grid: 1,611 free positions (43 x 43 nodes)")
check("np.full(len(P_GRILLE), 0.8" in ex.source(ex.find_cell("grille = np.arange(1, 22.01, 0.5)")), "latent maps drawn with brightness 0.8")
maps = {"free": [int(v) for v in LIBRE.ravel()], "coords": r(np.arange(1, 22.01, 0.5), 6), "tint": 0.8, "models": {}}
fixture_maps = {}
for nom in ["référence", "non entraîné"]:
    z = latents(MODELES[nom], ns["IMG_GRILLE"])
    zs = (z - z.mean(0)) / z.std(0)                       # each dimension centred and scaled, as the colour maps
    q = np.clip(np.round(zs * 32), -127, 127).astype(np.int8)
    maps["models"][names[nom]] = base64.b64encode(q.tobytes(order="C")).decode("ascii")   # position-major, 8 per position
    fixture_maps[names[nom]] = zs.tolist()
maps["scale"] = 32

reps, i_, j_, d_px, bornes = ns["reps"], ns["i"], ns["j"], ns["d_px"], ns["bornes"]
out16 = ex.stored_stream(ex.find_cell("bornes = np.array([0, 0.5, 1"))
curves = {}
rep_names = {"pixels de l'image": "pixels", "non entraîné": "untrained", "sans SIGReg": "noSigreg", "référence": "trained"}
for nom, z in reps.items():
    d = np.linalg.norm(z[i_] - z[j_], axis=1) / np.sqrt(2 * z.var(0).sum())
    courbe = np.array([d[(d_px >= a) & (d_px < b)].mean() for a, b in zip(bornes[:-1], bornes[1:])])
    seuil = f"{bornes[np.argmax(courbe >= 0.9)]:g}-{bornes[np.argmax(courbe >= 0.9) + 1]:g} px"
    check(f"{nom:<18}: " + " ".join(f"{v:.2f}" for v in courbe) + f" ; 0,9 atteint dans la tranche {seuil}" in out16,
          f"distance curve of {nom!r} equals the printed line")
    curves[rep_names[nom]] = r(courbe, 6)
check("courbe >= 0.9" in ex.source(ex.find_cell("bornes = np.array([0, 0.5, 1")), "strangers threshold 0.9 of the random distance")
counts = [int(((d_px >= a) & (d_px < b)).sum()) for a, b in zip(bornes[:-1], bornes[1:])]
check(sum(counts) == len(d_px), "every pair falls in one band")
geometry = {"bins": [float(b) for b in bornes], "pairs": int(len(d_px)), "counts": counts, "curves": curves, "threshold": 0.9}

# --------------------------------------------------------------------------- 4. experiment 3: surprise
ns = ex.run(["def surprise(positions, teintes, actions", "axes[0].semilogy(images, NORMALE.mean(0)"])
NORMALE, VOE, CONDITIONS, T_P = ns["NORMALE"], ns["VOE"], ns["CONDITIONS"], int(ns["T_P"])
from scipy import stats  # noqa: E402

out19 = ex.stored_stream(ex.find_cell("def surprise(positions, teintes, actions"))
check(f"surprise moyenne {NORMALE.mean():.3f} sur toutes les images (image {T_P} : {NORMALE[:, T_P - 3].mean():.3f})" in out19,
      "surprise without perturbation 0.052 (0.051 at image 10)")
POS_VAL, TEI_VAL = ns["POS_VAL"], ns["TEI_VAL"]
conds = []
for nom, (P, T) in CONDITIONS.items():
    v = VOE[nom]
    s = v["s"]
    t = float(stats.ttest_rel(s[:, T_P - 3].astype(float), NORMALE[:, T_P - 3].astype(float)).statistic)
    line = (f"{nom:<20}{v['pixels']:>15.2f}{s[:, T_P - 3].mean():>10.3f}{s[:, T_P - 3].mean() / NORMALE[:, T_P - 3].mean():>11.0f}"
            f"{t:>11.1f}{s[:, T_P - 2].mean():>10.3f}{s[:, T_P - 1].mean():>10.3f}")
    check(line in out19, f"surprise line of {nom!r} equals the printed table")
    kind = "tint" if nom.startswith("teinte") else "jump"
    size = float(re.search(r"([\d.]+)", nom.split("écart" if kind == "tint" else "saut de")[1]).group(1))
    conds.append({"kind": kind, "size": size, "imageChange": r(float(v["pixels"]), 6),
                  "meanByImage": r(s.mean(0), 6), "t": r(t, 6), "p": float(v["p"]),
                  "ratio": r(float(s[:, T_P - 3].mean() / NORMALE[:, T_P - 3].mean()), 6),
                  "example": {"pos": r(P[0, T_P], 6), "tint": r(float(T[0, T_P]), 6)}})
pmax = max(c["p"] for c in conds)
check(f"plus grande valeur de p du test apparié : {pmax:.0e}" in out19, "largest paired p value 1e-51")
plateau = float(ns["plateau"])
check(f"{plateau:.1f}" in out19, "squared distance between two random latents: 14.4")
check("range(3, z.shape[1])" in ex.source(ex.find_cell("def surprise(positions, teintes, actions")) and NORMALE.shape[1] == 17,
      "surprise measured at images 3 to 19 (three images of context)")
surprise_data = {
    "changeImage": T_P, "firstImage": 3, "lastImage": 19, "trajectories": int(len(POS_VAL)),
    "normalByImage": r(NORMALE.mean(0), 6), "normalMean": r(float(NORMALE.mean()), 6),
    "normalAt": r(float(NORMALE[:, T_P - 3].mean()), 6), "plateau": r(plateau, 6), "pMax": pmax,
    "dof": int(len(POS_VAL)) - 1,
    "example": {"pos": r(POS_VAL[0, T_P], 6), "tint": r(float(TEI_VAL[0]), 6)},
    "conditions": conds,
}
src19 = ex.source(ex.find_cell("def surprise(positions, teintes, actions"))
check("for d in (0.1, 0.2, 0.4)" in src19 and "for d in (0.5, 1, 1.5, 3, 5, 8, 12)" in src19 and "T_P = 10" in src19,
      "brightness changes 0.1, 0.2, 0.4 and jumps of 0.5 to 12 pixels at image 10")

# --------------------------------------------------------------------------- 5. experiment 4: the wall
ns = ex.run(["def pousser(ordonnees, sens, issue", "grille_fine = np.arange(1, 22.01, 0.25)"])
MUR, VRAIE, LIEUX, pousser, imaginer = ns["MUR"], ns["VRAIE"], ns["LIEUX"], ns["pousser"], ns["imaginer"]
out23 = ex.stored_stream(ex.find_cell("def pousser(ordonnees, sens, issue"))
place_ids = {"devant le mur": "wall", "au bord de la porte": "doorEdge", "devant la porte": "door"}
outcome_ids = {"arrêt": "stop", "avance": "advance", "saut": "jump"}
truth_ids = {"arrêt": "stop", "avance": "advance"}
places = []
for lieu, pid in place_ids.items():
    line = f"{lieu:<22}{len(MUR[lieu, 'arrêt']):>3}  {VRAIE[lieu]:<10}" + "".join(f"{MUR[lieu, i][:, 1].mean():>9.3f}" for i in outcome_ids)
    check(line in out23, f"wall table line {lieu!r} equals the printed table")
    paths = {}
    for issue, oid in outcome_ids.items():
        P, _ = pousser(LIEUX[lieu][:1], 1, issue)
        paths[oid] = r(P[0, :, 0], 6)
    places.append({"id": pid, "ordinates": r(LIEUX[lieu], 6), "cases": int(len(MUR[lieu, "arrêt"])), "truth": truth_ids[VRAIE[lieu]],
                   "surprise": {oid: r(MUR[lieu, issue].mean(0), 6) for issue, oid in outcome_ids.items()},
                   "xRight": paths})
s_adv = MUR["devant le mur", "avance"].mean(0)
check("devant le mur, avance dans le mur : surprise aux images 4 à 7 : " + str(np.round(s_adv[1:], 2)) in out23,
      "advancing into the wall: surprise 0.4, 2.76, 3.8, 1.64 at images 4 to 7")

out24 = ex.stored_stream(ex.find_cell("grille_fine = np.arange(1, 22.01, 0.25)"))
crossing = {"pushes": {}}
for sens, key in [(1, "right"), (-1, "left")]:
    xy = imaginer(LIEUX["devant le mur"], sens)
    x = xy[..., 0]
    passe = ((x - 11.5) * sens > 0).mean(0)
    check(f"x imaginé au 1er pas {x[:, 0].mean():.2f} (de {x[:, 0].min():.2f} à {x[:, 0].max():.2f})" in out24
          and str(np.round(passe, 2)) in out24, f"imagined pushes to the {key}: first step and crossing shares equal cell output")
    crossing["pushes"][key] = {"positions": r(xy, 4), "firstMean": r(float(x[:, 0].mean()), 6),
                               "firstMin": r(float(x[:, 0].min()), 6), "firstMax": r(float(x[:, 0].max()), 6),
                               "crossed": r(passe, 6), "realStop": 8.5 if sens == 1 else 14.5, "noWall": 10.0 if sens == 1 else 13.0}
x_door = imaginer(LIEUX["devant la porte"], 1)[..., 0]
xy_edge = imaginer(LIEUX["devant le mur"], 1, x0=14.0)
check(f"x imaginé au 1er pas {x_door[:, 0].mean():.2f} (vrai monde 10)" in out24
      and str(np.round(xy_edge[..., 0].mean(0), 1)) in out24, "door push 9.77; right-edge push means equal cell output")
crossing["doorFirst"] = r(float(x_door[:, 0].mean()), 6)
src24 = ex.source(ex.find_cell("grille_fine = np.arange(1, 22.01, 0.25)"))
check("x0=14.0" in src24 and "bloqué en x = 22" in out24, "right-edge push starts at x = 14 and is blocked at x = 22")
check("vrai monde 8.5, sans mur 10" in out24 and "vrai monde 14.5, sans mur 13" in out24,
      "real stop 8.5 and 14.5, step without a wall 10 and 13 (cell output)")
# read-back positions inside the solid part of the wall (x between the wall columns, outside the door rows)
inside = lambda q: (q[..., 0] >= ns["MUR_X"][0]) & (q[..., 0] <= ns["MUR_X"][1]) & ((q[..., 1] < ns["PORTE_Y"][0]) | (q[..., 1] > ns["PORTE_Y"][1]))  # noqa: E731
edge_inside = [int(v) for v in inside(xy_edge).sum(0)]
crossing["edge"] = {"positions": r(xy_edge, 4), "meanX": r(xy_edge[..., 0].mean(0), 6), "x0": 14.0, "limit": 22.0,
                    "insideWall": edge_inside}
crossing["ordinates"] = r(LIEUX["devant le mur"], 6)
src23 = ex.source(ex.find_cell("def pousser(ordonnees, sens, issue"))
check('"saut": 6.0' in src23 and "n=8, k=4" in src23 and float(ns["VITESSE"]) == 1.5,
      "wall experiment: jump of 6 pixels at image 4, speed 1.5 pixels per step")
wall = {"places": places, "advanceIntoWall": r(s_adv, 6), "jumpDistance": 6.0, "speed": float(ns["VITESSE"]), "changeImage": 4,
        "normalMean": surprise_data["normalMean"]}

# --------------------------------------------------------------------------- 6. exercise solutions, re-executed
md28 = ex.markdown("**2. Code.**")
blocks = ex.code_blocks("**2. Code.**")
check(len(blocks) == 2, "exercise 2 and 3 code blocks found")
out_ex2 = ex.exec_code(blocks[0], "exercise 2 code")
table = re.findall(r"^\|\s*(\d[\d \u202f\u00a0]*)\|\s*([^|]+)\|\s*([^|]+)\|\s*$", md28, flags=re.M)
sol2 = [(int(re.sub(r"\D", "", a)), num(b), num(c)) for a, b, c in table]
rows2 = []
for line, (n_sol, tr_sol, va_sol) in zip(out_ex2.strip().splitlines(), sol2):
    n_, tr, va = line.split()
    n_, tr, va = int(n_), float(tr), float(va)
    dec = lambda v: len(str(v).split(".")[1]) if "." in str(v) else 0  # noqa: E731
    # With 200 or 576 images the system is ill-conditioned (scikit-learn warns): the validation R2 then depends on
    # the linear-algebra library and the number of threads, so a 1% relative tolerance is allowed for it.
    tol = max(0.5 * 10 ** -max(1, dec(va_sol)), 0.01 * abs(va_sol) if n_ <= 576 else 0)
    check(n_ == n_sol and round(tr, 3) == round(tr_sol, 3) and abs(va - va_sol) <= tol,
          f"exercise 2, {n_} images: training R2 {tr:.3f}, validation R2 {va:.3f} (solution {va_sol:g})")
    rows2.append({"n": n_, "train": r(tr, 6), "val": r(va, 6), "valSolution": va_sol})
check(len(rows2) == 4, "exercise 2: four sizes")

out_ex3 = ex.exec_code(blocks[1], "exercise 3 code")
l1, l2 = out_ex3.strip().splitlines()
vals = lambda s: [float(v) for v in re.findall(r"-?\d+\.\d+", s)]  # noqa: E731
v1, v2 = vals(l1), vals(l2)
sol3 = [num(v) for v in re.findall(r"\(([−\-$\d,{}]+)\)", md28.split("**3. Extension.**")[1].split("<summary>Solution</summary>")[1].split("</details>")[0])]
check(len(sol3) >= 2, "values in parentheses found in the exercise 3 solution")
check(len(v1) == 5 and len(v2) == 4, "exercise 3 prints 5 and 4 straightness values")
expected3 = {"posVal": -0.02, "trained": -0.05}
check(abs(v1[0] - (-0.02)) < 0.005 and abs(v1[4] - (-0.05)) < 0.005 and abs(v1[1] - (-0.22)) < 0.005 and abs(v1[2] - (-0.21)) < 0.005
      and abs(v1[3] - (-0.47)) < 0.005 and abs(v2[0] - 0.33) < 0.005 and abs(v2[1] - 0.33) < 0.005 and abs(v2[2] - (-0.60)) < 0.005
      and abs(v2[3] - 0.90) < 0.005, f"exercise 3 re-run equals the solution: {v1} / {v2}")
check(all(any(abs(s - v) < 0.005 for v in v1 + v2 + [1.0]) for s in sol3),
      "every value quoted in the exercise 3 solution is printed by the re-run (or is the 1.00 of straight positions)")
check("np.linspace(2, 8, 6)" in blocks[1] and "np.arange(8)" in blocks[1], "exercise 3: 6 straight paths of 8 images")
exercises = {
    "overfit": rows2, "pixels": 576,
    "straight": {"validation": {"positions": v1[0], "pixels": v1[1], "untrained": v1[2], "noSigreg": v1[3], "trained": v1[4]},
                 "lines": {"positions": 1.0, "pixels": v2[0], "untrained": v2[1], "noSigreg": v2[2], "trained": v2[3]},
                 "lineCount": 6, "linePoints": 8},
}

# --------------------------------------------------------------------------- 7. what the paper reports (parsed)
md26 = ex.markdown("## 6. Encadré : ce que l'article rapporte sur LeWM")
paper_rows = []
for label, key in [("position de l'agent", "agent"), ("position du bloc", "block"), ("angle du bloc", "angle")]:
    m = re.search(re.escape(label) + r"\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)", md26)
    check(m is not None, f"paper table 1 row {label!r} parsed")
    paper_rows.append({"id": key, "values": [num(v) for v in m.groups()]})
squares = [round(row["values"][0] ** 2, 3) for row in paper_rows]
check(squares == [0.949, 0.972, 0.814] and all(f"{num_:.3f}".replace(".", ",") in md26 for num_ in squares),
      "squares of the paper's linear correlations: 0.949, 0.972, 0.814 (stated in section 6)")
check("184 dimensions" in md26 and "entre 0,01 et 0,2" in md26 and "au-dessus de 80 %" in md26.replace("\u202f", " ").replace("\u00a0", " "),
      "ablations quoted in section 6 (184 dimensions, lambda 0.01 to 0.2, above 80%)")
paper = {"probes": paper_rows, "squares": squares}

# --------------------------------------------------------------------------- 7b. the series on one page
# Every number of the summary table is read from the data files of the other chapters (each written by its own
# export from its own notebook), and checked against the summary written in the notebook (markdown cell 27).
def chapter_data(nn):
    with open(os.path.join(ROOT, "data", f"ch{nn}.json"), encoding="utf-8") as f:
        return json.load(f)


d0, d1, d2, d3, d4, d5 = (chapter_data(f"0{k}") for k in range(6))
md27 = ex.markdown("## 7. Le cours en une page").replace("\u202f", " ").replace("\u00a0", " ")
fr = lambda v, nd: f"{v:.{nd}f}".replace(".", ",")  # noqa: E731
L0, C0 = d0["loop"], d0["collapse"]["key"]
p5 = {p["id"]: p for p in d5["episodes"]["planners"]}
d0s = np.array(d5["episodes"]["d0"])
band = lambda pid, lo, hi: [int(np.array(p5[pid]["success"])[(d0s >= lo) & (d0s < hi)].sum()), int(((d0s >= lo) & (d0s < hi)).sum())]  # noqa: E731
ratio04 = d4["runs"]["0.09"]["eval"]["varTotal"] / d4["runs"]["0"]["eval"]["varTotal"]
series = {
    "ch00": {"stepsWith": L0["with"]["total"], "goals": len(L0["goals"]), "maxSteps": L0["maxStepsPerGoal"],
             "goalsWithout": int(sum(s < L0["maxStepsPerGoal"] for s in L0["without"]["stepsPerGoal"])),
             "varPos10": C0["10"]["varPosition"], "varPosEnd": C0["4000"]["varPosition"]},
    "ch01": {"imageNumbers": d1["cut"]["imageNumbers"], "latent": d1["stages"][-1]["numbers"],
             "vit": d1["params"]["vit"], "encoder": d1["params"]["encoder"]},
    "ch02": {"varWithout": d2["jepa"]["runs"]["0.0"]["variance"][-1], "varWith": d2["jepa"]["runs"]["0.09"]["variance"][-1]},
    "ch03": {"free1First": d3["rollout"]["free1"][0], "causal1First": d3["rollout"]["causal1"][0],
             "free3Last": d3["rollout"]["free3"][-1], "causal3Last": d3["rollout"]["causal3"][-1]},
    "ch04": {"params": d4["model"]["total"], "varRatio": ratio04, "varRatioRounded": int(ratio04 // 10000 * 10000),
             "errorFirst": d4["rollout"]["error"][0], "errorLast": d4["rollout"]["error"][-1], "horizon": d4["rollout"]["horizon"]},
    "ch05": {"model": sum(p5["model"]["success"]), "n": d5["episodes"]["n"], "upper": sum(p5["worldPath"]["success"]),
             "near": band("model", 0, 6), "far": band("model", 12, 40), "perPixel": d5["maps"]["bins"][0]["perPixel"],
             "randomDistance": d5["maps"]["randomDistance"],
             "lewm": [{"name": t["name"], "k": t["k"], "n": t["n"]} for t in d5["lewm"]["tasks"]]},
}
S0, S1, S2, S3, S4, S5 = (series[f"ch0{k}"] for k in range(6))
check(f"avec elle, {S0['stepsWith']} pas" in md27 and f"de {fr(S0['varPos10'], 2)} à {fr(S0['varPosEnd'], 3)}" in md27
      and "aucun des trois buts" in md27 and S0["goalsWithout"] == 0 and S0["goals"] == 3,
      "series, chapter 00: 36 steps, none of the 3 goals without comparison, 1.79 to 0.085 (ch00.json and the summary)")
check(f"{S1['imageNumbers']:,}".replace(",", " ") + f" nombres résumés en {S1['latent']}" in md27 and f"{fr(S1['vit'] / 1e6, 2)} M" in md27,
      "series, chapter 01: 150,528 numbers into 192, ViT of 5.50 M (ch01.json and the summary)")
check("$" + fr(S2["varWithout"] / 1e-5, 1).replace(",", "{,}") + " \\times 10^{-5}$ contre " + fr(S2["varWith"], 1) in md27,
      "series, chapter 02: variance 1.3e-5 without SIGReg, 1.8 with it (ch02.json and the summary)")
check(f"({fr(S3['free1First'], 2)} au premier pas contre {fr(S3['causal1First'], 2)})" in md27,
      "series, chapter 03: roll-out from one image, 1.84 without the mask against 0.60 (ch03.json and the summary)")
check(f"{S4['params']:,}".replace(",", " ") in md27 and f"{S4['varRatioRounded']:,}".replace(",", " ") + " fois plus faible" in md27
      and f"{fr(S4['errorFirst'], 3)} à 1 pas et {fr(S4['errorLast'], 3)} à {S4['horizon']} pas" in md27,
      "series, chapter 04: 227,632 parameters, variance 140,000 times lower, error 0.008 to 0.128 (ch04.json and the summary)")
check(f"{S5['model']} buts atteints sur {S5['n']}, contre {S5['upper']}" in md27
      and f"{S5['near'][0]} sur {S5['near'][1]} à moins de 6 pixels, {S5['far'][0]} sur {S5['far'][1]}" in md27
      and f"{fr(S5['perPixel'], 1)} par pixel" in md27 and fr(S5["randomDistance"], 2) in md27,
      "series, chapter 05: 31 of 100, 100, 11/11 and 3/65; 0.8 per pixel and 3.80 (ch05.json and the summary)")
check([(t["k"], t["n"]) for t in S5["lewm"]] == [(t["k"], t["n"]) for t in d0["real"]["tasks"]],
      "real LeWM results identical in ch00.json and ch05.json")

# --------------------------------------------------------------------------- 8. write
data = {"world": world, "controls": controls, "probes": probes, "maps": maps, "geometry": geometry, "surprise": surprise_data,
        "wall": wall, "crossing": crossing, "exercises": exercises, "paper": paper, "series": series}
fixture = {
    # internal provenance: kept out of the published JSON
    "sources": {"06_sans_sigreg.pt": sha256(os.path.join(WM, "resultats", "06_sans_sigreg.pt")),
                "04_mini_jepa.pt": sha256(os.path.join(WM, "resultats", "04_mini_jepa.pt")),
                "04_donnees.npz": sha256(os.path.join(WM, "resultats", "04_donnees.npz"))},
    "maps": fixture_maps,
    "surpriseRatios": {f"{c['kind']}{c['size']:g}": c["ratio"] for c in conds},
    "crossed": {k: v["crossed"] for k, v in crossing["pushes"].items()},
    "edgeInside": edge_inside,
    "probeX": {rep_ids[n]: {"linear": SCORES[n]["lu x"][choix].tolist(), "neighbours": SCORES[n]["voisins x"][choix].tolist()}
               for n in REPR},
    "trueX": x_val[choix].tolist(),
}
ex.write(data, fixture=fixture)
