"""Export the data of chapter 04 (The training loop) for the WM course website.

Run with Python 3.11 (numpy, matplotlib, nbformat, torch):

    python scripts/export_ch04.py [--fresh]

What it does
1. Re-executes, in order, the code cells of the executed notebook notebooks/04_training_loop.ipynb
   (the two-room world, the small JEPA, one training step, the four trainings read from their caches in
   resultats/04_*.json and resultats/04_mini_jepa.pt, the evaluation, the multi-step imagination) on one CPU
   core, and stops unless every printed output is identical to the output stored in the notebook. Nothing is
   written into notebooks/ (the data file 04_donnees.npz already exists, so cell 5 does not rewrite it).
2. Reads the variables of those cells and computes, with the notebook's own functions, the arrays the figures
   need (one recorded trajectory, the training logs, the imagined trajectory of the validation example).
3. Executes the solutions of exercises 2 and 3 (written in the notebook's last markdown cell) and checks the
   values the solution text states. Exercise 3 runs the solution's code block twice (with a stop-gradient, then
   also without batch normalization), a few minutes on one core; its results are stored in
   scripts/fixtures/ch04_check.json with the notebook's SHA-256, the hash of the code run and the PyTorch version,
   and reused while all three are unchanged (option --fresh recomputes them).
4. Writes data/ch04.json and scripts/fixtures/ch04_check.json (arrays used only by
   scripts/check_ch04.ts to test the TypeScript port of the world, and the exercise 3 results).

Nothing is typed by hand from the notebook: every value is computed or parsed, and the set-up values written in the
JSON (sizes of the model, settings of the training) are checked against the notebook's code.
"""
import json
import os
import re
import sys
import hashlib
import inspect
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exportlib import Exporter, r, REELS, sha256  # noqa: E402

FRESH = "--fresh" in sys.argv
ex = Exporter("04", "04_training_loop.ipynb")
check = ex.check


def f2(x, nd):
    """x as printed with nd decimals."""
    return float(f"{float(x):.{nd}f}")


def run(signature):
    i = ex.find_cell(signature)
    return ex.exec_code(ex.source(i), f"cell {i} ({signature!r})", compare_with=i)


# --------------------------------------------------------------------------- 1. re-execute the notebook
t0 = time.time()
data_file = os.path.join(os.path.dirname(ex.notebook_path), "resultats", "04_donnees.npz")
check(os.path.exists(data_file), "resultats/04_donnees.npz exists, so cell 5 does not rewrite it")
data_mtime = os.path.getmtime(data_file)

run("import copy")
import torch  # noqa: E402  (imported by the notebook's first cell)

torch.set_num_threads(1)
ns = ex.ns
run("# Le monde jouet de WM 04")
out_data = run("POS_APP, ACT_APP, TEI_APP = generer(2000")
j_train, instants = int(ns["j"]), [int(t) for t in ns["instants"]]   # cell 29 reuses the name j
run("# Le mini-JEPA de WM 04")
out_params = run("parties = {")
run("def sigreg(z, n_projections=256")
run("def tirer_lot(taille, rng):")
out_step = run("images, actions = tirer_lot(64, np.random.default_rng(0))")
step_images = ns["images"].clone()
step_actions = ns["actions"].clone()
run("def rang_effectif(z):")
run("def entrainer(lam, n_iter=1000")
out_train = run('CHEMIN_POIDS = "resultats/04_mini_jepa.pt"')
run("def plus_proches(")
out_sans = run("def entrainer_et_evaluer(")
out_roll = run("H = 15")
out_sweep = run("balayage = {0.0: sans")
print(f"notebook cells re-executed in {time.time() - t0:.1f} s")
check(torch.get_num_threads() == 1, "PyTorch limited to one CPU core")
check(os.path.getmtime(data_file) == data_mtime, "resultats/04_donnees.npz untouched")

# --------------------------------------------------------------------------- 2. the world and the data
TAILLE, RAYON, VITESSE = int(ns["TAILLE"]), float(ns["RAYON"]), float(ns["VITESSE"])
MUR_X, PORTE_Y = [float(v) for v in ns["MUR_X"]], [float(v) for v in ns["PORTE_Y"]]
FOND = ns["FOND"]
wall_cols = [int(c) for c in np.where(FOND[0] > 0)[0]]
door_rows = [int(rw) for rw in np.where(FOND[:, wall_cols[0]] == 0)[0]]
check(wall_cols == [11, 12] and door_rows == list(range(9, 15)) and float(FOND[0, 11]) == 0.5,
      "wall on columns 11 and 12 (grey 0.5), door on rows 9 to 14")
POS_APP, ACT_APP, TEI_APP = ns["POS_APP"], ns["ACT_APP"], ns["TEI_APP"]
POS_VAL, ACT_VAL = ns["POS_VAL"], ns["ACT_VAL"]
gene, traverse = ns["gene"], ns["traverse"]
lines = out_data.strip().split("\n")
check(f"{gene.mean():.1%}" in lines[1] and f"{traverse.sum()} ({traverse.mean():.2%})" in lines[2]
      and f"{traverse.any(1).sum()} trajectoires sur 2 000" in lines[2], "data statistics as printed")
check(abs(TEI_APP.min() - 0.6) < 0.01 and abs(TEI_APP.max() - 1.0) < 0.01, "brightness of the agent between 0.6 and 1")
world = {
    "size": TAILLE, "radius": RAYON, "speed": VITESSE, "wallX": MUR_X, "doorY": PORTE_Y,
    "wallColumns": wall_cols, "doorRows": [door_rows[0], door_rows[-1]], "wallGrey": 0.5, "tintRange": [0.6, 1.0],
    "trainTrajectories": int(POS_APP.shape[0]), "length": int(POS_APP.shape[1]), "valTrajectories": int(POS_VAL.shape[0]),
    "trainImages": int(POS_APP.shape[0] * POS_APP.shape[1]), "transitions": int(ACT_APP.shape[0] * ACT_APP.shape[1]),
    "modified": float(gene.mean()), "crossings": int(traverse.sum()), "crossingShare": float(traverse.mean()),
    "crossingTrajectories": int(traverse.any(1).sum()),
    "example": {"index": j_train, "positions": r(POS_APP[j_train], 6), "actions": r(ACT_APP[j_train], 6),
                "tint": float(TEI_APP[j_train]), "frames": instants},
}
xs = POS_APP[j_train, instants, 0]
check(f2(xs[0], 1) == 8.7 and f2(xs[-1], 1) == 14.9, "the example crosses from x = 8.7 to x = 14.9 (NB md 6)")

# fixture: the world's dynamics and rendering, to test the TypeScript port
pas_monde, rendre, interdit = ns["pas_monde"], ns["rendre"], ns["interdit"]
rng = np.random.default_rng(42)
p_test = np.concatenate([rng.uniform(RAYON, TAILLE - 1 - RAYON, (300, 2)),
                         np.c_[rng.uniform(8, 15, 300), rng.uniform(1, 22, 300)]])     # half of them near the wall
p_test = p_test[~interdit(p_test)]
a_test = rng.uniform(-1.3, 1.3, (len(p_test), 2))
# plus pushes straight into the wall from both rooms, which the wall stops
p_push = np.c_[np.r_[rng.uniform(8.6, 9.4, 20), rng.uniform(13.6, 14.4, 20)], np.r_[rng.uniform(1, 8, 20), rng.uniform(16, 22, 20)]]
a_push = np.c_[np.r_[np.ones(20), -np.ones(20)], np.zeros(40)]
p_test, a_test = np.r_[p_test, p_push], np.r_[a_test, a_push]
q_test = pas_monde(p_test, a_test)
render_cases = [{"p": [5.3, 7.9], "tint": 0.83}, {"p": [11.6, 11.2], "tint": 1.0}, {"p": [20.0, 3.5], "tint": 0.6}]
renders = [rendre(np.array(c["p"]), np.array(c["tint"])).tolist() for c in render_cases]

# --------------------------------------------------------------------------- 3. the model
modele = ns["modele"]
counts = {}
for line in out_params.strip().split("\n"):
    m = re.match(r"(.+?)\s{2,}([\d ]+?)(?:\s+soit|$)", line.strip())
    counts[m.group(1).strip()] = int(m.group(2).replace(" ", ""))
parts = [("encoder", "encodeur (CNN)"), ("projector", "projecteur"), ("action", "encodeur d'action"),
         ("predictor", "prédicteur (blocs et couches d'entrée)"), ("predProjector", "projecteur du prédicteur")]
total = sum(p.numel() for p in modele.parameters())
params = {k: counts[name] for k, name in parts}
params["position"] = total - sum(params.values())
check(total == counts["total (avec le plongement de position)"] == 227632 and params["position"] == 3 * 8,
      "227,632 parameters, 24 of them for the temporal position embedding (3 x 8)")
source_md = open(os.path.join(REELS, "SOURCE.md"), encoding="utf-8").read()
nums = [int(re.sub(r"\D", "", s)) for s in re.findall(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+", source_md)]
lewm = {"total": nums[0], "encoder": nums[1], "predictor": nums[2]}
check(lewm == {"total": 18034478, "encoder": 5501376, "predictor": 10791360}, "LeWM counts from SOURCE.md")
check(f"soit {round(18.0e6 / total)} fois moins" in out_params, "79 times fewer than LeWM (printed)")
model = {"latentDim": int(ns["D"]), "width": 64, "blocks": 2, "heads": 4, "hidden": 256, "context": 3,
         "params": params, "total": total, "lewm": lewm, "lewmOverMini": round(18.0e6 / total)}

# --------------------------------------------------------------------------- 4. one training step
# the example shown: first sub-trajectory of the batch drawn by tirer_lot(64, default_rng(0))
rng0 = np.random.default_rng(0)
i0 = rng0.integers(0, len(ns["IMAGES_APP"]), 64)[:, None]
t0_ = rng0.integers(0, ns["IMAGES_APP"].shape[1] - 3, 64)[:, None] + np.arange(4)
ti, tt = int(i0[0, 0]), [int(v) for v in t0_[0]]
check(torch.equal(step_images[0], torch.from_numpy(ns["IMAGES_APP"][ti, tt]).float() / 255)
      and np.allclose(step_actions[0].numpy(), ACT_APP[ti, tt[:3]]), "the example of the batch is trajectory i, images t to t + 3")
m = re.search(r"perte de prédiction ([\d.]+), SIGReg ([\d.]+), perte totale [\d.]+ \+ 0.09 x [\d.]+ = ([\d.]+)", out_step)
mv = re.search(r"variance totale des 256 latents du lot : ([\d.]+)", out_step)
mg = re.search(r"de même taille \(4 x 64 x 8\) : ([\d.]+)", out_step)
step = {"batch": 64, "trajectory": ti, "times": tt, "positions": r(POS_APP[ti, tt], 6), "tint": float(TEI_APP[ti]),
        "actions": r(ACT_APP[ti, tt[:3]], 6), "pred": float(m.group(1)), "sigreg": float(m.group(2)),
        "total": float(m.group(3)), "variance": float(mv.group(1)), "gaussian": float(mg.group(1)),
        "directions": int(ns["N_DIRECTIONS"]), "lambda": 0.09}
check(step["pred"] == 0.1995 and step["sigreg"] == 23.64 and step["gaussian"] == 1.05, "first step as printed")

# --------------------------------------------------------------------------- 5. the trainings
hist_ref, sans = ns["hist_ref"], ns["sans"]
balayage = ns["balayage"]
eval_ref = ns["eval_ref"]


def hist_out(h):
    return {"iteration": h["iteration"], "pred": r(h["pred"], 6), "sigreg": r(h["sigreg"], 6),
            "variances": r(h["variances"], 5), "rank": r(h["rang"], 6), "cosine": r(h["cosinus"], 5),
            "lr": r(h["pas"], 6)}


def eval_out(e):
    return {"varTotal": e["var_totale"], "rank": e["rang"], "r2": e["r2_position"], "error": r(e["erreur"], 6),
            "copy": r(e["copie"], 6)}


runs = {}
for lam in sorted(balayage):
    key = f"{lam:g}"
    runs[key] = {"lambda": lam, "hist": hist_out(balayage[lam]["hist"]), "eval": eval_out(balayage[lam]["eval"])}
check(sorted(runs) == ["0", "0.01", "0.09", "1"], "four trainings: lambda 0, 0.01, 0.09, 1")
check(runs["0.09"]["hist"]["iteration"] == list(range(0, 1001, 50)), "logs every 50 iterations, 0 to 1,000")
# printed checks of the training cell
for k, line in zip([0, 1, 2, 4, 10, 20], [l for l in out_train.split("\n") if l.startswith("itération")]):
    check(f"{hist_ref['pred'][k]:.4f}" in line and f"{hist_ref['sigreg'][k]:6.2f}" in line
          and f"{np.sum(hist_ref['variances'][k]):.2f}" in line, f"reference training at iteration {hist_ref['iteration'][k]} as printed")
mm = re.search(r"moyenne sur 30 lots : ([\d.]+) en mode entraînement, ([\d.]+) en mode évaluation", out_train)
check(mm is not None, "final SIGReg in training and evaluation modes printed")
training = {"iterations": 1000, "batch": 64, "lrMax": 1e-3, "weightDecay": 1e-3, "warmup": 50, "clip": 1.0,
            "sigregTrainMode": float(mm.group(1)), "sigregEvalMode": float(mm.group(2)), "lots": 30,
            "durationMin": round(json.load(open(os.path.join(os.path.dirname(ex.notebook_path), "resultats", "04_reference.json")))["duree_s"] / 60, 1)}
check(training["durationMin"] == 2.3 and "2.3 min" in out_train, "reference training took 2.3 min (cache metadata, printed)")
below = [it for it, s in zip(hist_ref["iteration"], hist_ref["sigreg"]) if s < 1.05]
check(below[0] == 150, "SIGReg below 1.05 from iteration 150 (NB md 22)")
# printed checks of the comparison and the sweep
check(f"{eval_ref['var_totale']:.2e}" in out_sans and f"{sans['eval']['var_totale']:.2e}" in out_sans
      and f"{sans['eval']['rang']:.2f}" in out_sans and f"{eval_ref['r2_position']:.3f}" in out_sans,
      "validation table with and without SIGReg as printed")
for l in [0.0, 0.01, 0.09, 1.0]:
    hh, e = balayage[l]["hist"], balayage[l]["eval"]
    line = f"{l:>5} {hh['pred'][-1]:>12.2e} {hh['sigreg'][-1]:>12.2f} {e['var_totale']:>15.2e} {e['rang']:>6.2f} " \
           f"{e['r2_position']:>11.3f} {e['erreur'][0]:>14.3f} {e['erreur'][9]:>9.3f}"
    check(line in out_sweep, f"sweep line lambda = {l} as printed")
cos = np.array(hist_ref["cosinus"])
check(f"{cos[0]:+.2f}" == "-0.41" and f"{cos[1:4].mean():+.2f}" in out_sweep and f"{cos[4:].mean():+.2f}" in out_sweep,
      "gradient cosine as printed")
check(all(c < 0 for c in cos[-5:]), "the last five cosines (iterations 800 to 1,000) are negative (NB md 33)")
var_last_sans = np.array(sans["hist"]["variances"][-1])

# --------------------------------------------------------------------------- 6. imagining several steps
H = int(ns["H"])
ec_im, ec_lec, ec_imm = ns["ecart_imagine"], ns["ecart_lecture"], ns["ecart_immobile"]
j_val = int(ns["j"])
lire = ns["lire"]
imag_pos = lire(ns["imagines"][j_val:j_val + 1])[0]
rollout = {"horizon": H, "error": r(eval_ref["erreur"], 6), "copy": r(eval_ref["copie"], 6),
           "pixel": r(ec_im.mean(0), 6), "pixelStill": r(ec_imm.mean(0), 6), "reading": float(ec_lec.mean()),
           "neighbours": 10, "bank": int(ns["BANQUE_IMAGES"].shape[0] * ns["BANQUE_IMAGES"].shape[1]),
           "example": {"index": j_val, "real": r(POS_VAL[j_val, :3 + H], 6), "imagined": r(imag_pos, 6),
                       "gap": r(ec_im[j_val], 6), "tint": float(ns["TEI_VAL"][j_val])}}
for k, line in zip([0, 4, 9, 14], [l for l in out_roll.split("\n") if "pas : erreur relative" in l]):
    check(f"{eval_ref['erreur'][k]:.3f}" in line and f"{ec_im[:, k].mean():.2f} px" in line
          and f"{ec_imm[:, k].mean():.2f} px" in line, f"rollout at {k + 1} steps as printed")
check(f"trajectoire {j_val} : écart de la position imaginée de {ec_im[j_val].mean():.2f} px" in out_roll, "example trajectory as printed")
check(rollout["bank"] == 10000, "neighbours searched among 10,000 training images")

# --------------------------------------------------------------------------- 7. exercises
# Exercise 2: the solution code as written, then the same with zero actions; positions read as in section 6.
blocks = [b for b in ex.code_blocks("**2. Code.**") if "melangees" in b]
check(len(blocks) == 1 and "melangees[:, 2:] = ACT_VAL[perm, 2:]" in blocks[0], "exercise 2 code found")
ex.exec_code(blocks[0], "exercise 2 solution (shuffled plans)")
err_shuf = ns["err"].numpy()
pix_shuf = np.linalg.norm(lire(ns["imag"]) - ns["vraie"], axis=-1).mean(0)
ex.exec_code(blocks[0].replace("melangees = ACT_VAL.copy()\nmelangees[:, 2:] = ACT_VAL[perm, 2:]", "melangees = np.zeros_like(ACT_VAL)")
             .replace("melangees[:, 2:] = ACT_VAL[perm, 2:]         # a_3, a_4, ... pris à une autre trajectoire\n", ""),
             "exercise 2 solution (zero actions)")
err_zero = ns["err"].numpy()
pix_zero = np.linalg.norm(lire(ns["imag"]) - ns["vraie"], axis=-1).mean(0)
check(float(np.abs(ns["melangees"]).max()) == 0.0, "zero actions really used")
sol2 = ex.markdown("**2. Code.**")
check([f"{v:.3f}".replace(".", ",") for v in err_shuf[[0, 4, 14]]] == ["0,253", "1,001", "1,417"]
      and [f"{v:.3f}".replace(".", ",") for v in err_zero[[0, 4, 14]]] == ["0,142", "0,573", "1,248"],
      "exercise 2: relative errors as the solution states")
check([f2(v, 2) for v in pix_shuf[[0, 14]]] == [1.51, 4.90] and [f2(v, 2) for v in pix_zero[[0, 14]]] == [1.13, 3.92],
      "exercise 2: pixel errors as the solution states")
check("0,253" in sol2 and "4,90" in sol2, "exercise 2 solution text found")

# Exercise 3: the solution's code block (stop-gradient, lambda = 0), run as written; then the same block with the batch
# normalization removed from reseau_bn, as the solution text describes (it gives no code for that variant). The two
# trainings take a few minutes: their results are stored in scripts/fixtures/ch04_check.json with the notebook's hash,
# the hash of the code run here and the PyTorch version, and reused while all three are unchanged (--fresh recomputes).
blocks3 = [b for b in ex.code_blocks("**3. Extension.**") if "arret_gradient=True" in b]
check(len(blocks3) == 1 and "e_sg = evaluer(m_sg)" in blocks3[0], "exercise 3 code found")
NOBN_SRC = ("def reseau_bn(entree, cachee, sortie):\n"
            "    return nn.Sequential(nn.Linear(entree, cachee), nn.GELU(), nn.Linear(cachee, sortie))\n")
key = {"notebookSha256": sha256(ex.notebook_path),
       "codeSha256": hashlib.sha256((blocks3[0] + NOBN_SRC).encode("utf-8")).hexdigest(),
       "torch": torch.__version__}
ex3 = None
if os.path.exists(ex.out_check) and not FRESH:
    with open(ex.out_check, encoding="utf-8") as f:
        old = json.load(f).get("exerciseCache")
    if old and all(old.get(k) == v for k, v in key.items()):
        ex3 = old
        print("exercise 3: trainings read from scripts/fixtures/ch04_check.json (notebook, code and PyTorch unchanged)")
if ex3 is None:
    t1 = time.time()
    ex.exec_code(blocks3[0], "exercise 3 solution (stop-gradient)")
    hist_sg, e_sg = ns["hist_sg"], ns["e_sg"]
    reseau_bn = ns["reseau_bn"]
    ex.exec_code(NOBN_SRC, "exercise 3: reseau_bn without batch normalization")
    try:
        ex.exec_code(blocks3[0], "exercise 3 solution (stop-gradient, no batch normalization)")
        hist_nobn, e_nobn = ns["hist_sg"], ns["e_sg"]
    finally:
        ns["reseau_bn"] = reseau_bn
    ex3 = dict(key, date=time.strftime("%Y-%m-%d"), seconds=round(time.time() - t1),
               stop={"varBatch": [float(np.sum(v)) for v in hist_sg["variances"]], "sigreg": hist_sg["sigreg"],
                     "varTotal": e_sg["var_totale"], "rank": e_sg["rang"], "r2": e_sg["r2_position"],
                     "error10": e_sg["erreur"][9], "varsLast": hist_sg["variances"][-1]},
               noBatchNorm={"varBatch": [float(np.sum(v)) for v in hist_nobn["variances"]], "varTotal": e_nobn["var_totale"],
                            "r2": e_nobn["r2_position"], "error1": e_nobn["erreur"][0]})
    ex3 = r(ex3, 6)
    print(f"exercise 3: two trainings in {ex3['seconds']} s")
st, nb = ex3["stop"], ex3["noBatchNorm"]
sol3 = ex.markdown("**3. Extension.**")
# the solution text says 32,7 at iteration 200; the run gives 32.646 (32.6 at one decimal), a rounding slip of the text
check(f2(st["varBatch"][4], 1) == 32.6 and f2(st["varTotal"], 1) == 33.8 and f2(st["r2"], 3) == 0.999
      and f2(st["error10"], 3) == 0.028 and f2(st["rank"], 2) == 5.43 and f2(st["sigreg"][-1], 1) == 23.5,
      "exercise 3 (stop-gradient): 32.7 at iteration 200, 33.8, R2 0.999, 0.028 at 10 steps, rank 5.43, SIGReg 23.5")
check(f2(min(st["varsLast"]), 1) == 1.4 and f2(max(st["varsLast"]), 1) == 6.6, "exercise 3: per-dimension variances 1.4 to 6.6 (last batch)")
check(round(nb["varTotal"] * 1e6) == 2 and f2(nb["error1"], 2) == 0.97 and f2(nb["r2"], 2) == 0.98
      and round(nb["varBatch"][0] * 1e6) == 2, "exercise 3 (no batch normalization): variance about 2e-6 from the start, 0.97, R2 0.98")
check("32,7" in sol3 and "5,43" in sol3 and "0,97" in sol3, "exercise 3 solution text found")
ex3_out = {"stop": {"varBatch200": st["varBatch"][4], "varStart": st["varBatch"][0], "varTotal": st["varTotal"], "rank": st["rank"],
                    "r2": st["r2"], "error10": st["error10"], "varMin": min(st["varsLast"]), "varMax": max(st["varsLast"]),
                    "sigreg": st["sigreg"][-1]},
           "noBatchNorm": {"varTotal": nb["varTotal"], "varStart": nb["varBatch"][0], "r2": nb["r2"], "error1": nb["error1"]}}

exercises = {"ex2": {"shuffled": r(err_shuf, 6), "zero": r(err_zero, 6), "pixShuffled": r(pix_shuf, 6), "pixZero": r(pix_zero, 6)},
             "ex3": ex3_out}

# --------------------------------------------------------------------------- 8. LeWM's configuration (NB md 34), checked
md34 = ex.markdown("## 8. Encadré : la configuration réelle de LeWM")
for s in ["pas $5 \\times 10^{-5}$", "décroissance des poids $10^{-3}$", "bfloat16", "1 024 directions, 17 points",
          "`max_epochs: 100`", "10 époques pour chacun des quatre environnements", "norme 1,0", "*frameskip* 5"]:
    check(s in md34, f"LeWM configuration: {s!r} in NB md 34")
check("128 dans LeWM" in ex.markdown("## 4. Expérience 1 : l'entraînement"), "LeWM batch of 128 (NB md 17)")

# --------------------------------------------------------------------------- 9. set-up values written in the JSON, checked
check(modele.entree.out_features == model["width"] == 64 and len(modele.blocs) == model["blocks"] == 2
      and modele.blocs[0].attention.num_heads == model["heads"] == 4 and modele.projecteur[0].out_features == model["hidden"] == 256
      and modele.position.shape[1] == model["context"] == 3 and modele.projecteur[-1].out_features == model["latentDim"],
      "small JEPA: width 64, 2 blocks, 4 heads, hidden layer 256, context 3")
check(isinstance(modele.projecteur[1], ns["nn"].BatchNorm1d) and modele.projecteur[1].num_features == 256,
      "the projector's batch normalization acts on its 256 hidden units")
esig = inspect.signature(ns["entrainer"]).parameters
src19 = ex.source(ex.find_cell("def entrainer(lam, n_iter=1000"))
check(esig["n_iter"].default == training["iterations"] and esig["lot"].default == training["batch"] == step["batch"]
      and esig["pas_max"].default == training["lrMax"] and "weight_decay=1e-3" in src19 and training["weightDecay"] == 1e-3
      and "chauffe = n_iter // 20" in src19 and training["iterations"] // 20 == training["warmup"]
      and "clip_grad_norm_(modele.parameters(), 1.0)" in src19 and training["clip"] == 1.0,
      "training: 1,000 iterations, batches of 64, AdamW 1e-3 with weight decay 1e-3, warmup 50, clipping 1.0")
src21 = ex.source(ex.find_cell('CHEMIN_POIDS = "resultats/04_mini_jepa.pt"'))
check(src21.count("for _ in range(30)") == 2 and training["lots"] == 30 and "entrainer(lam=0.09)" in src21
      and "lam=0.09" in ex.source(ex.find_cell("images, actions = tirer_lot(64, np.random.default_rng(0))")) and step["lambda"] == 0.09,
      "30 new batches; lambda 0.09 for the reference training and the first step")
check(inspect.signature(ns["plus_proches"]).parameters["k"].default == rollout["neighbours"] == 10, "10 nearest neighbours")

data = {"world": world, "model": model, "step": step, "training": training, "runs": runs,
        "sansVarLast": r(var_last_sans, 4), "rollout": rollout, "exercises": exercises}
fixture = {"dynamics": {"p": p_test.tolist(), "a": a_test.tolist(), "q": q_test.tolist()},
           "render": {"cases": render_cases, "images": renders},
           "exerciseCache": ex3}
ex.write(r(data, 8), fixture=fixture)
print(f"total {time.time() - t0:.0f} s")
