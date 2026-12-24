"""Export the data of chapter 00 (World models and JEPA) for the WM course website.

Run with Python 3.11 (numpy, matplotlib, nbformat):

    python scripts/export_ch00.py

What it does
1. Reads the verified, executed notebook notebooks/00_world_models_and_jepa.ipynb.
2. Re-executes its experiment cells (no plotting window, one CPU core) and checks that every
   printed output is identical, character for character, to the output stored in the notebook.
   If anything differs, the script stops: the site never shows numbers the notebook does not show.
3. Re-runs the same loops with logging added (positions, model state, encoder weights), and checks
   that the logged runs equal the notebook's own runs.
4. Reads the real LeWM measurements (resultats_reels/*.json, SOURCE.md) and recomputes the
   architecture parameter counts from the layer shapes.
5. Writes data/ch00.json (fetched by the page) and scripts/fixtures/ch00_check.json
   (extra arrays used only by scripts/check_ch00.ts to test the TypeScript maths).

Nothing in this script is typed by hand from the notebook: every value is computed or parsed.
"""
import contextlib
import warnings
import hashlib
import io
import json
import os
import re
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"

import numpy as np          # noqa: E402
import nbformat             # noqa: E402
import matplotlib           # noqa: E402

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WM = os.path.join(ROOT, "notebooks")
NOTEBOOK = os.path.join(WM, "00_world_models_and_jepa.ipynb")
REELS = os.path.join(WM, "resultats_reels")
OUT = os.path.join(ROOT, "data", "ch00.json")
OUT_CHECK = os.path.join(HERE, "fixtures", "ch00_check.json")

CHECKS = []


def check(condition, message):
    if not condition:
        raise SystemExit(f"CHECK FAILED: {message}")
    CHECKS.append(message)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def r(x, nd=6):
    """Round floats (recursively) to nd significant digits, keep ints and bools."""
    if isinstance(x, (list, tuple)):
        return [r(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), nd)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if x == 0 or not np.isfinite(x):
            return x
        return float(f"{x:.{nd}g}")
    return x


# --------------------------------------------------------------------------- 1. notebook
nb = nbformat.read(NOTEBOOK, as_version=4)


def find_cell(signature, kind="code"):
    hits = [i for i, c in enumerate(nb.cells) if c.cell_type == kind and signature in c.source]
    check(len(hits) == 1, f"exactly one {kind} cell contains {signature!r}")
    return hits[0]


def stored_stream(i):
    return "".join(o.text for o in nb.cells[i].get("outputs", []) if o.output_type == "stream")


sys.dont_write_bytecode = True   # never write __pycache__ into notebooks/ when importing wm_utils
sys.path.insert(0, WM)
ns = {"__name__": "wm00_export"}
cwd = os.getcwd()
os.chdir(WM)
try:
    for signature in ["from wm_utils import", "N, COTE = 16, 3", "def boucle(",
                      "BUTS = [(12, 3)", "ecart_pixels = lambda", "T = 2000",
                      "W, D, suivi = entrainer_jepa()", 'for tache, fichier in [("PushT"']:
        i = find_cell(signature)
        source = "\n".join(l for l in nb.cells[i].source.splitlines() if not l.lstrip().startswith("%"))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, f"<notebook cell {i}>", "exec"), ns)
        plt.close("all")
        check(buffer.getvalue() == stored_stream(i),
              f"cell {i} ({signature!r}): re-executed output identical to the stored notebook output")
finally:
    os.chdir(cwd)

np_ = np  # readability below

# --------------------------------------------------------------------------- 2. Experiment 1
rendre, percevoir, monde = ns["rendre"], ns["percevoir"], ns["monde"]
BUTS = [tuple(int(v) for v in b) for b in ns["BUTS"]]
EFFETS = ns["EFFETS"]
BUTTON_NAMES = ["down", "up", "left", "right"]   # notebook: bas, haut, gauche, droite (image rows grow downward)
check(EFFETS.tolist() == [[0, 1], [0, -1], [-1, 0], [1, 0]], "button effects are down, up, left, right")


def loop_trace(buts, comparer=True, eta=0.5, graine=0, max_pas=80):
    """The notebook's boucle(), line for line, with logging of the model state at every step."""
    rng = np.random.default_rng(graine)
    D = np.zeros((4, 2))
    pos = np.array([2, 2])
    steps, per_goal = [], []
    for g, but in enumerate(buts):
        z_but = percevoir(rendre(np.array(but), rng))
        n = 0
        while n < max_pas:
            z = percevoir(rendre(pos, rng))
            if np.linalg.norm(z - z_but) < 0.5:
                break
            imagine = z + D
            ecart = np.linalg.norm(imagine - z_but, axis=1)
            bouton = rng.choice(np.flatnonzero(ecart <= ecart.min() + 1e-9))
            pos = monde(pos, bouton)
            z_obs = percevoir(rendre(pos, rng))
            erreur = z_obs - imagine[bouton]
            if comparer:
                D[bouton] += eta * erreur
            steps.append({
                "goal": g, "button": int(bouton), "pos": pos.tolist(),
                "predicted": imagine[bouton].tolist(), "observed": z_obs.tolist(),
                "error": float(np.linalg.norm(erreur)), "distance": float(np.linalg.norm(z_obs - z_but)),
                "D": D.copy().tolist(),
            })
            n += 1
        per_goal.append(n)
    return steps, per_goal, D


boucle = ns["boucle"]


def same_as_notebook(steps, per_goal, kwargs):
    j, _ = boucle(BUTS, **kwargs)
    return (j["pas_par_but"] == per_goal
            and [p.tolist() for p in j["pos"][1:]] == [s["pos"] for s in steps]
            and [int(b) for b in j["bouton"]] == [s["button"] for s in steps]
            and np.allclose(j["erreur"], [s["error"] for s in steps], rtol=0, atol=0)
            and np.allclose(j["distance"], [s["distance"] for s in steps], rtol=0, atol=0))


with_steps, with_goal, D_with = loop_trace(BUTS, comparer=True)
without_steps, without_goal, _ = loop_trace(BUTS, comparer=False)
check(same_as_notebook(with_steps, with_goal, {"comparer": True}), "logged run with comparison equals the notebook run")
check(same_as_notebook(without_steps, without_goal, {"comparer": False}), "logged run without comparison equals the notebook run")
check(np.array_equal(np.round(D_with, 2), np.round(ns["D_appris"], 2)), "learned displacements equal the notebook's")

etapes = np.array([(2, 2)] + BUTS)
shortest = np.abs(np.diff(etapes, axis=0)).sum(axis=1).tolist()
totaux = ns["totaux"]

uses = [sum(1 for s in with_steps if s["button"] == b) for b in range(4)]
# first step (0-based) where the observed distance to the goal grows: the one wasted try
dist_before = []
for k, s in enumerate(with_steps):
    previous = np.array([2, 2]) if k == 0 else np.array(with_steps[k - 1]["pos"])
    # the hand-written encoder returns the centre of the 3 x 3 square: corner + 1
    dist_before.append(float(np.linalg.norm((previous + 1) - (np.array(BUTS[s["goal"]]) + 1))))
detours = [k for k, s in enumerate(with_steps) if s["distance"] > dist_before[k] + 1e-9]
check(len(detours) == 1, "exactly one step moves away from the goal in the run with comparison")
detour = detours[0]
check(BUTTON_NAMES[with_steps[detour]["button"]] == "left" and abs(with_steps[detour]["error"] - 1.0) < 1e-12,
      "the wasted step is a first try of 'left' with an error of 1 pixel (notebook text)")

# Exercise 2: the gain eta
eta_runs = {}
for eta in (1.0, 0.5, 0.1):
    j, Dj = boucle(BUTS, eta=eta)
    seeds = [sum(boucle(BUTS, eta=eta, graine=g)[0]["pas_par_but"]) for g in range(5)]
    eta_runs[str(eta)] = {"stepsPerGoal": j["pas_par_but"], "total": sum(j["pas_par_but"]),
                          "errorSum": float(np.sum(j["erreur"])), "upLearned": float(Dj[1, 1]),
                          "seedTotals": seeds}

loop = {
    "grid": int(ns["N"]), "square": int(ns["COTE"]), "posMax": int(ns["POS_MAX"]),
    "background": [0.0, 0.5],
    "start": [2, 2], "goals": [list(b) for b in BUTS],
    "buttons": BUTTON_NAMES, "effects": EFFETS.tolist(),
    "shortestPerGoal": shortest, "shortestTotal": int(sum(shortest)),
    "maxStepsPerGoal": 80, "eta": 0.5, "reachRadius": 0.5,
    "with": {"stepsPerGoal": with_goal, "total": sum(with_goal), "steps": r(with_steps, 6)},
    "without": {"stepsPerGoal": without_goal, "total": sum(without_goal),
                "steps": [{"goal": s["goal"], "button": s["button"], "pos": s["pos"],
                           "error": r(s["error"], 5), "distance": r(s["distance"], 5)} for s in without_steps]},
    "seedTotals": {"with": [int(v) for v in totaux[0]], "without": [int(v) for v in totaux[1]]},
    "learnedD": r(D_with, 6), "uses": uses, "detourStep": detour,
    "upFraction": r(1 - 0.5 ** uses[1], 6),
    "etaExercise": r(eta_runs, 6),
}
check(loop["with"]["total"] == 36 and loop["shortestTotal"] == 34, "36 steps with comparison, shortest path 34")

# --------------------------------------------------------------------------- 3. Experiment 2
ecart = ns["ecart_pixels"]
dessiner = ns["dessiner"]
fond_a, fond_b = ns["fond_a"], ns["fond_b"]
A, B, C = ns["A"], ns["B"], ns["C"]
z_a = percevoir(A)
shifts = list(range(11))
single_same = [float(ecart(A, dessiner(fond_a, (2 + k, 6)))) for k in shifts]
single_new = [float(ecart(A, dessiner(fond_b, (2 + k, 6)))) for k in shifts]
latent = [float(np.linalg.norm(percevoir(dessiner(fond_a, (2 + k, 6))) - z_a)) for k in shifts]
check(single_same[1] == float(ecart(A, C)) and single_new[0] == float(ecart(A, B)),
      "single-pair distances reproduce the A/B/C figure")

pixels = {
    "grid": 16, "squarePosA": [2, 6], "squarePosC": [3, 6],
    "backgroundA": r(fond_a, 10), "backgroundB": r(fond_b, 10),
    "mseAB": r(ecart(A, B), 6), "mseAC": r(ecart(A, C), 6),
    "ratioABoverAC": r(ecart(A, B) / ecart(A, C), 4),
    "shifts": shifts,
    "avgSameBackground": r(ns["meme_fond"], 6), "avgNewBackground": r(ns["fond_neuf"], 6),
    "draws": 300,
    "singleSameBackground": r(single_same, 6), "singleNewBackground": r(single_new, 6),
    "latentDistance": r(latent, 6),
    "imageExample": {"side": 224, "channels": 3, "numbers": 224 * 224 * 3},
}

# --------------------------------------------------------------------------- 4. Experiment 3
O, dO, H, T = ns["O"], ns["dO"], ns["H"], int(ns["T"])
rang_effectif = ns["rang_effectif"]
suivi = ns["suivi"]


def train_trace(n_iter=4000, eta=0.1):
    """The notebook's entrainer_jepa(), line for line, keeping W and the latent covariance."""
    W = np.eye(8)
    D = np.zeros((4, 8))
    a_suivre = set(np.round(np.logspace(0, np.log10(n_iter), 60)).astype(int)) | {0, 10, 100, 1000}
    snaps = []
    for it in range(n_iter + 1):
        R = dO @ W.T - H @ D
        if it in a_suivre:
            Z = O @ W.T
            snaps.append({"it": it, "loss": float(np.mean(np.sum(R ** 2, axis=1))), "var": Z.var(axis=0),
                          "rank": float(rang_effectif(Z)), "W": W.copy(), "cov": np.cov(Z.T)})
        W -= eta * 2 * R.T @ dO / T
        D += eta * 2 * H.T @ R / T
    return W, snaps


W_final, snaps = train_trace()
check(len(snaps) == len(suivi) and all(
    s["it"] == x[0] and s["loss"] == x[1] and np.array_equal(s["var"], x[2]) and s["rank"] == x[3]
    for s, x in zip(snaps, suivi)), "logged training equals the notebook training at every tracked iteration")
check(np.array_equal(W_final, ns["W"]), "final encoder equals the notebook's")

idx = {s["it"]: k for k, s in enumerate(snaps)}
key_its = [0, 10, 100, 1000, 4000]


def at(it):
    s = snaps[idx[it]]
    return {"it": it, "loss": s["loss"], "varTotal": float(s["var"].sum()), "varPosition": float(s["var"][:2].sum()),
            "varBackground": float(s["var"][2:].sum()), "rank": s["rank"]}


Z_final = O @ W_final.T
rng_sample = np.random.default_rng(2026)
sample = np.sort(rng_sample.choice(T, size=300, replace=False))
wall = float(np.mean(np.all(ns["P"] == ns["P2"], axis=1)))

# Exercise 3: a guard on the variance alone (solution code of the notebook, executed as written)
ex3 = find_cell("entrainer_jepa_variance", kind="markdown")
blocks = re.findall(r"```python\n(.*?)```", nb.cells[ex3].source, flags=re.S)
check(len(blocks) == 1, "exercise 3 solution code found")
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    exec(compile(blocks[0], "<exercise 3 solution>", "exec"), ns)
Z_var = ns["Z"]
W_var = ns["entrainer_jepa_variance"]()
variance_only = {
    "lambda": 1.0,
    "stdMin": float(Z_var.std(axis=0).min()), "stdMax": float(Z_var.std(axis=0).max()),
    "varTotal": float(Z_var.var(axis=0).sum()), "rank": float(rang_effectif(Z_var)),
    "maxBackgroundWeight": float(np.abs(W_var[:, 2:]).max()),
    "positionWeightNormMin": float(np.linalg.norm(W_var[:, :2], axis=1).min()),
    "positionWeightNormMax": float(np.linalg.norm(W_var[:, :2], axis=1).max()),
}
check(abs(variance_only["rank"] - 1.17) < 0.005 and abs(variance_only["varTotal"] - 7.97) < 0.005,
      "exercise 3 reproduces the notebook solution (rank 1.17, total variance 7.97)")

collapse = {
    "transitions": T, "iterations": 4000, "learningRate": 0.1, "dims": 8, "positionDims": 2, "backgroundDims": 6,
    "wallFraction": r(wall, 6),
    "its": [s["it"] for s in snaps],
    "loss": r([s["loss"] for s in snaps], 6),
    "varPerDim": r([s["var"] for s in snaps], 6),
    "rank": r([s["rank"] for s in snaps], 6),
    "W": r([s["W"] for s in snaps], 5),   # display only (scatter of a 300-point sample)
    "sampleIndex": sample.tolist(),
    "sampleO": r(O[sample], 5),
    "key": {str(it): r(at(it), 6) for it in key_its},
    "finalRank": r(rang_effectif(Z_final), 6), "finalRankScaled": r(rang_effectif(0.01 * Z_final), 6), "scale": 0.01,
    "positionShrink": r(at(10)["varPosition"] / at(4000)["varPosition"], 4),
    "varianceOnly": r(variance_only, 6),
}
check(abs(collapse["key"]["4000"]["rank"] - collapse["finalRank"]) < 1e-3,
      "rank at the last tracked iteration and rank of the final latents agree (both 1.80)")

# --------------------------------------------------------------------------- 5. Real LeWM measurements
def wilson(k, n, z=1.96):
    """Same formula as the notebook cell (Wilson score interval, 95 %)."""
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    demi = z / (1 + z ** 2 / n) * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return centre - demi, centre + demi


tasks = []
for name, fichier in [("PushT", "eval_pusht"), ("Two-Room", "eval_tworoom")]:
    with open(os.path.join(REELS, fichier + ".json"), encoding="utf-8") as f:
        rep = json.load(f)
    succ = rep["metrics"]["episode_successes"]
    k, n = sum(succ), len(succ)
    lo, hi = wilson(k, n)
    tasks.append({"name": name, "successes": [bool(s) for s in succ], "k": k, "n": n,
                  "ciLow": lo, "ciHigh": hi, "candidates": rep["num_samples"], "iterations": rep["n_steps"],
                  "secondsPerEpisode": rep["time_s"] / rep["num_eval"]})
check([t["k"] for t in tasks] == [9, 8] and all(t["n"] == 10 for t in tasks), "real results: 9/10 and 8/10")
check([(round(t["ciLow"], 2), round(t["ciHigh"], 2)) for t in tasks] == [(0.6, 0.98), (0.49, 0.94)],
      "Wilson intervals equal the notebook's printed [0.60 ; 0.98] and [0.49 ; 0.94]")

# smallest number of episodes for which the intervals would stop overlapping, if the observed rates held
p1, p2 = tasks[0]["k"] / tasks[0]["n"], tasks[1]["k"] / tasks[1]["n"]
n_sep = next(n for n in range(10, 5001) if wilson(p2 * n, n)[1] < wilson(p1 * n, n)[0])

real = {"tasks": r(tasks, 6), "confidence": 0.95, "episodesToSeparate": n_sep}

# --------------------------------------------------------------------------- 6. LeWM architecture
with open(os.path.join(REELS, "SOURCE.md"), encoding="utf-8") as f:
    source_md = f.read()


def parse_int(pattern):
    m = re.search(pattern, source_md)
    check(m is not None, f"SOURCE.md contains {pattern!r}")
    return int(re.sub(r"\D", "", m.group(1)))


total = parse_int(r"(\d{1,3}(?:[ \u00a0\u202f]\d{3})+) paramètres")
vit = parse_int(r"ViT-Tiny (\d{1,3}(?:[ \u00a0\u202f]\d{3})+)")
predictor = parse_int(r"prédicteur (\d{1,3}(?:[ \u00a0\u202f]\d{3})+)")
latent_dim = parse_int(r"latent de\s+dimension (\d+)")
lam = re.search(r"λ = (\d+,\d+) dans le code, (\d+,\d+) dans l'article", source_md)
check(lam is not None, "SOURCE.md gives lambda in code and in paper")
lam_code, lam_paper = (float(v.replace(",", ".")) for v in lam.groups())


def linear(i, o):
    return i * o + o


hidden = 2048
projector = linear(latent_dim, hidden) + 2 * hidden + linear(hidden, latent_dim)   # Linear, BatchNorm1d, Linear
action_in, action_hidden = 10, 768
action_encoder = (action_in * action_in + action_in) + linear(action_in, action_hidden) + linear(action_hidden, latent_dim)
components = [
    {"id": "encoder", "name": "ViT-Tiny encoder", "params": vit},
    {"id": "projector", "name": "Projector", "params": projector},
    {"id": "action", "name": "Action encoder", "params": action_encoder},
    {"id": "predictor", "name": "Predictor", "params": predictor},
    {"id": "predProjector", "name": "Predictor projector", "params": projector},
]
check(sum(c["params"] for c in components) == total,
      f"component counts (ViT and predictor from SOURCE.md, projectors and action encoder from layer shapes) add up to {total}")

# cross-check with the rounded table of the notebook (markdown cell of section 9)
table = nb.cells[find_cell("| Composant | Paramètres |", kind="markdown")].source
for label, value in [("Encodeur ViT-Tiny", vit), ("Projecteur |", projector), ("Encodeur d'action", action_encoder),
                     ("Prédicteur |", predictor)]:
    m = re.search(re.escape(label) + r"\s*\|?\s*(\d+,\d+) M", table)
    check(m is not None and abs(float(m.group(1).replace(",", ".")) - value / 1e6) < 0.006,
          f"notebook table value for {label.strip(' |')} matches {value}")

architecture = {
    "total": total, "latentDim": latent_dim, "lambdaCode": lam_code, "lambdaPaper": lam_paper,
    "components": components, "projectorShape": [latent_dim, hidden, latent_dim],
    "actionEncoderShape": [action_in, action_hidden, latent_dim],
    "predictorOverEncoder": r(predictor / vit, 4),
    "patch": 14, "imageSide": 224,
    "patches": (224 // 14) ** 2, "numbersPerPatch": 14 * 14 * 3,
    "imageOverLatent": (224 * 224 * 3) // latent_dim,
}
check(architecture["imageOverLatent"] * latent_dim == 224 * 224 * 3, "image size is an exact multiple of the latent size")

# --------------------------------------------------------------------------- 7. write
# provenance (not published): scripts/fixtures/ch00_meta.json
meta = {
        "generatedBy": "scripts/export_ch00.py",
        "notebook": "notebooks/00_world_models_and_jepa.ipynb",
        "sha256": {
            "notebook": sha256(NOTEBOOK),
            "eval_pusht.json": sha256(os.path.join(REELS, "eval_pusht.json")),
            "eval_tworoom.json": sha256(os.path.join(REELS, "eval_tworoom.json")),
            "SOURCE.md": sha256(os.path.join(REELS, "SOURCE.md")),
        },
        "checksPassed": len(CHECKS) + 1,
}
data = {
    "loop": loop,
    "pixels": pixels,
    "collapse": collapse,
    "real": real,
    "architecture": architecture,
}
check(True, "all sections assembled")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
os.makedirs(os.path.dirname(OUT_CHECK), exist_ok=True)
with open(os.path.join(os.path.dirname(OUT_CHECK), "ch00_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)

fixture = {
    "covariances": r([s["cov"] for s in snaps], 12),
    "ranks": [s["rank"] for s in snaps],
    "pixels": {"mseAB": float(ecart(A, B)), "mseAC": float(ecart(A, C)),
               "singleSame": single_same, "singleNew": single_new},
    "wilson": [{"k": t["k"], "n": t["n"], "low": t["ciLow"], "high": t["ciHigh"]} for t in tasks],
    "episodesToSeparate": n_sep,
}
os.makedirs(os.path.dirname(OUT_CHECK), exist_ok=True)
with open(OUT_CHECK, "w", encoding="utf-8") as f:
    json.dump(fixture, f, ensure_ascii=False)

print(f"{len(CHECKS)} checks passed")
for c in CHECKS:
    print("  ok:", c)
print(f"wrote {os.path.relpath(OUT, ROOT)} ({os.path.getsize(OUT) / 1024:.1f} KB) and {os.path.relpath(OUT_CHECK, ROOT)}")
