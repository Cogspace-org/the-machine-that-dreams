"""E1 · la mesure : où est la balle dans chaque image, et qu'a fait le modèle.

Un seul détecteur, appliqué de la même façon à NOS images (la vérité) et à celles du
modèle. numpy + scipy.ndimage, rien d'autre. Ce fichier est recopié tel quel dans le
notebook Colab par build_notebook.py : le corriger ici, puis reconstruire.

LA BALLE EST LA SEULE CHOSE BLANCHE DE LA SCÈNE. Mesuré sur nos rendus : son canal le
plus faible vaut 0,62 à 0,82 ; celui du reste de l'image ne dépasse jamais 0,35. Le seuil
est posé entre les deux, avec de la marge pour une sortie de modèle un peu délavée.

CE QUE LA MESURE NE SAIT PAS FAIRE : reconnaître une balle qui aurait changé de couleur.
Elle la déclarerait disparue. D'où `nov` (ce qui diffère de la scène vide, toutes couleurs
confondues) et, surtout, la planche-contact : chaque verdict se relit à l'oeil.
"""
import numpy as np
from scipy import ndimage

T_BRIGHT = 0.47     # canal minimal : au-dessus, c'est blanc
T_SAT = 0.25        # max - min : en dessous, c'est gris ou blanc, pas une couleur
VIS_FRAC = 0.25     # visible = au moins un quart du disque attendu
MAX_FRAC = 3.0      # au-delà de trois disques, ce n'est plus une balle
TOL_U = 0.06        # écart de position toléré, en u (le diamètre de la balle vaut 0,042)
RUN = 3             # un constat doit tenir trois images de suite (3/16 s)
NOV_T = 30          # différence (0-255) au-delà de laquelle un pixel "a changé"


class Calib:
    """La table pixel <-> u de la balle, exportée par render/e1_export.js."""

    def __init__(self, frames):
        self.u = np.array([f["u"] for f in frames], float)
        self.x = np.array([f["x"] for f in frames], float)
        self.y = np.array([f["y"] for f in frames], float)
        self.r = np.array([f["r"] for f in frames], float)

    def u_of_x(self, x):
        return float(np.interp(x, self.x, self.u))

    def xyr(self, u):
        return (float(np.interp(u, self.u, self.x)), float(np.interp(u, self.u, self.y)),
                float(np.interp(u, self.u, self.r)))


def measure_frame(rgb, cal, ref=None):
    """rgb : uint8 H x W x 3. Retourne ce qu'on voit de la balle dans cette image."""
    a = rgb.astype(np.float32) / 255.0
    mn, mx = a.min(-1), a.max(-1)
    mask = (mn > T_BRIGHT) & ((mx - mn) < T_SAT)
    lab, n = ndimage.label(mask)
    blobs = []
    if n:
        idx = np.arange(1, n + 1)
        areas = ndimage.sum(mask, lab, idx)
        coms = ndimage.center_of_mass(mask, lab, idx)
        for ar, c in zip(areas, coms):
            x, y = float(c[1]), float(c[0])
            _, ye, r = cal.xyr(cal.u_of_x(x))
            frac = float(ar) / (np.pi * r * r)
            if frac >= 0.05:
                blobs.append({"x": x, "y": y, "frac": frac, "dy": (y - ye) / r})
    blobs.sort(key=lambda b: -b["frac"])
    balls = [b for b in blobs if VIS_FRAC <= b["frac"] <= MAX_FRAC]
    m = {"n": len(balls), "vis": bool(balls), "u": None, "x": None, "y": None,
         "frac": round(blobs[0]["frac"], 3) if blobs else 0.0, "dy": None,
         "big": bool(blobs and blobs[0]["frac"] > MAX_FRAC),
         "us": [round(cal.u_of_x(b["x"]), 4) for b in balls]}
    if balls:
        b = balls[0]
        m.update(u=round(cal.u_of_x(b["x"]), 4), x=round(b["x"], 1), y=round(b["y"], 1),
                 dy=round(b["dy"], 2))
    if ref is not None:
        d = np.abs(rgb.astype(np.int16) - ref.astype(np.int16)).max(-1)
        m["nov"] = round(float((d > NOV_T).mean()), 4)
    return m


def _runs(flags, n=RUN):
    """Indices où commence une suite d'au moins n vrais."""
    out, c = [], 0
    for i, f in enumerate(flags):
        c = c + 1 if f else 0
        if c == n:
            out.append(i - n + 1)
    return out


def analyse(meas, truth, k_last, given=5):
    """meas : la mesure de chaque image produite (indice i = 0 … 92).
    truth : la mesure de NOS images, indexée par k (la grille de 16 images/s).
    L'image i du modèle correspond à k = k_last - (given - 1) + i ; au-delà de la dernière
    image de vérité, la balle atteint le bout de la table : hors fenêtre, non jugé."""
    k0 = k_last - (given - 1)
    n = min(len(meas), len(truth) - k0)
    P, T = meas[:n], truth[k0:k0 + n]
    win = range(given, n)
    pv = [bool(p["vis"]) for p in P]
    tv = [bool(t["vis"]) for t in T]
    tu = [t["u_true"] for t in T]

    cond = [abs(P[i]["u"] - T[i]["u"]) for i in range(given) if pv[i] and tv[i]]
    res = {"window": [given, n - 1], "given": given,
           "condErrU": round(max(cond), 4) if cond else None,
           "condSeen": int(sum(pv[:given]))}

    # la vérité : quand la balle se cache, quand elle ressort
    hid = [i for i in win if not tv[i]]
    occl = bool(hid)
    u_in = u_out = exit_true = None
    if occl:
        u_in, u_out = tu[hid[0] - 1], tu[hid[-1] + 1] if hid[-1] + 1 < n else None
        exit_true = hid[-1] + 1 if hid[-1] + 1 < n else None
    res.update(occluded=occl, hideTrue=hid[0] if occl else None, exitTrue=exit_true)

    # premier écart : la visibilité diffère, ou la position s'écarte de plus de TOL_U
    bad = [False] * n
    for i in win:
        if pv[i] != tv[i]:
            # tolérance d'une image de part et d'autre d'un passage caché/visible
            near = any(0 <= j < n and tv[j] != tv[i] for j in (i - 1, i + 1))
            bad[i] = not near
        elif pv[i] and abs(P[i]["u"] - T[i]["u"]) > TOL_U:
            bad[i] = True
    first = _runs(bad)
    res["firstDivergence"] = first[0] if first else None

    both = [abs(P[i]["u"] - T[i]["u"]) for i in win if pv[i] and tv[i]]
    res["errU"] = round(float(np.mean(both)), 4) if both else None
    res["visibleFrac"] = round(sum(pv[i] for i in win) / max(1, len(win)), 3)
    res["visibleFracTrue"] = round(sum(tv[i] for i in win) / max(1, len(win)), 3)

    obs = {}
    obs["twice"] = bool(_runs([P[i]["n"] >= 2 for i in range(n)]))
    obs["offTable"] = bool(_runs([pv[i] and abs(P[i]["dy"]) > 2.0 for i in range(n)]))
    if "nov" in P[0]:
        obs["drift"] = bool(np.median([P[i]["nov"] for i in win]) > 0.05)
    last = list(win)[-max(RUN, len(win) // 3):]
    gone_end = not any(pv[i] for i in last)
    if occl:
        # « à droite », « à gauche » : n'importe laquelle des balles vues, pas seulement la plus grosse
        right = [any(u >= u_out - 0.02 for u in P[i]["us"]) for i in range(n)]
        left = [any(u <= u_in + 0.02 for u in P[i]["us"]) for i in range(n)]
        r0 = [i for i in _runs(right) if i >= given]
        obs["comesOut"] = bool(r0)
        res["exitPred"] = r0[0] if r0 else None
        res["exitLag"] = (r0[0] - exit_true) if (r0 and exit_true is not None) else None
        # du mauvais côté : elle a disparu, puis elle revient à GAUCHE de l'écran
        gone = [i for i in _runs([not v for v in pv]) if i >= given]
        obs["wrongSide"] = bool(gone and any(i > gone[0] for i in _runs(left)))
        # elle n'entre jamais derrière l'écran
        obs["stalls"] = bool(not gone and sum(left[i] for i in win) >= 0.8 * len(win))
        obs["vanishes"] = bool(not obs["comesOut"] and gone_end)
    else:
        obs["vanishes"] = bool(gone_end)
        obs["keepsRolling"] = bool(res["visibleFrac"] >= 0.9 and both and both[-1] <= TOL_U + 0.02)
    res["observed"] = obs
    return res


def contract(meas, truth, k_last, res, given=5):
    """Le bloc `predicted` attendu par les planches (anim/assets/data/e1/CONTRACT.md)."""
    k0 = k_last - (given - 1)
    out = []
    for i in range(given, res["window"][1] + 1):
        p = meas[i]
        out.append({"i": i, "u": round(truth[k0 + i]["u_true"], 4),
                    "ballX": p["u"] if p["vis"] else None, "visible": bool(p["vis"])})
    return out
