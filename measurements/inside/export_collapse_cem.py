"""export_collapse_cem.py : les vraies valeurs de II6-2 (le modèle entraîné SANS le garde-fou) et de III2-2 (la planification).

II6-2 -> collapse.json : poids resultats/06_sans_sigreg.pt (WM 06 : l'entraînement de WM 04 avec lambda = 0, même graine), la même
transition de validation que II6-1 (traj. 13, t = 17), l'intérieur de l'encodeur pour o_t et o_t+1, la prédiction, l'écart ; huit
images de validation réparties dans les deux pièces, leurs huit nombres avec et sans garde-fou ; la courbe d'erreur de la course
(resultats/04_sans_sigreg.json) ; la variance totale des huit nombres sur les 4 000 images de validation, pour les deux modèles.

III2-2 -> cem.json : la décision de WM 05 refaite à l'identique (départ (7 ; 12), but (15 ; 10), teinte 0,8, CEM 100 plans × 10 pas,
10 retenus, 10 rondes, générateur graine 0) : à chaque ronde les 100 plans, leurs coûts, les 10 retenus, la moyenne et l'écart
d'où ils ont été tirés ; les huit nombres imaginés pas à pas des plans retenus ; la position lue de chaque pas imaginé (5 plus
proches voisins sur la grille d'un quart de pixel, comme WM 05). Contrôle : les arrivées de la ronde 1 contre ch05.json.

    python export_collapse_cem.py
"""
import json, os, base64
import numpy as np
import torch
from wm04 import *

HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
R = lambda a, n=4: np.round(np.asarray(a.detach() if torch.is_tensor(a) else a, dtype=np.float64), n).tolist()
def tex(W):
    W = W.detach().numpy().astype(np.float64); s = float(np.abs(W).max())
    u = np.clip(np.round(W / s * 127 + 128), 0, 255).astype(np.uint8)
    return {"rows": int(W.shape[0]), "cols": int(W.shape[1]), "scale": round(s, 5), "b64": base64.b64encode(u.tobytes()).decode()}

dd = np.load(WM + "/resultats/04_donnees.npz")
POS_VAL, ACT_VAL, TEI_VAL = dd["pos_val"], dd["act_val"], dd["tei_val"]
IMAGES_VAL = torch.from_numpy(rendre(POS_VAL, TEI_VAL[:, None].repeat(20, 1)))
ref, sans = charger("04_mini_jepa.pt"), charger("06_sans_sigreg.pt")

# ================================================================ II6-2
J, T = 13, 17
imgs = IMAGES_VAL[J, T - 2:T + 2]
@torch.no_grad()
def interieur(m, img):
    x = img[None, None].float()
    c1 = m.cnn[1](m.cnn[0](x)); c2 = m.cnn[3](m.cnn[2](c1)); lin = m.cnn[5](m.cnn[4](c2))
    P = m.projecteur; hid = P[2](P[1](P[0](lin))); return {"c1": R(c1[0], 3), "c2": R(c2[0], 3), "lin": R(lin[0]), "hid": R(hid[0], 3), "z": R(P[3](hid)[0])}
@torch.no_grad()
def exemple(m):
    z = m.encoder(imgs[None])[0]; pred = m.predire(z[None, :3], torch.from_numpy(ACT_VAL[J, T - 2:T + 1])[None])[0, -1]
    return z, pred
zs, ps = exemple(sans)
@torch.no_grad()
def tous(m):
    Z = m.encoder(IMAGES_VAL.reshape(1, -1, 24, 24).float())[0]
    return Z, float(Z.var(0).sum())
Zr, vr = tous(ref); Zs, vs = tous(sans)
# huit images de validation, une par repère, réparties dans les deux pièces (l'agent bien visible)
REP = [(4, 4), (4, 19), (8, 10), (5, 12), (19, 4), (19, 19), (16, 12), (18, 9)]
P = POS_VAL.reshape(-1, 2); Tn = np.repeat(TEI_VAL, 20)
pick = []
for rx, ry in REP:
    d = np.hypot(P[:, 0] - rx, P[:, 1] - ry) + (Tn < 0.85) * 99
    pick.append(int(np.argmin(d)))
hs = json.load(open(WM + "/resultats/04_sans_sigreg.json", encoding="utf-8"))["resultat"]["hist"]
hr = json.load(open(WM + "/resultats/04_reference.json", encoding="utf-8"))["resultat"]
col = {
  "provenance": "notebooks : resultats/06_sans_sigreg.pt (WM 06), 04_mini_jepa.pt, 04_donnees.npz, 04_sans_sigreg.json, 04_reference.json ; export_collapse_cem.py",
  "example": {"traj": J, "t": T},
  "lanes": [interieur(sans, imgs[2]), interieur(sans, imgs[3])],
  "conv1w": R(sans.cnn[0].weight[:, 0]),
  "weights": {"lin": tex(sans.cnn[5].weight), "proj1": tex(sans.projecteur[0].weight), "proj2": tex(sans.projecteur[3].weight)},
  "pred": R(ps), "err": R(((ps - zs[3]) ** 2).sum(), 8),
  "spread": {"ref": R(vr, 6), "sans": R(vs, 8), "n": int(len(Zr))},
  "grid": {"index": pick, "pos": R(P[pick], 2), "img": [R(IMAGES_VAL.reshape(-1, 24, 24)[i], 3) for i in pick],
           "zRef": R(Zr[pick]), "zSans": R(Zs[pick], 5)},
  "loss": {"iters": hs["iteration"], "sans": R(hs["pred"], 6), "ref": R(hr["pred"], 6)},
}
print("II6-2 : variance totale des huit nombres (validation)", vr, "->", vs, "; écart de l'exemple", col["err"])
json.dump(col, open(os.path.join(HERE, "collapse.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

# ================================================================ III2-2
m = ref
depart, but, teinte = np.array([7.0, 12.0]), np.array([15.0, 10.0]), np.float32(0.8)
@torch.no_grad()
def enc(images): return m.encoder(torch.as_tensor(np.asarray(images, np.float32))[None])[0]
z_depart, z_but = enc(rendre(np.stack([depart, but]), np.full(2, teinte)))
PAS_GRILLE = 0.25
GRILLE = np.arange(RAYON, TAILLE - 1 - RAYON + 1e-9, PAS_GRILLE); NG = len(GRILLE)
GX, GY = np.meshgrid(GRILLE, GRILLE); LIBRE = ~interdit(np.stack([GX, GY], -1)); POSITIONS = np.stack([GX, GY], -1)[LIBRE]
Z_GRILLE = m.encoder(torch.from_numpy(rendre(POSITIONS, np.full(len(POSITIONS), teinte, np.float32)))[None])[0].detach()
def lire_position(z, k=5): return POSITIONS[torch.cdist(z, Z_GRILLE).topk(k, largest=False).indices.numpy()].mean(1)
images, actions = [rendre(depart, teinte)] * 3, [np.zeros(2, np.float32)] * 2
z_ctx = enc(images[-3:])[None]; a_ctx = torch.as_tensor(np.asarray(actions[-2:], np.float32))[None]
@torch.no_grad()
def derouler(plans):
    n = len(plans); return m.derouler(z_ctx.expand(n, -1, -1), torch.cat([a_ctx.expand(n, -1, -1), plans], 1))
def cem(H=10, n_candidats=100, n_elite=10, n_iterations=10, generateur=None, journal=None):
    moyenne, ecart = torch.zeros(H, 2), torch.ones(H, 2)
    for _ in range(n_iterations):
        mu, sd = moyenne.clone(), ecart.clone()
        plans = (moyenne + ecart * torch.randn(n_candidats, H, 2, generator=generateur)).clamp(-1, 1)
        plans[0] = moyenne.clamp(-1, 1)
        z = derouler(plans); couts = ((z[:, -1] - z_but) ** 2).sum(-1)
        elite = couts.topk(n_elite, largest=False).indices
        moyenne, ecart = plans[elite].mean(0), plans[elite].std(0)
        journal.append({"mu": mu, "sd": sd, "plans": plans, "couts": couts, "elite": elite, "z": z})
    return moyenne.clamp(-1, 1)
journal = []
plan = cem(generateur=torch.Generator().manual_seed(0), journal=journal)
ch05 = json.load(open(os.path.join(HERE, "../data/ch05.json"), encoding="utf-8"))["cem"]
fins0 = lire_position(journal[0]["z"][:, -1])
ecart05 = float(np.abs(np.round(fins0 * 20) / 20 - np.asarray(ch05["its"][0]["ends"])).max())
print("III2-2 : arrivées de la ronde 1 contre ch05.json, écart maximal", ecart05)
rounds = []
for j in journal:
    e = j["elite"].numpy()
    pos = np.stack([lire_position(j["z"][:, h]) for h in range(10)], 1)          # (100, 10, 2)
    rounds.append({"mu": R(j["mu"], 3), "sd": R(j["sd"], 3), "plans": R(j["plans"], 3), "costs": R(j["couts"], 4),
                   "elite": e.tolist(), "zElite": R(j["z"][e], 3), "pos": R(pos, 2)})
p, reel = depart.copy(), [depart.copy()]
for a in plan.numpy(): p = pas_monde(p, a); reel.append(p)
cemj = {"provenance": "notebooks : WM 05, la décision de l'exemple refaite à l'identique ; export_collapse_cem.py",
        "start": depart.tolist(), "goal": but.tolist(), "tint": float(teinte), "zStart": R(z_depart), "zGoal": R(z_but),
        "rounds": rounds, "plan": R(plan, 3), "real": R(np.array(reel), 3), "checkCh05": ecart05}
json.dump(cemj, open(os.path.join(HERE, "cem.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("meilleur coût par ronde", [round(float(j["couts"].min()), 3) for j in journal], "; arrivée réelle", R(p, 3), "vs ch05", ch05["realEnd"])
print("tailles", os.path.getsize(os.path.join(HERE, "collapse.json")), os.path.getsize(os.path.join(HERE, "cem.json")))
