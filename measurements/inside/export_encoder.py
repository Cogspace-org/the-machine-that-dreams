"""export_encoder.py : l'intérieur RÉEL de l'encodeur du petit modèle (le mini-JEPA du cours, WM 04), pour II6-1 et IV3-3.

Rien n'est inventé : le monde jouet, l'architecture et l'entraînement sont recopiés tels quels de
notebooks/04_training_loop.ipynb ; les poids sont ceux du cours (resultats/04_mini_jepa.pt), les images celles de sa
validation (resultats/04_donnees.npz, jamais vues à l'entraînement). L'exemple n'est pas choisi pour son score : parmi les
transitions lisibles (agent bien visible, qui bouge, dans une pièce), celle dont l'erreur de prédiction est la plus proche de
la MÉDIANE de toute la validation.

Pour « ce qui s'entraîne, ce sont aussi les nombres » : l'entraînement du cours est rejoué (même graine, mêmes 1 000 pas) en
gardant l'état du modèle à quelques pas ; on vérifie que l'état final redonne les poids du cours.

    python export_encoder.py      # écrit encoder.json à côté (≈ 3 min, 1 cœur)
"""
import json, os, sys, copy
import numpy as np
import torch
import torch.nn as nn

WM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoder.json")
np.random.seed(0); torch.manual_seed(0); torch.set_num_threads(1)

# ---------------- le monde jouet de WM 04 (recopié tel quel)
TAILLE, RAYON, VITESSE = 24, 1.0, 1.5
MUR_X, PORTE_Y = (10.5, 12.5), (8.5, 14.5)
def interdit(p):
    x, y = p[..., 0], p[..., 1]
    contre_mur = (x > MUR_X[0] - RAYON) & (x < MUR_X[1] + RAYON)
    dans_porte = (y >= PORTE_Y[0] + RAYON) & (y <= PORTE_Y[1] - RAYON)
    return contre_mur & ~dans_porte
LIGNES, COLONNES = np.mgrid[0:TAILLE, 0:TAILLE].astype(np.float32)
FOND = np.zeros((TAILLE, TAILLE), np.float32); FOND[:, 11:13] = 0.5; FOND[9:15, 11:13] = 0.0
def rendre(p, teinte):
    p, teinte = np.asarray(p, np.float32), np.asarray(teinte, np.float32)
    d2 = (COLONNES - p[..., 0, None, None]) ** 2 + (LIGNES - p[..., 1, None, None]) ** 2
    return np.maximum(FOND, teinte[..., None, None] * np.exp(-d2 / 2))

# ---------------- le mini-JEPA de WM 04 (recopié tel quel)
D = 8
def reseau_bn(entree, cachee, sortie):
    return nn.Sequential(nn.Linear(entree, cachee), nn.BatchNorm1d(cachee), nn.GELU(), nn.Linear(cachee, sortie))
class BlocAdaLN(nn.Module):
    def __init__(self, dim, tetes):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, tetes, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norme1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norme2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.modulation[-1].weight); nn.init.zeros_(self.modulation[-1].bias)
    def forward(self, x, c, masque):
        decal1, echelle1, porte1, decal2, echelle2, porte2 = self.modulation(c).chunk(6, dim=-1)
        h = self.norme1(x) * (1 + echelle1) + decal1
        x = x + porte1 * self.attention(h, h, h, attn_mask=masque, need_weights=False)[0]
        h = self.norme2(x) * (1 + echelle2) + decal2
        return x + porte2 * self.mlp(h)
class MiniJEPA(nn.Module):
    def __init__(self, d=D, largeur=64, profondeur=2, tetes=4, contexte=3):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Flatten(), nn.Linear(16 * 6 * 6, largeur))
        self.projecteur = reseau_bn(largeur, 256, d)
        self.encodeur_action = nn.Sequential(nn.Linear(2, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.position = nn.Parameter(torch.randn(1, contexte, d))
        self.entree, self.condition = nn.Linear(d, largeur), nn.Linear(d, largeur)
        self.blocs = nn.ModuleList([BlocAdaLN(largeur, tetes) for _ in range(profondeur)])
        self.norme = nn.LayerNorm(largeur)
        self.projecteur_pred = reseau_bn(largeur, 256, d)
    def encoder(self, images):
        B, T = images.shape[:2]
        return self.projecteur(self.cnn(images.reshape(B * T, 1, TAILLE, TAILLE))).reshape(B, T, -1)
    def predire(self, z, actions):
        B, T = z.shape[:2]
        masque = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        x, c = self.entree(z + self.position[:, :T]), self.condition(self.encodeur_action(actions))
        for bloc in self.blocs:
            x = bloc(x, c, masque)
        return self.projecteur_pred(self.norme(x).reshape(B * T, -1)).reshape(B, T, -1)

def sigreg(z, n_projections=256, n_noeuds=17, t_max=3.0, generateur=None):
    d = z.shape[-1]
    A = torch.randn(d, n_projections, generator=generateur, dtype=z.dtype, device=z.device)
    A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(0, t_max, n_noeuds, dtype=z.dtype, device=z.device)
    dt = t_max / (n_noeuds - 1)
    q = torch.full_like(t, 2 * dt); q[0], q[-1] = dt, dt
    w = torch.exp(-t ** 2 / 2)
    xt = (z @ A).unsqueeze(-1) * t
    ecart = (xt.cos().mean(-3) - w) ** 2 + xt.sin().mean(-3) ** 2
    T = z.shape[-2] * (ecart @ (q * w))
    return T.mean()

# ---------------- les données du cours
dd = np.load(os.path.join(WM, "resultats/04_donnees.npz"))
POS_APP, ACT_APP, TEI_APP = dd["pos_app"], dd["act_app"], dd["tei_app"]
POS_VAL, ACT_VAL, TEI_VAL = dd["pos_val"], dd["act_val"], dd["tei_val"]
IMAGES_APP = np.round(255 * rendre(POS_APP, TEI_APP[:, None].repeat(20, 1))).astype(np.uint8)
IMAGES_VAL = torch.from_numpy(rendre(POS_VAL, TEI_VAL[:, None].repeat(20, 1)))

def charger(chemin=None, etat=None):
    m = MiniJEPA(); m.load_state_dict(etat if etat is not None else torch.load(chemin)); m.eval(); return m
ref = charger(os.path.join(WM, "resultats/04_mini_jepa.pt"))

# ---------------- l'exemple : erreur de prédiction la plus proche de la médiane
@torch.no_grad()
def erreurs(m):
    z = m.encoder(IMAGES_VAL)                                  # (200, 20, 8)
    E = np.zeros((200, 20)) + np.nan
    for t in range(2, 19):
        pred = m.predire(z[:, t - 2:t + 1], torch.from_numpy(ACT_VAL[:, t - 2:t + 1]))[:, -1]
        E[:, t] = ((pred - z[:, t + 1]) ** 2).sum(-1).numpy()
    return E, z
E, Zv = erreurs(ref)
med = float(np.nanmedian(E))
cand = []
for j in range(200):
    for t in range(2, 19):
        p0, p1, a = POS_VAL[j, t], POS_VAL[j, t + 1], ACT_VAL[j, t]
        lisible = TEI_VAL[j] >= 0.85 and np.linalg.norm(p1 - p0) > 1.2 and 3 < p0[0] < 9 and 4 < p0[1] < 19 and 3 < p1[0] < 9
        if lisible: cand.append((abs(E[j, t] - med), j, t))
cand.sort(); _, J, T = cand[0]
print(f"médiane de l'erreur (validation, {np.isfinite(E).sum()} transitions) : {med:.4f} ; exemple traj {J}, t {T} : {E[J, T]:.4f} ; {len(cand)} candidates")

R = lambda a, n=4: np.round(np.asarray(a.detach() if torch.is_tensor(a) else a, dtype=np.float64), n).tolist()

@torch.no_grad()
def interieur(m, img):
    x = torch.from_numpy(np.asarray(img, np.float32))[None, None]
    c1 = m.cnn[1](m.cnn[0](x)); c2 = m.cnn[3](m.cnn[2](c1)); lin = m.cnn[5](m.cnn[4](c2))
    P = m.projecteur; hid = P[2](P[1](P[0](lin))); z = P[3](hid)
    return dict(c1=c1[0], c2=c2[0], lin=lin[0], hid=hid[0], z=z[0])

@torch.no_grad()
def exemple(m):
    imgs = IMAGES_VAL[J, T - 2:T + 2]                       # o_{t-2}, o_{t-1}, o_t, o_{t+1}
    z = m.encoder(imgs[None])[0]
    pred = m.predire(z[None, :3], torch.from_numpy(ACT_VAL[J, T - 2:T + 1])[None])[0, -1]
    return imgs, z, pred

imgs, z, pred = exemple(ref)
ins = interieur(ref, imgs[2])
assert torch.allclose(ins["z"], z[2], atol=1e-5)
out = {
  "provenance": "notebooks, mini-JEPA de WM 04 : poids resultats/04_mini_jepa.pt, images de validation resultats/04_donnees.npz ; export_encoder.py",
  "world": {"size": 24, "wallColumns": [11, 12], "doorRows": [9, 14]},
  "arch": {"conv1": [1, 8, 3, 2], "conv2": [8, 16, 3, 2], "flat": 576, "lin": 64, "hid": 256, "z": 8,
           "params": {"encoder": sum(p.numel() for p in ref.cnn.parameters()), "projector": sum(p.numel() for p in ref.projecteur.parameters()),
                      "predictor": sum(p.numel() for n, p in ref.named_parameters() if not n.startswith(("cnn", "projecteur.")))}},
  "example": {"traj": int(J), "t": int(T), "tint": R(TEI_VAL[J], 3), "pos": R(POS_VAL[J, T - 2:T + 2], 3), "actions": R(ACT_VAL[J, T - 2:T + 1], 3),
              "err": R(E[J, T]), "median": R(med), "n": int(np.isfinite(E).sum())},
  "img": [R(i, 3) for i in imgs],                           # o_{t-2} … o_{t+1}, 24 x 24, valeurs dans [0, 1]
  "conv1": {"w": R(ref.cnn[0].weight[:, 0]), "b": R(ref.cnn[0].bias), "out": R(ins["c1"], 3)},
  "conv2": {"out": R(ins["c2"], 3)},
  "lin": R(ins["lin"]), "hid": R(ins["hid"]), "z": R(z), "pred": R(pred),
}
def lane(i):   # l'intérieur complet pour une image : cartes, vecteurs, huit nombres
    return {"c1": R(i["c1"], 3), "c2": R(i["c2"], 3), "lin": R(i["lin"]), "hid": R(i["hid"], 3), "z": R(i["z"])}
out["lanes"] = [lane(ins), lane(interieur(ref, imgs[3]))]        # o_t, o_{t+1}

# ---------------- les poids, en textures (uint8 base64 : valeur = (u − 128) / 127 × échelle), pour montrer les produits matrice × vecteur
import base64
def tex(W):
    W = W.detach().numpy().astype(np.float64); s = float(np.abs(W).max())
    u = np.clip(np.round(W / s * 127 + 128), 0, 255).astype(np.uint8)
    return {"rows": int(W.shape[0]), "cols": int(W.shape[1]), "scale": round(s, 5), "b64": base64.b64encode(u.tobytes()).decode()}
out["weights"] = {"lin": tex(ref.cnn[5].weight), "proj1": tex(ref.projecteur[0].weight), "proj2": tex(ref.projecteur[3].weight)}
out["conv2"]["w"] = R(ref.cnn[2].weight, 3)
# ---------------- le prédicteur : l'attention entre les trois instants du contexte (2 blocs × 4 têtes), pour l'exemple
@torch.no_grad()
def attention(m):
    z = m.encoder(imgs[None])[0][None, :3]; a = torch.from_numpy(ACT_VAL[J, T - 2:T + 1])[None]
    masque = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    x, c = m.entree(z + m.position[:, :3]), m.condition(m.encodeur_action(a)); W = []
    for bl in m.blocs:
        d1, e1, p1, d2, e2, p2 = bl.modulation(c).chunk(6, dim=-1)
        h = bl.norme1(x) * (1 + e1) + d1
        att, w = bl.attention(h, h, h, attn_mask=masque, need_weights=True, average_attn_weights=False)
        W.append(w[0]); x = x + p1 * att; h = bl.norme2(x) * (1 + e2) + d2; x = x + p2 * bl.mlp(h)
    return W
out["attention"] = [R(w, 3) for w in attention(ref)]      # [bloc][tête][requête][clé]

# ---------------- IV3-3 : (1) la prédiction pour d'autres actions que la vraie (même norme, 24 directions) ;
# (2) l'imagination enchaînée : depuis trois images réelles, le prédicteur se relit lui-même pendant K pas, avec les vraies actions
@torch.no_grad()
def balayage(m, n=24):
    z = m.encoder(imgs[None])[0][None, :3]; a0 = ACT_VAL[J, T - 2:T + 1].copy(); r = float(np.linalg.norm(a0[-1])); res = []
    for k in range(n):
        th = 2 * np.pi * k / n; a = a0.copy(); a[-1] = [r * np.cos(th), r * np.sin(th)]
        res.append({"a": R(a[-1], 3), "pred": R(m.predire(z, torch.from_numpy(a)[None])[0, -1])})
    return res
out["sweep"] = balayage(ref)
@torch.no_grad()
def imagination(m, K=5):
    s = T - K; im = IMAGES_VAL[J, s - 2:s + K + 1]; zr = m.encoder(im[None])[0]; ctx = zr[:3].clone(); chain = []
    for k in range(K):
        a = torch.from_numpy(ACT_VAL[J, s - 2 + k:s + 1 + k])[None]
        zh = m.predire(ctx[None], a)[0, -1]; chain.append(zh); ctx = torch.cat([ctx[1:], zh[None]])
    err = [float(((zh - zr[3 + k]) ** 2).sum()) for k, zh in enumerate(chain)]
    return {"start": int(s), "img": [R(i, 3) for i in im], "pos": R(POS_VAL[J, s - 2:s + K + 1], 3), "actions": R(ACT_VAL[J, s - 2:s + K], 3),
            "z": R(zr), "imagined": R(torch.stack(chain)), "err": R(err)}
out["rollout"] = imagination(ref)
print("imagination enchaînée, erreur par pas :", out["rollout"]["err"])

# ---------------- l'entraînement du cours, rejoué, avec quelques états gardés
def tirer_lot(taille, rng):
    i = rng.integers(0, len(IMAGES_APP), taille)[:, None]
    t = rng.integers(0, IMAGES_APP.shape[1] - 3, taille)[:, None] + np.arange(4)
    images = torch.from_numpy(IMAGES_APP[i, t]).float() / 255
    return images, torch.from_numpy(ACT_APP[i, t[:, :3]])
def pas_entrainement(modele, images, actions, lam):
    z = modele.encoder(images)
    pred = modele.predire(z[:, :3], actions)
    perte_pred = (pred - z[:, 1:]).pow(2).mean()
    perte_sigreg = sigreg(z.transpose(0, 1), 64)
    return perte_pred + lam * perte_sigreg, perte_pred
GARDE = [0, 5, 15, 40, 100, 250, 500, 1000]
def entrainer(lam=0.09, n_iter=1000, lot=64, pas_max=1e-3, graine=0):
    torch.manual_seed(graine); rng = np.random.default_rng(graine)
    modele = MiniJEPA()
    opt = torch.optim.AdamW(modele.parameters(), lr=pas_max, weight_decay=1e-3)
    chauffe = n_iter // 20
    cal = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / chauffe) * 0.5 * (1 + np.cos(np.pi * k / n_iter)))
    etats, pertes = {}, {}
    modele.train()
    for k in range(n_iter + 1):
        images, actions = tirer_lot(lot, rng)
        perte, perte_pred = pas_entrainement(modele, images, actions, lam)
        if k in GARDE: etats[k] = copy.deepcopy(modele.state_dict()); pertes[k] = perte_pred.item()
        if k == n_iter: break
        opt.zero_grad(); perte.backward(); torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0); opt.step(); cal.step()
    return etats, pertes
etats, pertes = entrainer()
fin = charger(etat=etats[1000])
ecart = max(float((a - b).abs().max()) for a, b in zip(fin.state_dict().values(), ref.state_dict().values()))
print(f"rejeu de l'entraînement : écart maximal aux poids du cours {ecart:.2e}")
tr = {"iters": GARDE, "lossBatch": R([pertes[k] for k in GARDE]), "pred": [], "err": [], "lanes": [], "weights": [], "conv1w": [], "weightGap": ecart}
for k in GARDE:
    m = charger(etat=etats[k]); _, zk, pk = exemple(m)
    tr["pred"].append(R(pk)); tr["err"].append(R(((pk - zk[3]) ** 2).sum()))
    tr["lanes"].append([lane(interieur(m, imgs[2])), lane(interieur(m, imgs[3]))])
    tr["weights"].append({"lin": tex(m.cnn[5].weight), "proj1": tex(m.projecteur[0].weight), "proj2": tex(m.projecteur[3].weight)})
    tr["conv1w"].append(R(m.cnn[0].weight[:, 0]))
out["train"] = tr
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("écrit", OUT, os.path.getsize(OUT), "octets ; erreurs de l'exemple au fil de l'entraînement :", tr["err"])
