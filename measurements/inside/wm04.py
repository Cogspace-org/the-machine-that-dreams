"""wm04.py : le monde jouet, le mini-JEPA (avec derouler de WM 05) et SIGReg, recopiés tels quels de notebooks.
Importé par export_collapse_cem.py (export_encoder.py garde sa propre copie, identique)."""
import os
import numpy as np
import torch
import torch.nn as nn
WM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks")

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
    def derouler(self, z, actions):            # WM 05 : z (B, 3, d), actions (B, 3 + H - 1, 2) -> (B, H, d) imaginés
        for h in range(actions.shape[1] - 2):
            suivant = self.predire(z[:, -3:], actions[:, h:h + 3])[:, -1:]
            z = torch.cat([z, suivant], dim=1)
        return z[:, 3:]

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


def pas_monde(p, a):
    q = np.clip(p + VITESSE * np.clip(a, -1, 1), RAYON, TAILLE - 1 - RAYON)
    glisse_y = np.stack([p[..., 0], q[..., 1]], -1)
    glisse_x = np.stack([q[..., 0], p[..., 1]], -1)
    repli = np.where(~interdit(glisse_y)[..., None], glisse_y, np.where(~interdit(glisse_x)[..., None], glisse_x, p))
    return np.where(interdit(q)[..., None], repli, q)

def charger(nom):
    m = MiniJEPA(); m.load_state_dict(torch.load(WM + "/resultats/" + nom)); return m.eval().requires_grad_(False)
