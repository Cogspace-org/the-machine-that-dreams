"""E12 · une passe de Matrix-Game 3.0 (Skywork AI), sans rien changer au modèle.

Lancé par le notebook E12_matrix_game3.ipynb : `python run_e12.py passe.json`.
Trois ajouts, tous AUTOUR du pipeline du dépôt (SkyworkAI/Matrix-Game, dossier Matrix-Game-3) :

1. L'attention. Le dépôt appelle `flash_attention` (flash-attn à longueurs variables), qu'on ne
   compile pas sur Colab. Avec un lot de 1, ce calcul est exactement : couper les clés et les
   valeurs à leur longueur utile, puis l'attention SDPA de PyTorch. Même calcul, autre noyau.
   (Le repli SDPA du dépôt, lui, ignore les longueurs : on ne l'utilise pas.)
2. Les touches. Le dépôt tire une suite au hasard (`Bench_actions_universal`) ; on lui donne la
   nôtre, fixée d'avance et lue dans le fichier de la passe.
3. L'enregistrement. La vidéo brute (le dépôt dessine un clavier sur les images : sa version est
   gardée à côté, `_overlay.mp4`), la première image en PNG, une planche d'une image par seconde,
   la trace des touches image par image, les durées et la mémoire.
"""
import os, sys, json, time

T0 = time.time()
CFG = json.load(open(sys.argv[1]))
os.chdir(CFG['mg3'])
sys.path.insert(0, CFG['mg3'])

import numpy as np
import torch
import torch.nn.functional as F


def sdpa_varlen(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None,
                causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16,
                version=None):
    """Même signature et même résultat que `wan.modules.attention.flash_attention`.
    q : [B, Lq, N, C], k et v : [B, Lk, N, C]. Le dépôt ne passe jamais q_lens (son
    `unflatten(0, (b, lq))` l'interdit), seulement k_lens : les requêtes de remplissage sont
    calculées, sur les seules clés utiles, comme dans flash-attn."""
    assert tuple(window_size) == (-1, -1) and dropout_p == 0. and not causal, (window_size, dropout_p, causal)
    half = (torch.float16, torch.bfloat16)
    b, lq, out_dtype = q.size(0), q.size(1), q.dtype
    q = q if q.dtype in half else q.to(dtype)
    k = k if k.dtype in half else k.to(dtype)
    v = v if v.dtype in half else v.to(dtype)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    outs = []
    for i in range(b):
        nq = lq if q_lens is None else int(q_lens[i])
        nk = k.size(1) if k_lens is None else int(k_lens[i])
        qi = q[i:i + 1, :nq].transpose(1, 2)
        ki = k[i:i + 1, :nk].transpose(1, 2)
        vi = v[i:i + 1, :nk].transpose(1, 2)
        if ki.size(1) != qi.size(1):
            r = qi.size(1) // ki.size(1)
            ki, vi = ki.repeat_interleave(r, 1), vi.repeat_interleave(r, 1)
        o = F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale).transpose(1, 2)
        if nq < lq:
            o = torch.cat([o, o.new_zeros(1, lq - nq, *o.shape[2:])], 1)
        outs.append(o)
    return torch.cat(outs).type(out_dtype)


def patch_attention():
    import wan.modules.attention as WA
    import wan.modules.model as WMod
    WA.flash_attention = sdpa_varlen
    WMod.flash_attention = sdpa_varlen
    try:
        import wan.distributed.ulysses as WU
        WU.flash_attention = sdpa_varlen
    except Exception:
        pass


def our_actions(num_frames, num_samples_per_action=4):
    """À la place de `Bench_actions_universal` : la suite de la passe, image par image."""
    A = CFG['actions']
    assert len(A['keyboard']) >= num_frames, (len(A['keyboard']), num_frames)
    return {'keyboard_condition': torch.tensor(A['keyboard'][:num_frames], dtype=torch.float32),
            'mouse_condition': torch.tensor(A['mouse'][:num_frames], dtype=torch.float32)}


def sheet(frames, fps, path, cols=6, w=320):
    from PIL import Image
    idx = list(range(0, len(frames), fps))
    h = round(frames.shape[1] * w / frames.shape[2])
    rows = (len(idx) + cols - 1) // cols
    S = Image.new('RGB', (cols * w, rows * h), (20, 20, 24))
    for j, k in enumerate(idx):
        S.paste(Image.fromarray(frames[k]).resize((w, h), Image.LANCZOS), ((j % cols) * w, (j // cols) * h))
    S.save(path, quality=88)
    return idx


def first_frame_corr(image_path, frame):
    """La première image produite contre l'image donnée, recadrée au centre puis réduite comme
    le fait le dépôt (`CenterCropResizeVideo`) : corrélation des niveaux de gris en 80 × 44."""
    from PIL import Image
    im = Image.open(image_path).convert('RGB')
    W0, H0 = im.size
    th, tw = frame.shape[0], frame.shape[1]
    r = min(W0 / tw, H0 / th)
    cw, ch = tw * r, th * r
    im = im.crop(((W0 - cw) / 2, (H0 - ch) / 2, (W0 + cw) / 2, (H0 + ch) / 2))
    a = np.asarray(im.resize((80, 44), Image.BILINEAR).convert('L'), dtype=float).ravel()
    b = np.asarray(Image.fromarray(frame).resize((80, 44), Image.BILINEAR).convert('L'), dtype=float).ravel()
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def patch_saving():
    import imageio
    import pipeline.inference_pipeline as PIP
    orig = PIP.process_video
    out = CFG['out']

    def save(input_video, output_video, config, *a, **kw):
        raw = np.ascontiguousarray(input_video).astype(np.uint8).copy()   # le dépôt dessine dessus
        wr = imageio.get_writer(out + '.mp4', fps=CFG['fps'], codec='libx264', macro_block_size=16,
                                ffmpeg_params=['-crf', '12', '-preset', 'slow', '-pix_fmt', 'yuv420p'])
        for f in raw:
            wr.append_data(f)
        wr.close()
        imageio.imwrite(out + '_f0000.png', raw[0])
        imageio.imwrite(out + '_last.png', raw[-1])
        shown = sheet(raw, CFG['fps'], out + '_sheet.jpg')
        key, mouse = config
        meta = {k: CFG[k] for k in ('name', 'scene', 'image', 'prompt', 'seed', 'iterations', 'fps', 'args')}
        meta.update({
            'frames': int(raw.shape[0]), 'height': int(raw.shape[1]), 'width': int(raw.shape[2]),
            'seconds_total': round(time.time() - T0, 1),
            'max_gpu_mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
            'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
            'attention': 'SDPA de PyTorch, clés et valeurs coupées à leur longueur utile (= flash-attn varlen, lot de 1)',
            'sheet_frames': shown,
            'first_frame_corr': first_frame_corr(CFG['image'], raw[0]),
            'keyboard_used': np.asarray(key).round(3).tolist(),
            'mouse_used': np.asarray(mouse).round(3).tolist(),
            'mean_abs_frame_diff': [round(float(np.abs(raw[i + 1].astype(np.int16) - raw[i]).mean()), 2)
                                    for i in range(len(raw) - 1)],
        })
        json.dump(meta, open(out + '.json', 'w'), indent=1)
        print('E12 enregistré :', out + '.mp4', meta['frames'], 'images', flush=True)
        orig(raw.copy(), out + '_overlay.mp4', config, *a, **kw)

    PIP.process_video = save


if __name__ == '__main__':
    patch_attention()
    import utils.utils as UU
    UU.Bench_actions_universal = our_actions
    patch_saving()
    sys.argv = ['generate.py'] + CFG['args']
    import generate as G
    G.generate(G._parse_args())     # le pipeline du dépôt finit par exit()
