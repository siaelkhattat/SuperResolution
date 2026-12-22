"""Moteur de calcul de l'application : charge les modèles entraînés (.pth) et agrandit les images.

Aucun entraînement. Les .pth sont lus dans le dossier checkpoints/ choisi par src/utils/env.py
(sur PC : SuperResolution/checkpoints/). Un modèle absent est signalé « indisponible ».
"""
import threading, time
import numpy as np
import torch
from PIL import Image

from src.eval.metrics import psnr, rgb_to_y, ssim
from src.models.bicubic import Bicubic
from src.utils.env import ckpt_dir, default_device

DEVICE = default_device()
ENGINES = {
    "bicubic":   {"name": "Bicubique", "file": None, "tagline": "Instantané · référence sans IA"},
    "cnn":       {"name": "CNN (EDSR-lite)", "file": "edsr_lite_best.pth", "tagline": "Rapide · le plus fidèle"},
    "gan":       {"name": "GAN", "file": "edsr_gan_best.pth", "tagline": "Rapide · plus net"},
    "diffusion": {"name": "Diffusion", "file": "diffusion_best.pth", "tagline": "Lent · le plus réaliste"},
}
# taille maximale de l'image d'entrée (côté le plus long, en pixels) pour garder un temps raisonnable
MAX_SIDE = {"cuda": {"bicubic": 2048, "cnn": 1024, "gan": 1024, "diffusion": 256},
            "cpu": {"bicubic": 1024, "cnn": 384, "gan": 384, "diffusion": 96}}[DEVICE]

_models, _lock = {}, threading.Lock()


def status():
    out = []
    for key, e in ENGINES.items():
        path = ckpt_dir() / e["file"] if e["file"] else None
        out.append({"key": key, "name": e["name"], "tagline": e["tagline"],
                    "available": path is None or path.exists(), "loaded": key in _models,
                    "file": e["file"], "size_mb": round(path.stat().st_size / 2**20, 1) if path and path.exists() else None,
                    "max_side": MAX_SIDE[key]})
    return out


def load(key):
    if key in _models:
        return _models[key]
    e = ENGINES[key]
    if key == "bicubic":
        model = Bicubic(4)
    else:
        path = ckpt_dir() / e["file"]
        if not path.exists():
            raise FileNotFoundError(f"Modèle absent : {path}")
        if key == "diffusion":
            from src.models.diffusion import load_diffusion_sr
            model, _ = load_diffusion_sr(path, device=DEVICE)
        else:
            from src.models.edsr_lite import EDSRLite
            ck = torch.load(path, map_location=DEVICE)
            model = EDSRLite(**ck["arch"]); model.load_state_dict(ck["model"])
    _models[key] = model.to(DEVICE).eval()
    return _models[key]


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(DEVICE)


def to_array(t):
    return t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def diffusion_sample(diff, lr, steps, seed, progress=None):
    """Même calcul que DiffusionSR.forward (DDIM, eta = 0), avec un rappel de progression par étape."""
    cond = torch.nn.functional.interpolate(lr, scale_factor=diff.scale, mode="bicubic", align_corners=False).clamp(0, 1)
    g = torch.Generator(device=lr.device).manual_seed(int(seed))
    x = torch.randn(cond.shape, generator=g, device=lr.device)
    ts = torch.linspace(diff.T - 1, 0, int(steps)).round().long().tolist()
    for i, t in enumerate(ts):
        ab_t = diff.ac[t]
        ab_prev = diff.ac[ts[i + 1]] if i + 1 < len(ts) else torch.ones_like(ab_t)
        x0 = diff.predict_x0(x, cond, torch.full((cond.shape[0],), t, device=lr.device)).clamp(-1, 1)
        eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        if progress:
            progress((i + 1) / len(ts))
    return (cond + x0 / diff.rs).clamp(0, 1)


def run(key, lr_img, steps=10, seed=0, progress=None):
    """Agrandit une image PIL basse résolution ×4. Renvoie (tableau HxWx3 dans [0,1], millisecondes)."""
    with _lock:                                   # un calcul à la fois : le processeur n'est pas partagé
        model = load(key)
        x = to_tensor(lr_img)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        if key == "diffusion":
            out = diffusion_sample(model, x, steps, seed, progress)
        else:
            with torch.no_grad():
                out = model(x)
            if progress: progress(1.0)
        if DEVICE == "cuda": torch.cuda.synchronize()
        return to_array(out), (time.perf_counter() - t0) * 1000


def fit(img, max_side):
    """Réduit l'image si elle dépasse max_side (côté le plus long). Renvoie (image, réduite ?)."""
    if max(img.size) <= max_side:
        return img, False
    r = max_side / max(img.size)
    return img.resize((max(1, round(img.width * r)), max(1, round(img.height * r))), Image.BICUBIC), True


def make_test_pair(img, max_lr_side, crop=None):
    """Mode « tester la qualité » : la vérité (HR) est réduite 4 fois comme dans l'évaluation du
    projet (PIL, bicubique), puis les méthodes la reconstruisent. Renvoie (LR, HR, zone).

    Sans GPU (crop=True par défaut) : au lieu de réduire toute l'image, on découpe au centre une
    ZONE en pleine résolution de max_lr_side × 4 pixels au plus (comme le recadrage central de
    DIV2K_test_c512). Une image plus petite est gardée entière, jamais agrandie.
    zone = {x, y, w, h, image: [largeur, hauteur], full: zone = image entière}.
    Sur GPU (crop=False) : comportement d'origine, l'image entière est réduite si besoin (zone = None)."""
    if crop is None:
        crop = DEVICE != "cuda"
    side = max_lr_side * 4
    if crop:
        w, h = min(img.width, side), min(img.height, side)
        w, h = w - w % 4, h - h % 4
        x, y = (img.width - w) // 2, (img.height - h) // 2
        hr = img.crop((x, y, x + w, y + h))
        zone = {"x": x, "y": y, "w": w, "h": h, "image": [img.width, img.height],
                "full": img.width - w < 4 and img.height - h < 4}
    else:
        hr, _ = fit(img, side)
        w, h = hr.width - hr.width % 4, hr.height - hr.height % 4
        hr, zone = hr.crop((0, 0, w, h)), None
    return hr.resize((w // 4, h // 4), Image.BICUBIC), hr, zone


def metrics(sr, hr_img):
    hr = np.asarray(hr_img, dtype=np.float32) / 255
    out = {"psnr": round(float(psnr(sr, hr)), 2), "ssim": round(float(ssim(sr, hr)), 4)}
    try:                                           # LPIPS seulement si la bibliothèque est installée
        import lpips  # noqa: F401
        from src.eval.metrics import lpips_score
        out["lpips"] = round(float(lpips_score(sr, hr, DEVICE)), 4)
    except Exception:
        pass
    return out


def uncertainty_map(runs):
    """Écart-type de la luminance entre plusieurs tirages de la diffusion -> image colorée."""
    ys = np.stack([rgb_to_y(r) for r in runs])
    std = ys.std(axis=0)
    v = np.clip(std / max(np.percentile(std, 99), 1e-6), 0, 1)[..., None]
    lo, hi = np.array([0.97, 0.98, 1.0]), np.array([0.05, 0.24, 0.49])         # blanc -> bleu nuit
    return lo * (1 - v) + hi * v, float(std.mean())
