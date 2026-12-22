"""Bibliothèque d'images de test : Set5 et Set14, les jeux de référence de la super-résolution.

Les images sont téléchargées une seule fois (quelques Mo, depuis Hugging Face, comme dans le notebook
Kaggle) dans data/raw/, qui n'est jamais versionné. Aucune de ces images n'a servi à l'entraînement.
"""
import io, threading
from functools import lru_cache

import pandas as pd
from PIL import Image

from app.backend.results import T, METHODS, ENGINE_OF
from src.utils.env import storage_root

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
SETS = {
    "Set5": "5 images classiques (bébé, oiseau, papillon, visage, femme). Le test le plus courant des articles.",
    "Set14": "14 images variées : textures (babouin, tissu), texte (BD, journal), visages, paysages.",
}
state = {"state": "idle", "message": ""}          # téléchargement en cours ou non


def raw_dir():
    return storage_root() / "data" / "raw"


def images(name):
    d = raw_dir() / name
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.is_dir() else []


@lru_cache(maxsize=1)
def _scores():
    """Scores mesurés sur Kaggle pour chaque image : {(jeu, image): {moteur: {psnr, ssim, lpips}}}."""
    out = {}
    for m in METHODS:
        p = T / f"per_image_{m}.csv"
        if not p.exists():
            continue
        for r in pd.read_csv(p).itertuples():
            out.setdefault((r.dataset, r.image), {})[ENGINE_OF[m]] = {
                "psnr": round(r.psnr, 2), "ssim": round(r.ssim, 4), "lpips": round(r.lpips, 4)}
    return out


@lru_cache(maxsize=64)
def _size(path, mtime):
    with Image.open(path) as im:
        return im.size


def listing():
    sets = []
    for name, desc in SETS.items():
        imgs = [{"name": p.name, "size": list(_size(str(p), p.stat().st_mtime)),
                 "kaggle": _scores().get((name, p.name))} for p in images(name)]
        sets.append({"name": name, "description": desc, "downloaded": bool(imgs), "images": imgs})
    return {"sets": sets, "download": dict(state), "folder": str(raw_dir())}


def find(set_name, image):
    if set_name not in SETS:
        return None
    return next((p for p in images(set_name) if p.name == image), None)


@lru_cache(maxsize=64)
def thumb(path, mtime, side=320):
    with Image.open(path) as im:
        im = im.convert("RGB"); im.thumbnail((side, side), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
        return buf.getvalue()


def _download():
    try:
        state.update(state="running", message="Téléchargement de Set5 et Set14…")
        from data.download import download_benchmarks
        download_benchmarks({"raw_dir": str(raw_dir())})
        state.update(state="done", message="Images prêtes")
    except Exception as e:                      # réseau coupé, paquet absent... : montré à l'utilisateur
        state.update(state="error", message=f"Échec du téléchargement : {e}")


def start_download():
    if state["state"] != "running":
        threading.Thread(target=_download, daemon=True).start()
        state.update(state="running", message="Démarrage…")
    return dict(state)
