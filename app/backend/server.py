"""API de l'application SuperRes Studio (FastAPI) et service de l'interface web.

Documentation interactive de l'API : http://localhost:8000/docs
"""
import io, platform, threading, time, uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from app.backend import inference as inf
from app.backend import library, results
from src.utils.env import ckpt_dir, detect_env

FRONT = Path(__file__).resolve().parents[1] / "frontend"
ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_MB, MAX_JOBS = 25, 30

app = FastAPI(title="SuperRes Studio", version="1.0",
              description="Super-résolution ×4 : bicubique, CNN (EDSR-lite), GAN et diffusion.")
jobs = OrderedDict()                     # historique en mémoire (perdu à l'arrêt du serveur)
executor = ThreadPoolExecutor(max_workers=1)


def png(arr):
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def img_png(img):
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()


# ------------------------------------------------------------------ informations
@app.get("/api/health")
def health():
    return {"app": "SuperRes Studio", "status": "ok", "device": inf.DEVICE, "env": detect_env(), "torch": torch.__version__.split("+")[0],
            "python": platform.python_version(), "checkpoints": str(ckpt_dir()),
            "engines_available": [e["key"] for e in inf.status() if e["available"]]}


@app.get("/api/engines")
def engines():
    cards = results.engine_cards()
    return [{**e, "stats": cards.get(e["key"])} for e in inf.status()]


@app.get("/api/results")
def get_results():
    return results.build()


@app.get("/api/figures/{kind}/{name}")
def figure(kind: str, name: str):
    base = {"figures": ROOT / "results" / "figures", "hallucinations": ROOT / "results" / "hallucinations"}.get(kind)
    path = (base / name).resolve() if base else None
    if not path or path.parent != base.resolve() or not path.exists() or path.suffix != ".png":
        raise HTTPException(404, "figure introuvable")
    return FileResponse(path)


# ------------------------------------------------------------------ bibliothèque d'images de test
@app.get("/api/library")
def get_library():
    return library.listing()


@app.post("/api/library/download")
def download_library():
    return library.start_download()


@app.get("/api/library/{set_name}/{image}")
def library_image(set_name: str, image: str, thumb: bool = False):
    path = library.find(set_name, image)
    if not path:
        raise HTTPException(404, "image introuvable dans la bibliothèque")
    if thumb:
        return Response(library.thumb(str(path), path.stat().st_mtime), media_type="image/jpeg")
    return FileResponse(path)


# ------------------------------------------------------------------ travaux d'agrandissement
def _process(job, img, keys, mode, steps, seed, want_unc):
    try:
        job["state"] = "running"
        max_side = min(inf.MAX_SIDE[k] for k in keys)
        if mode == "test":
            lr, hr, zone = inf.make_test_pair(img, max_side)   # même zone pour toutes les méthodes
            job["images"]["hr"] = img_png(hr)
            job["zone"] = zone
            if zone is not None:
                if not zone["full"]:
                    slow = min(keys, key=lambda k: inf.MAX_SIDE[k])
                    job["notes"].append(f"zone testée : {zone['w']}×{zone['h']} px au centre de l'image "
                                        f"{zone['image'][0]}×{zone['image'][1]} (départ x={zone['x']}, y={zone['y']}), "
                                        f"en pleine résolution : sans GPU, {inf.ENGINES[slow]['name']} est limité "
                                        f"à {max_side} px par côté pour la petite image")
            elif max(img.size) > max_side * 4:
                job["notes"].append(f"image réduite à {hr.width}×{hr.height} pour rester rapide sur {inf.DEVICE.upper()}")
            if min(lr.size) < 48:                      # trop peu d'information : les notes ne sont pas représentatives
                job["notes"].append(f"image trop petite pour un test représentatif : les méthodes ne reçoivent que "
                                    f"{lr.width}×{lr.height} px. Utilisez une image d'au moins 192 px de côté (idéalement 384 px ou plus)")
        else:
            lr, reduced = inf.fit(img, max_side)
            hr = None
            if reduced:
                job["notes"].append(f"image réduite à {lr.width}×{lr.height} avant agrandissement (limite {inf.DEVICE.upper()})")
        job["images"]["lr"] = img_png(lr)
        job["images"]["lr_view"] = img_png(lr.resize((lr.width * 4, lr.height * 4), Image.NEAREST))
        job["input"] = {"lr": [lr.width, lr.height], "out": [lr.width * 4, lr.height * 4]}
        units = [(k, 1) for k in keys] + ([("unc", 2)] if want_unc else [])
        total, done = sum(u for _, u in units), 0
        diff_out = None
        for k in keys:
            job["message"] = f"{inf.ENGINES[k]['name']}…"
            cb = lambda p, d=done: job.__setitem__("progress", (d + p) / total)
            arr, ms = inf.run(k, lr, steps, seed, cb)
            done += 1
            res = {"engine": k, "name": inf.ENGINES[k]["name"] + (f" ({steps} étapes)" if k == "diffusion" else ""), "ms": round(ms, 1)}
            if hr is not None:
                res["metrics"] = inf.metrics(arr, hr)
            job["images"][k] = png(arr)
            job["results"].append(res)
            if k == "diffusion":
                diff_out = arr
        if want_unc and diff_out is not None:
            runs = [diff_out]
            for s in (1, 2):
                job["message"] = f"Carte d'incertitude : tirage {s + 1}/3…"
                cb = lambda p, d=done: job.__setitem__("progress", (d + p) / total)
                runs.append(inf.run("diffusion", lr, steps, seed + s, cb)[0]); done += 1
            umap, mean_std = inf.uncertainty_map(runs)
            job["images"]["uncertainty"] = png(umap)
            job["uncertainty"] = round(mean_std, 5)
        job.update(state="done", progress=1.0, message="Terminé", finished=time.time())
    except Exception as e:                                         # l'erreur est montrée à l'utilisateur
        job.update(state="error", message=str(e))


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), engines: str = Form("cnn"), mode: str = Form("upscale"),
                     steps: int = Form(10), seed: int = Form(0), uncertainty: bool = Form(False)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f"image trop lourde (maximum {MAX_UPLOAD_MB} Mo)")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "fichier illisible : envoyer une image (PNG, JPEG...)")
    if min(img.size) < 8:
        raise HTTPException(400, "image trop petite (au moins 8×8 pixels)")
    keys = [k for k in engines.split(",") if k]
    avail = {e["key"] for e in inf.status() if e["available"]}
    bad = [k for k in keys if k not in inf.ENGINES]
    if not keys or bad:
        raise HTTPException(400, f"moteur inconnu : {bad or 'aucun'}")
    missing = [k for k in keys if k not in avail]
    if missing:
        raise HTTPException(409, f"modèle non disponible (fichier .pth absent) : {', '.join(missing)}")
    if mode not in ("upscale", "test"):
        raise HTTPException(400, "mode : upscale ou test")
    steps = int(min(50, max(1, steps)))
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "state": "queued", "progress": 0.0, "message": "En attente…", "created": time.time(),
           "filename": file.filename, "mode": mode, "engines": keys, "steps": steps, "seed": seed,
           "results": [], "images": {}, "notes": [], "input": None, "zone": None}
    jobs[jid] = job
    while len(jobs) > MAX_JOBS:
        jobs.popitem(last=False)
    executor.submit(_process, job, img, keys, mode, steps, seed, uncertainty and "diffusion" in keys)
    return public(job)


def public(job):
    return {k: v for k, v in job.items() if k != "images"} | {"images": sorted(job["images"])}


@app.get("/api/jobs")
def list_jobs():
    return [public(j) for j in reversed(jobs.values())]


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    if jid not in jobs:
        raise HTTPException(404, "travail introuvable (le serveur a peut-être redémarré)")
    return public(jobs[jid])


@app.get("/api/jobs/{jid}/{name}.png")
def job_image(jid: str, name: str, download: bool = False):
    job = jobs.get(jid)
    if not job or name not in job["images"]:
        raise HTTPException(404, "image introuvable")
    headers = {"Content-Disposition": f'attachment; filename="superres_{name}_{jid}.png"'} if download else {}
    return Response(job["images"][name], media_type="image/png", headers=headers)


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    jobs.pop(jid, None)
    return {"deleted": jid}


@app.exception_handler(404)
async def not_found(request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": getattr(exc, "detail", "introuvable")}, status_code=404)
    return FileResponse(FRONT / "index.html")          # application d'une seule page


app.mount("/", StaticFiles(directory=FRONT, html=True), name="frontend")
