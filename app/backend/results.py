"""Résultats du projet (results/tables/*.csv) mis en forme pour l'écran « Analyses »."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
METHODS = ["bicubic", "edsr_lite_100ep", "edsr_gan", "diffusion_ddim10"]
ENGINE_OF = {"bicubic": "bicubic", "edsr_lite_100ep": "cnn", "edsr_gan": "gan", "diffusion_ddim10": "diffusion"}


def _rows(df, nd=4):
    return json.loads(df.round(nd).to_json(orient="records"))


def _csv(name):
    p = T / name
    return pd.read_csv(p) if p.exists() else None


def build():
    per = pd.concat([pd.read_csv(T / f"per_image_{m}.csv") for m in METHODS], ignore_index=True)
    steps = pd.read_csv(T / "per_image_diffusion_steps.csv")
    steps["steps"] = steps.method.str.extract(r"(\d+)").astype(int)
    steps = steps.groupby(["dataset", "steps"])[["psnr", "ssim", "lpips"]].mean().reset_index()
    ci, hal = _csv("stats_methods_ci.csv"), _csv("hallucinations_summary.csv")
    return {
        "summary": _rows(pd.read_csv(T / "summary_all.csv")),
        "per_image": _rows(per[["method", "dataset", "image", "psnr", "ssim", "lpips"]], 5),
        "methods_ci": _rows(ci) if ci is not None else [],
        "steps": _rows(steps),
        "speed": _rows(pd.read_csv(T / "speed_all.csv"), 3),
        "train": {"cnn": _rows(pd.read_csv(T / "train_log_edsr_lite.csv")),
                  "gan": _rows(pd.read_csv(T / "train_log_edsr_gan.csv")),
                  "diffusion": _rows(pd.read_csv(T / "train_log_diffusion.csv"))},
        "hallucinations": _rows(hal) if hal is not None else [],
        "figures": sorted(p.name for p in FIG.glob("zoom_*.png")),
        "cards": sorted(p.name for p in (ROOT / "results" / "hallucinations").glob("card_*.png")),
    }


def engine_cards():
    """Chiffres clés par moteur (DIV2K_test_c512, vitesse GPU et CPU) pour l'écran « Modèles »."""
    s = pd.read_csv(T / "summary_all.csv").query("dataset == 'DIV2K_test_c512'")
    sp = pd.read_csv(T / "speed_all.csv")
    out = {}
    for m in METHODS:
        r = s[s.method == m].iloc[0]
        g = sp[(sp.method == m)]
        pick = lambda dev, size: (lambda q: None if q.empty else round(float(q.ms_median.iloc[0]), 2))(
            g[(g.device == dev) & (g.lr_size == size)])
        out[ENGINE_OF[m]] = {"psnr": round(float(r.psnr), 2), "ssim": round(float(r.ssim), 3), "lpips": round(float(r.lpips), 3),
                             "gpu_ms_256": pick("cuda", "256x256"), "cpu_ms_64": pick("cpu", "64x64"),
                             "params_m": round(float(g.params_m.iloc[0]), 2) if not g.empty else None}
    return out
