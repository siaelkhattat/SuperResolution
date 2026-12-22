import numpy as np, pandas as pd, torch, yaml
from pathlib import Path
from tqdm import tqdm
from src.data.dataset import SRDataset
from src.eval.metrics import psnr, ssim, lpips_score
from src.utils.env import default_device

def to_np(t):
    return t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float32)

def get_datasets(cfg_path="configs/data.yaml"):
    """Set5 et Set14 en entier ; DIV2K_test_c512 = carre central 512x512 des 50 images de test.
    Le recadrage est necessaire pour la diffusion (memoire et temps) et il est applique a
    toutes les methodes. Ne pas comparer ces scores a ceux d'images DIV2K entieres."""
    cfg = yaml.safe_load(open(cfg_path))
    raw, s = Path(cfg["raw_dir"]), cfg["scale"]
    test_names = Path("data/splits/test.txt").read_text().split()
    return {
        "Set5": SRDataset(raw / "Set5", scale=s, train=False),
        "Set14": SRDataset(raw / "Set14", scale=s, train=False),
        "DIV2K_test_c512": SRDataset(raw / "DIV2K_train_HR", names=test_names, scale=s, train=False, center_crop=512),    }

@torch.no_grad()
def evaluate_method(name, model, datasets, device=None, shave=4):
    device = device or default_device()
    model = model.to(device).eval()
    rows = []
    for dname, ds in datasets.items():
        for i in tqdm(range(len(ds)), desc=f"{name} on {dname}"):
            lr, hr = ds[i]
            sr = model(lr[None].to(device))[0]
            sr_np, hr_np = to_np(sr), to_np(hr)
            rows.append({
                "method": name, "dataset": dname, "image": ds.files[i % len(ds.files)].name,
                "psnr": psnr(sr_np, hr_np, shave), "ssim": ssim(sr_np, hr_np, shave),
                "lpips": lpips_score(sr_np, hr_np, device),
            })
    return pd.DataFrame(rows)

def summarize(df):
    return (df.groupby(["method", "dataset"])[["psnr", "ssim", "lpips"]]
              .mean().round(4).reset_index())

# Methodes du tableau final, dans l'ordre d'affichage
METHODS = ["bicubic", "edsr_lite_100ep", "edsr_gan", "diffusion_ddim10"]

def update_summary(tables="results/tables"):
    """Reconstruit summary_all.csv a partir des fichiers per_image_*.csv deja presents."""
    tables = Path(tables)
    files = [tables / f"per_image_{m}.csv" for m in METHODS]
    df = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    if df.duplicated(["method", "dataset", "image"]).any():
        raise ValueError("Images comptees deux fois dans les fichiers per_image_*.csv.")
    sets = df.groupby("method")["dataset"].agg(lambda d: tuple(sorted(set(d))))
    if sets.nunique() > 1:
        raise ValueError(f"Methodes evaluees sur des jeux differents, relancer l'evaluation : {sets.to_dict()}")
    out = summarize(df).merge(df.groupby(["method", "dataset"]).size().rename("n_images").reset_index())
    out["method"] = pd.Categorical(out["method"], METHODS, ordered=True)
    out = out.sort_values(["dataset", "method"]).reset_index(drop=True)
    out.to_csv(tables / "summary_all.csv", index=False)
    return out
