"""Figures de comparaison, partagees par tous les notebooks."""
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from src.eval.evaluate import to_np
from src.eval.metrics import psnr
from src.utils.env import default_device

FIG_DIR = Path("results/figures")


@torch.no_grad()
def zoom_compare(datasets, methods, dname, idx, box, save_as, device=None):
    """Image entiere (haut) et zoom (bas) pour chaque methode, puis la verite terrain.
    methods : {titre: modele} ; box = (y, x, taille) en pixels HR."""
    if dname not in datasets:
        raise KeyError(f"Jeu {dname!r} inconnu. Jeux disponibles : {list(datasets)}")
    device = device or default_device()
    lr, hr = datasets[dname][idx]
    y, x, s = box
    H, W = hr.shape[-2:]
    if not (0 <= y <= H - s and 0 <= x <= W - s):
        raise ValueError(f"La zone {box} sort de l'image {dname}[{idx}] ({H}x{W}).")
    outs = {k: to_np(m.to(device).eval()(lr[None].to(device))[0]) for k, m in methods.items()}
    truth = to_np(hr)
    outs["HR (truth)"] = truth

    n = len(outs)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 7.6))
    for j, (title, im) in enumerate(outs.items()):
        crop = im[y:y + s, x:x + s]
        ax[0, j].imshow(im); ax[0, j].set_title(title)
        ax[0, j].add_patch(Rectangle((x, y), s, s, fill=False, ec="red", lw=2))
        ax[1, j].imshow(crop, interpolation="nearest")
        if j < n - 1:
            ax[1, j].set_title(f"crop PSNR {psnr(crop, truth[y:y + s, x:x + s], shave=0):.1f} dB")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    fig.suptitle(f"{dname} - image {idx} - zoom {s}x{s} at (y={y}, x={x})")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{save_as}.png", dpi=150)
    plt.show()
