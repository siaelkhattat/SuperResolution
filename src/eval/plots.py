"""Graphiques du rapport, tracés uniquement à partir des CSV de results/tables.

Aucun modèle, aucune donnée, aucun GPU nécessaires : marche sur Colab, Kaggle et PC.
    python -m src.eval.plots            # écrit les PNG dans results/figures/
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TABLES, FIGS = Path("results/tables"), Path("results/figures")

# Couleur fixe par méthode (palette validée daltonisme ; le bicubique, simple référence, en gris).
METHODS = {  # nom dans les CSV -> (étiquette, couleur)
    "bicubic":          ("Bicubique", "#8a8a8a"),
    "edsr_lite_100ep":  ("CNN (EDSR-lite)", "#257de0"),
    "edsr_gan":         ("GAN", "#f47230"),
    "diffusion_ddim10": ("Diffusion (10 étapes)", "#00a888"),
}
DATASETS = ["Set5", "Set14", "DIV2K_test_c512"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "figure.dpi": 100,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    path = FIGS / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("écrit :", path)
    return path


def _label(ax, x, y, text, dx=6, dy=4, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="bottom", fontsize=9, color=INK)


def quality_vs_speed(dataset="DIV2K_test_c512", lr_size="256x256"):
    """Qualité (PSNR, LPIPS) en fonction du temps de calcul GPU, une image 256x256 -> 1024x1024."""
    summ = pd.read_csv(TABLES / "summary_all.csv").query("dataset == @dataset")
    speed = pd.read_csv(TABLES / "speed_all.csv").query("device == 'cuda' and lr_size == @lr_size")
    df = summ.merge(speed[["method", "ms_median"]], on="method")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, title in [(axes[0], "psnr", "PSNR (dB) ↑ plus haut = mieux"),
                              (axes[1], "lpips", "LPIPS ↓ plus bas = mieux")]:
        for m, (lab, col) in METHODS.items():
            r = df[df.method == m]
            if r.empty: continue
            x, y = r.ms_median.iloc[0], r[metric].iloc[0]
            ax.scatter(x, y, s=70, color=col, edgecolor="white", linewidth=2, zorder=3)
            _label(ax, x, y, lab, ha="right" if m == "diffusion_ddim10" else "left",
                   dx=-6 if m == "diffusion_ddim10" else 6)
        ax.set_xscale("log")
        ax.set_xlabel("temps par image sur GPU (ms, échelle log)")
        ax.set_title(title)
        ax.margins(x=0.15, y=0.18)
    if metric == "lpips":
        axes[1].invert_yaxis()           # "mieux" toujours vers le haut
    fig.suptitle(f"Qualité contre vitesse - {dataset}, entrée {lr_size} (GPU Tesla T4)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "chart_quality_vs_speed.png")


def psnr_vs_lpips():
    """Compromis fidélité (PSNR) / réalisme perçu (LPIPS), un panneau par jeu de test."""
    summ = pd.read_csv(TABLES / "summary_all.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, d in zip(axes, DATASETS):
        s = summ[summ.dataset == d]
        for m, (lab, col) in METHODS.items():
            r = s[s.method == m]
            if r.empty: continue
            x, y = r.lpips.iloc[0], r.psnr.iloc[0]
            ax.scatter(x, y, s=70, color=col, edgecolor="white", linewidth=2, zorder=3)
            gan_y = s[s.method == "edsr_gan"].psnr      # Diffusion sous GAN : étiquette en dessous
            below = m == "diffusion_ddim10" and len(gan_y) and y <= gan_y.iloc[0]
            _label(ax, x, y, lab.split(" (")[0], dy=-16 if below else 4)
        ax.invert_xaxis()                # LPIPS faible (mieux) à droite
        ax.set_title(d)
        ax.set_xlabel("LPIPS (← moins bien | mieux →)")
        ax.margins(x=0.25, y=0.15)
    axes[0].set_ylabel("PSNR (dB), plus haut = mieux")
    fig.suptitle("Fidélité (PSNR) contre réalisme perçu (LPIPS) : aucune méthode ne gagne sur les deux",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "chart_psnr_vs_lpips.png")


def ddim_steps():
    """Effet du nombre d'étapes DDIM de la diffusion (Set5, Set14)."""
    df = pd.read_csv(TABLES / "per_image_diffusion_steps.csv")
    df["steps"] = df.method.str.extract(r"ddim(\d+)").astype(int)
    g = df.groupby(["dataset", "steps"])[["psnr", "lpips"]].mean().reset_index()
    cols = {"Set5": "#257de0", "Set14": "#f47230"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, title in [(axes[0], "psnr", "PSNR (dB) ↑"), (axes[1], "lpips", "LPIPS ↓")]:
        for d, col in cols.items():
            r = g[g.dataset == d].sort_values("steps")
            ax.plot(r.steps, r[metric], color=col, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=2)
            _label(ax, r.steps.iloc[-1], r[metric].iloc[-1], d, dy=-4)
        ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50]); ax.set_xticklabels(["5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_xlabel("nombre d'étapes DDIM (échelle log)")
        ax.set_title(title)
        ax.margins(x=0.12, y=0.15)
    axes[1].invert_yaxis()
    fig.suptitle("Diffusion : plus d'étapes = plus réaliste (LPIPS) mais moins fidèle (PSNR) et plus lent",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "chart_ddim_steps.png")


def training_curves():
    """Courbes de validation des trois entraînements, meilleur point marqué."""
    cnn = pd.read_csv(TABLES / "train_log_edsr_lite.csv").dropna(subset=["val_psnr"])
    gan_all = pd.read_csv(TABLES / "train_log_edsr_gan.csv")
    gan = gan_all.dropna(subset=["val_lpips"])
    dif = pd.read_csv(TABLES / "train_log_diffusion.csv")
    panels = [
        (cnn.epoch, cnn.val_psnr, "CNN : PSNR de validation (dB) ↑", "époque", "max", "#257de0"),
        (gan.epoch, gan.val_lpips, "GAN : LPIPS de validation ↓ (écarts < 0,01)", "époque", "min", "#f47230"),
        (gan_all.epoch, gan_all.d, "GAN : perte du discriminateur", "époque", None, "#f47230"),
        (dif.it, dif.val_lpips, "Diffusion : LPIPS de validation ↓", "itération", "min", "#00a888"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, (x, y, title, xl, best, col) in zip(axes.flat, panels):
        ax.plot(x, y, color=col)
        if best:
            i = y.idxmax() if best == "max" else y.idxmin()
            ax.scatter(x[i], y[i], s=70, color=col, edgecolor="white", linewidth=2, zorder=3)
            right = (x[i] - x.min()) > 0.6 * (x.max() - x.min())   # étiquette à gauche du point
            _label(ax, x[i], y[i], f"meilleur : {y[i]:.3f} ({xl} {int(x[i])})", dy=6,
                   dx=-6 if right else 6, ha="right" if right else "left")
        if best == "min":
            ax.invert_yaxis()
        ax.set_title(title); ax.set_xlabel(xl)
        ax.margins(y=0.2)
    axes[1, 0].annotate("baisse forte = le discriminateur\ndomine le générateur",
                        (0.98, 0.75), xycoords="axes fraction", ha="right", fontsize=9, color=INK2)
    fig.suptitle("Courbes d'entraînement (Kaggle, GPU Tesla T4)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "chart_training_curves.png")


def hallucination_rates():
    """Part des zones 64x64 où chaque modèle invente des détails (résultat du notebook 06)."""
    path = TABLES / "hallucinations_summary.csv"
    if not path.exists():
        print("pas encore de", path, ": lance d'abord le notebook 06")
        return None
    df = pd.read_csv(path)
    meth = {"edsr": ("CNN", "#257de0"), "gan": ("GAN", "#f47230"), "diffusion": ("Diffusion", "#00a888")}
    sets = [d for d in DATASETS if d in set(df.dataset)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.26
    for j, (m, (lab, col)) in enumerate(meth.items()):
        for i, d in enumerate(sets):
            r = df[(df.dataset == d) & (df.method == m)]
            if r.empty: continue
            v = r.pct_flagged.iloc[0]
            ax.bar(i + (j - 1) * w, v, width=w - 0.03, color=col, label=lab if i == 0 else None)
            ax.annotate(f"{v:.0f} %", (i + (j - 1) * w, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(sets))); ax.set_xticklabels(sets); ax.grid(axis="x", visible=False)
    ax.set_ylabel("% des zones 64x64")
    ax.legend(frameon=False, loc="upper left", ncols=3)
    ax.set_ylim(bottom=0); ax.margins(y=0.15)
    ax.set_title("Zones où le modèle invente des détails (texture ajoutée ou structure fausse)")
    fig.tight_layout()
    return _save(fig, "chart_hallucinations.png")


def all_charts():
    return [quality_vs_speed(), psnr_vs_lpips(), ddim_steps(), training_curves(), hallucination_rates()]


if __name__ == "__main__":
    all_charts()
