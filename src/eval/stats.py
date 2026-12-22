"""Intervalles de confiance à 95 % (bootstrap sur les images), à partir des CSV per_image_*.

Question posée : l'écart entre deux méthodes est-il net, ou pourrait-il venir du choix des
images de test ? On tire au hasard, avec remise, 10 000 nouveaux jeux d'images de même taille,
on recalcule la moyenne à chaque fois, et on garde les 2,5 % et 97,5 % extrêmes.
Pour comparer deux méthodes, on utilise les écarts image par image (test « apparié »).

Limite : un seul entraînement par méthode (une seule graine). L'intervalle mesure
l'incertitude due aux images de test, pas celle due à l'entraînement.
    python -m src.eval.stats      # écrit results/tables/stats_*.csv et stats_pairs.md
"""
from pathlib import Path
import numpy as np
import pandas as pd

TABLES = Path("results/tables")
METHODS = {"bicubic": "Bicubique", "edsr_lite_100ep": "CNN", "edsr_gan": "GAN",
           "diffusion_ddim10": "Diffusion"}
PAIRS = [("edsr_lite_100ep", "bicubic"), ("edsr_gan", "edsr_lite_100ep"),
         ("diffusion_ddim10", "edsr_lite_100ep"), ("diffusion_ddim10", "edsr_gan")]
METRICS = {"psnr": +1, "ssim": +1, "lpips": -1}      # +1 : plus haut = mieux ; -1 : plus bas = mieux
DATASETS = ["Set5", "Set14", "DIV2K_test_c512"]
N_BOOT, SEED, MIN_N = 10_000, 0, 10


def bootstrap_ci(values, n_boot=N_BOOT, seed=SEED):
    """Moyenne et intervalle de confiance à 95 % de la moyenne (bootstrap percentile)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return v.mean(), lo, hi


def load_per_image():
    frames = [pd.read_csv(TABLES / f"per_image_{m}.csv") for m in METHODS]
    df = pd.concat(frames, ignore_index=True)
    assert not df.duplicated(["method", "dataset", "image"]).any(), "lignes en double"
    return df


def method_table(df):
    rows = []
    for m in METHODS:
        for d in DATASETS:
            s = df[(df.method == m) & (df.dataset == d)]
            for metric in METRICS:
                mean, lo, hi = bootstrap_ci(s[metric])
                rows.append({"method": m, "dataset": d, "metric": metric, "n_images": len(s),
                             "mean": round(mean, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)})
    return pd.DataFrame(rows)


def pair_table(df):
    rows = []
    for a, b in PAIRS:
        for d in DATASETS:
            A = df[(df.method == a) & (df.dataset == d)].set_index("image")
            B = df[(df.method == b) & (df.dataset == d)].set_index("image")
            assert set(A.index) == set(B.index), f"images différentes : {a} / {b} sur {d}"
            B = B.loc[A.index]
            for metric, sign in METRICS.items():
                diff = A[metric] - B[metric]
                mean, lo, hi = bootstrap_ci(diff)
                better = int(((diff * sign) > 0).sum())
                if (sign > 0 and lo > 0) or (sign < 0 and hi < 0):
                    verdict = f"{METHODS[a]} mieux"
                elif (sign > 0 and hi < 0) or (sign < 0 and lo > 0):
                    verdict = f"{METHODS[b]} mieux"
                else:
                    verdict = "pas d'écart net"
                if len(diff) < MIN_N:
                    verdict += " (trop peu d'images)"
                rows.append({"comparison": f"{METHODS[a]} - {METHODS[b]}", "dataset": d, "metric": metric,
                             "n_images": len(diff), "diff_mean": round(mean, 4),
                             "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                             "a_better_on": f"{better}/{len(diff)}", "verdict": verdict})
    return pd.DataFrame(rows)


def to_markdown(pairs):
    """Tableau lisible (PSNR et LPIPS) pour le README et la soutenance."""
    lines = ["| Comparaison (A - B) | Jeu | Écart PSNR (dB) [IC 95 %] | Écart LPIPS [IC 95 %] | Verdict PSNR | Verdict LPIPS |",
             "|---|---|---|---|---|---|"]
    for (comp, d), g in pairs.groupby(["comparison", "dataset"], sort=False):
        p, l = g.set_index("metric").loc["psnr"], g.set_index("metric").loc["lpips"]
        lines.append(f"| {comp} | {d} (n={p.n_images}) "
                     f"| {p.diff_mean:+.2f} [{p.ci95_low:+.2f} ; {p.ci95_high:+.2f}] "
                     f"| {l.diff_mean:+.3f} [{l.ci95_low:+.3f} ; {l.ci95_high:+.3f}] "
                     f"| {p.verdict} | {l.verdict} |")
    return "\n".join(lines) + "\n"


def main():
    df = load_per_image()
    methods, pairs = method_table(df), pair_table(df)
    methods.to_csv(TABLES / "stats_methods_ci.csv", index=False)
    pairs.to_csv(TABLES / "stats_pairs_ci.csv", index=False)
    md = ("# Écarts entre méthodes, intervalles de confiance à 95 %\n\n"
          "Généré par `python -m src.eval.stats` (bootstrap apparié, 10 000 tirages, graine 0).\n"
          "PSNR : un écart positif est en faveur de A. LPIPS : un écart négatif est en faveur de A.\n"
          "« Pas d'écart net » : l'intervalle contient 0, on ne peut pas départager les deux méthodes.\n"
          "Set5 ne contient que 5 images : ses intervalles sont peu fiables.\n"
          "Un seul entraînement par méthode : l'effet du hasard de l'entraînement n'est pas mesuré.\n\n"
          + to_markdown(pairs))
    (TABLES / "stats_pairs.md").write_text(md, encoding="utf-8")
    print(md)
    return methods, pairs


if __name__ == "__main__":
    main()
