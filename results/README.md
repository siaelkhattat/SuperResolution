# Contenu de `results/`

Tous ces fichiers viennent de la même exécution Kaggle du 16 au 17 décembre 2026 (GPU Tesla T4),
conservée avec ses sorties dans `notebooks/runs/kaggle_run_2026-12-17.ipynb`.

## Jeux de test

| Nom | Contenu |
|---|---|
| `Set5`, `Set14` | 5 et 14 images entières |
| `DIV2K_test_c512` | carré central 512×512 des 50 images de test de DIV2K |

**Pourquoi recadrer DIV2K ?** La diffusion est trop lente et trop gourmande en mémoire sur les images entières.
Pour rester équitable, le même recadrage est appliqué aux quatre méthodes.

**Attention :** les premières versions du projet utilisaient les images entières (`DIV2K_test`).
Ces scores ne sont pas comparables à ceux de `DIV2K_test_c512` : pour le même bicubique,
le PSNR passe de 28,45 dB (entières) à 27,01 dB (recadrées).

## Tableaux (`tables/`)

| Fichier | Contenu |
|---|---|
| `per_image_<méthode>.csv` | scores de chaque image, sur les trois jeux |
| `summary_all.csv` | moyennes des quatre méthodes, reconstruit par `update_summary()` |
| `per_image_diffusion_steps.csv` | diffusion avec 5, 10, 20 et 50 étapes DDIM (Set5 et Set14) |
| `speed_*.csv` | temps par image, mémoire GPU et nombre de paramètres |
| `train_log_*.csv` | suivi des entraînements |
| `stats_methods_ci.csv` | moyenne de chaque méthode avec intervalle de confiance à 95 % |
| `stats_pairs_ci.csv`, `stats_pairs.md` | écarts entre méthodes avec intervalle de confiance et verdict (`python -m src.eval.stats`) |

PSNR et SSIM : plus haut = mieux. LPIPS : plus bas = mieux.

**Mesures de vitesse :** les lignes `cuda` ont été mesurées sur un GPU Tesla T4 de Kaggle, les lignes `cpu`
sur le processeur de la même machine Kaggle. Le tableau actuel n'a pas les colonnes `hardware` et `torch` :
elles seront remplies automatiquement au prochain lancement. Si on relance une mesure, la ligne
(méthode, appareil, taille) est remplacée au lieu d'être ajoutée une deuxième fois.

## Figures (`figures/`)

`zoom_<jeu>_<image>_<N>methods.png` : image entière et zoom pour N méthodes, puis la vérité terrain.
`bicubic_zoom_example.png` : image basse résolution, bicubique et vérité terrain.

`chart_*.png` : graphiques tracés uniquement à partir des tableaux ci-dessus, avec
`python -m src.eval.plots` (pas besoin de données, de modèles ni de GPU) :

| Fichier | Ce qu'il montre |
|---|---|
| `chart_quality_vs_speed.png` | PSNR et LPIPS en fonction du temps de calcul GPU (DIV2K_test_c512) |
| `chart_psnr_vs_lpips.png` | compromis fidélité / réalisme perçu, sur les trois jeux de test |
| `chart_ddim_steps.png` | diffusion avec 5, 10, 20 et 50 étapes (Set5, Set14) |
| `chart_training_curves.png` | courbes de validation des trois entraînements et perte du discriminateur |
| `chart_hallucinations.png` | part des zones où chaque modèle invente des détails (après le notebook 06) |

## Détails inventés (`hallucinations/`, notebook 06)

Produits par `notebooks/06_hallucinations.ipynb` avec les modèles déjà entraînés (aucun entraînement).
Absents tant que ce notebook n'a pas tourné sur Kaggle.

| Fichier | Contenu |
|---|---|
| `hallucinations/tiles.csv.gz` | mesures de chaque zone 64×64, pour chaque modèle |
| `tables/hallucinations_summary.csv` | part des zones « texture ajoutée » ou « structure fausse », par jeu et par modèle |
| `hallucinations/card_<modèle>_<i>.png` | les 3 zones les plus suspectes pour le GAN et pour la diffusion |
| `figures/zoom_halluc_<k>_<jeu>_<image>.png` | zooms là où GAN et diffusion inventent le plus (zones choisies par le calcul) |
