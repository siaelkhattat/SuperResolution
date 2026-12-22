# Écarts entre méthodes, intervalles de confiance à 95 %

Généré par `python -m src.eval.stats` (bootstrap apparié, 10 000 tirages, graine 0).
PSNR : un écart positif est en faveur de A. LPIPS : un écart négatif est en faveur de A.
« Pas d'écart net » : l'intervalle contient 0, on ne peut pas départager les deux méthodes.
Set5 ne contient que 5 images : ses intervalles sont peu fiables.
Un seul entraînement par méthode : l'effet du hasard de l'entraînement n'est pas mesuré.

| Comparaison (A - B) | Jeu | Écart PSNR (dB) [IC 95 %] | Écart LPIPS [IC 95 %] | Verdict PSNR | Verdict LPIPS |
|---|---|---|---|---|---|
| CNN - Bicubique | Set5 (n=5) | +2.28 [+1.51 ; +3.03] | -0.134 [-0.181 ; -0.087] | CNN mieux (trop peu d'images) | CNN mieux (trop peu d'images) |
| CNN - Bicubique | Set14 (n=14) | +1.57 [+1.10 ; +2.05] | -0.120 [-0.137 ; -0.103] | CNN mieux | CNN mieux |
| CNN - Bicubique | DIV2K_test_c512 (n=50) | +1.17 [+0.95 ; +1.44] | -0.108 [-0.118 ; -0.098] | CNN mieux | CNN mieux |
| GAN - CNN | Set5 (n=5) | -1.09 [-1.35 ; -0.86] | -0.072 [-0.108 ; -0.036] | CNN mieux (trop peu d'images) | GAN mieux (trop peu d'images) |
| GAN - CNN | Set14 (n=14) | -0.64 [-0.78 ; -0.50] | -0.089 [-0.107 ; -0.071] | CNN mieux | GAN mieux |
| GAN - CNN | DIV2K_test_c512 (n=50) | -0.60 [-0.73 ; -0.49] | -0.099 [-0.109 ; -0.087] | CNN mieux | GAN mieux |
| Diffusion - CNN | Set5 (n=5) | -0.66 [-1.08 ; -0.19] | -0.092 [-0.118 ; -0.061] | CNN mieux (trop peu d'images) | Diffusion mieux (trop peu d'images) |
| Diffusion - CNN | Set14 (n=14) | -0.64 [-0.87 ; -0.39] | -0.129 [-0.166 ; -0.096] | CNN mieux | Diffusion mieux |
| Diffusion - CNN | DIV2K_test_c512 (n=50) | -0.73 [-0.84 ; -0.62] | -0.140 [-0.156 ; -0.123] | CNN mieux | Diffusion mieux |
| Diffusion - GAN | Set5 (n=5) | +0.44 [-0.10 ; +0.97] | -0.020 [-0.041 ; +0.002] | pas d'écart net (trop peu d'images) | pas d'écart net (trop peu d'images) |
| Diffusion - GAN | Set14 (n=14) | -0.00 [-0.33 ; +0.35] | -0.040 [-0.066 ; -0.017] | pas d'écart net | Diffusion mieux |
| Diffusion - GAN | DIV2K_test_c512 (n=50) | -0.13 [-0.30 ; +0.05] | -0.041 [-0.053 ; -0.031] | pas d'écart net | Diffusion mieux |
