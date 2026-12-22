# Super-résolution ×4 à petit budget : bicubique, CNN, GAN et diffusion

Ce projet agrandit une image 4 fois (par exemple 128×128 → 512×512) et compare quatre méthodes,
de la plus simple à la plus récente. Il cherche aussi le coût de chacune en temps de calcul.
Tout a été entraîné et évalué sur **un GPU gratuit de Kaggle (Tesla T4)**, en environ 3 heures au total.

| Méthode | Idée | Paramètres |
|---|---|---|
| **Bicubique** | interpolation classique, sans apprentissage (référence) | 0 |
| **CNN (EDSR-lite)** | réseau convolutif entraîné à coller au pixel près (perte L1) | 0,93 M |
| **GAN** | le même CNN, réentraîné avec un discriminateur et une perte perceptuelle (VGG19) pour des images plus nettes | 0,93 M (+ 1,75 M pour le discriminateur, inutile à l'usage) |
| **Diffusion** | U-Net qui part du bruit et reconstruit les détails manquants en 10 étapes (DDIM) | 5,87 M |

## Résultats principaux

Jeu `DIV2K_test_c512` : carré central 512×512 des 50 images de test (voir [Protocole](#protocole)).
PSNR et SSIM : plus haut = mieux (fidélité au pixel). LPIPS : plus bas = mieux (ressemblance perçue).

| Méthode | PSNR (dB) | SSIM | LPIPS | Temps GPU, entrée 256×256 |
|---|---|---|---|---|
| Bicubique | 27,01 | 0,737 | 0,465 | 1,9 ms |
| CNN (EDSR-lite) | **28,17** | **0,783** | 0,357 | 110 ms |
| GAN | 27,57 | 0,767 | 0,259 | 110 ms |
| Diffusion (10 étapes) | 27,44 | 0,758 | **0,217** | 10 400 ms |

<details>
<summary>Set5 et Set14 (images entières)</summary>

| Méthode | Set5 PSNR | Set5 SSIM | Set5 LPIPS | Set14 PSNR | Set14 SSIM | Set14 LPIPS |
|---|---|---|---|---|---|---|
| Bicubique | 28,63 | 0,827 | 0,342 | 26,22 | 0,726 | 0,443 |
| CNN (EDSR-lite) | **30,91** | **0,885** | 0,208 | **27,79** | **0,780** | 0,323 |
| GAN | 29,82 | 0,861 | 0,136 | 27,15 | 0,763 | 0,234 |
| Diffusion (10 étapes) | 30,25 | 0,873 | **0,116** | 27,14 | 0,752 | **0,194** |

</details>

**Ce qu'il faut retenir**
1. **Aucune méthode ne gagne sur tout.** Le CNN est le plus fidèle (meilleur PSNR). La diffusion
   donne les images les plus réalistes (meilleur LPIPS), suivie du GAN.
2. **Le réalisme coûte cher.** La diffusion est environ **95 fois plus lente** que le CNN ou le GAN,
   pour un gain de LPIPS de 0,04 par rapport au GAN.
3. **Les écarts sont nets, sauf diffusion contre GAN en PSNR.** Sur DIV2K, la diffusion bat nettement
   le GAN en LPIPS (−0,041, intervalle à 95 % [−0,053 ; −0,031]), mais on ne peut pas les départager
   en PSNR (−0,13 dB, [−0,30 ; +0,05]). Détail : [results/tables/stats_pairs.md](results/tables/stats_pairs.md).

![Qualité contre vitesse](results/figures/chart_quality_vs_speed.png)
![PSNR contre LPIPS](results/figures/chart_psnr_vs_lpips.png)

Exemple visuel (zoom sur une image de test, les quatre méthodes et la vérité) :

![Zoom DIV2K](results/figures/zoom_div2k_0_4methods.png)

### Nombre d'étapes de la diffusion

Plus d'étapes donne une image plus réaliste, mais moins fidèle et plus lente :

| Étapes DDIM | 5 | 10 | 20 | 50 |
|---|---|---|---|---|
| Set14 PSNR (dB) | 27,63 | 27,14 | 26,80 | 26,52 |
| Set14 LPIPS | 0,231 | 0,194 | 0,180 | 0,169 |

![Étapes DDIM](results/figures/chart_ddim_steps.png)

### Vitesse et coût

Temps médian pour une image, GPU Tesla T4 (Kaggle) et processeur de la même machine :

| Méthode | GPU, entrée 64×64 | GPU, entrée 256×256 | Mémoire GPU (256×256) | CPU, entrée 64×64 |
|---|---|---|---|---|
| Bicubique | 0,16 ms | 1,9 ms | 52 Mo | 1,7 ms |
| CNN (EDSR-lite) | 6,8 ms | 110 ms | 556 Mo | 98 ms |
| GAN | 7,0 ms | 110 ms | 552 Mo | 94 ms |
| Diffusion (10 étapes) | 669 ms | 10 402 ms | 1 304 Mo | 5 933 ms |

Durée des entraînements sur Kaggle : CNN 17 min (100 époques), GAN 54 min (60 époques),
diffusion 93 min (20 000 itérations).

![Courbes d'entraînement](results/figures/chart_training_curves.png)

## Protocole

- **Données d'entraînement** : 400 images tirées des 800 images HR de DIV2K (graine 42),
  réparties en 300 pour l'entraînement, 50 pour la validation et 50 pour le test
  (listes dans [data/splits/](data/splits/)). Les images ne sont pas versionnées : elles sont téléchargées.
- **Images basse résolution** : image HR réduite 4 fois en bicubique (bibliothèque PIL).
- **Jeux de test** : Set5 et Set14 (images entières), et `DIV2K_test_c512`.
  [`check_leakage`](src/data/check_leakage.py) vérifie qu'aucune image de test n'apparaît dans
  l'entraînement, y compris Set5 et Set14.
- **Pourquoi `DIV2K_test_c512` ?** La diffusion est trop lente et trop gourmande en mémoire sur
  les images entières de DIV2K (environ 2040×1400). On garde donc le carré central 512×512, le même
  pour les quatre méthodes. Ces scores ne sont pas comparables à ceux des images entières : pour le
  même bicubique, 27,01 dB recadré contre 28,45 dB entier.
- **Mesures** : PSNR et SSIM sur la luminance (canal Y), 4 pixels retirés au bord ;
  LPIPS (réseau AlexNet) sur l'image couleur.
- **Choix du modèle gardé** : le CNN au meilleur PSNR de validation, le GAN et la diffusion au
  meilleur LPIPS de validation.
- **Matériel** : Kaggle, 2 GPU Tesla T4 disponibles, mais le code n'en utilise qu'un. PyTorch.
- **Statistiques** : intervalles de confiance à 95 % par bootstrap apparié sur les images de test
  (10 000 tirages), avec [`src/eval/stats.py`](src/eval/stats.py).

### Comparaison avec les articles

Les chiffres ne sont **pas directement comparables** à ceux des articles (EDSR, ESRGAN, SR3...) :
- modèles beaucoup plus petits et entraînés bien moins longtemps (300 images, une à deux heures) ;
- réduction bicubique de PIL et non de MATLAB, qui donne des valeurs légèrement différentes ;
- SSIM calculé avec une fenêtre uniforme (scikit-image par défaut), pas la fenêtre gaussienne habituelle ;
- DIV2K recadré au centre en 512×512.

Le but est de **comparer les quatre méthodes entre elles**, dans les mêmes conditions et avec le même petit budget.

## Limites

- **Un seul entraînement par méthode (une seule graine).** Les intervalles de confiance mesurent
  l'incertitude due au choix des images de test, pas celle due au hasard de l'entraînement.
  À titre d'indication, deux exécutions du GAN ont donné des LPIPS qui diffèrent de 0,008 à 0,012.
- **Le GAN n'est pas bien équilibré.** Son meilleur LPIPS de validation est atteint dès l'**époque 10**
  sur 60, et les époques suivantes ne font pas mieux (écarts inférieurs à 0,01). La perte du
  discriminateur tombe de 0,66 à environ 0,18 : il **domine** le générateur, qui progresse peu.
  Un réglage plus fin (poids des pertes, taux d'apprentissage) donnerait sans doute un meilleur GAN ;
  il n'a pas été fait faute de budget GPU.
- **Validation différente selon les méthodes** : 50 images entières pour le CNN et le GAN,
  8 carrés de 256×256 pour la diffusion (pour gagner du temps).
- **DIV2K recadré** : le carré central ne représente pas toujours toute l'image.
- **Vitesse** : les temps dépendent de la machine et de la session. L'exécution précédente du dépôt
  (branche `main`) avait mesuré 49,5 ms pour le CNN au lieu de 110 ms (entrée 256×256) ; seules les
  comparaisons faites dans une même exécution sont fiables.
- **Détails inventés** : le notebook 06 repère les zones où les modèles inventent des détails
  avec des règles simples (seuils), à vérifier à l'œil sur les cartes produites.

## Organisation du dépôt

```
configs/        réglages des données et des trois entraînements
data/           download.py (téléchargement) et splits/ (listes d'images)
notebooks/      01 données · 02 bicubique · 03 CNN · 04 GAN · 05 diffusion · 06 détails inventés
                SuperResolution_kaggle.ipynb : tout le projet en un seul notebook pour Kaggle
                runs/ : l'exécution Kaggle d'origine, avec ses sorties
results/        tables/ (CSV des scores), figures/ (zooms et graphiques) ; voir results/README.md
src/            data/ (jeux, découpage, test de fuite) · models/ · train/ · eval/ (mesures, figures,
                graphiques, statistiques) · utils/ (chemins automatiques Colab, Kaggle ou PC)
tests/          petits tests rapides sur CPU
app/            application SuperRes Studio : serveur FastAPI (backend/) et interface (frontend/)
```

Les modèles entraînés (`.pth`) et les images ne sont pas dans le dépôt.

## Relancer le projet

Le code choisit tout seul ses dossiers selon l'endroit où il tourne : Colab, Kaggle ou PC
([src/utils/env.py](src/utils/env.py)).

- **Kaggle (recommandé)** : importer `notebooks/SuperResolution_kaggle.ipynb`, activer
  *GPU T4* et *Internet*, puis *Save & Run All* (environ 3 h). Si des `.pth` déjà entraînés sont
  ajoutés en *Input*, les entraînements correspondants sont sautés.
- **Colab** : notebooks 01 à 06 dans l'ordre (Google Drive sert à garder les modèles et les résultats).
- **PC, sans GPU** : pas d'entraînement, mais les graphiques et les statistiques se refont à
  partir des CSV, en quelques secondes :

```
pip install -r requirements.txt
python -m src.eval.plots      # graphiques  -> results/figures/chart_*.png
python -m src.eval.stats      # statistiques -> results/tables/stats_*
python -m unittest discover -s tests -v   # 16 petits tests, sans données ni GPU (~10 s)
```

## Application SuperRes Studio

Le dossier [`app/`](app/) contient une vraie application, qui tourne sur votre PC dans sa propre fenêtre :
- un **serveur** ([FastAPI](https://fastapi.tiangolo.com/)) qui charge les modèles entraînés (`.pth`) avec PyTorch
  et agrandit les images envoyées ;
- une **interface** (HTML, CSS et JavaScript, sans bibliothèque) avec huit écrans :
  - **Accueil** : présentation, état des modèles et des images ;
  - **Studio** : déposer une image, choisir la méthode, puis comparer avant / après avec un curseur
    et une loupe, et télécharger le résultat. Le mode « Tester la qualité » réduit l'image puis
    l'agrandit pour noter le résultat (PSNR, SSIM). Pour la diffusion : nombre d'étapes, graine, et
    une carte d'incertitude qui montre où le modèle invente des détails ;
  - **Comparer** : toutes les méthodes sur la même image, avec un classement ;
  - **Bibliothèque** : les images de test Set5 et Set14 (téléchargées en un clic, quelques Mo, dans
    `data/raw/`), avec pour chacune les scores mesurés sur Kaggle ; un clic la teste dans l'application ;
  - **Analyses** : tableau de bord interactif des résultats (fidélité / réalisme, temps de calcul,
    comparaison image par image avec bootstrap, étapes de la diffusion, entraînement, zooms) ;
  - **Modèles**, **Historique** et **À propos**.

```
python -m pip install -r requirements.txt -r requirements-demo.txt
python -m app                 # ouvre la fenêtre SuperRes Studio ; la fermer arrête le serveur
python -m app --raccourci     # une fois : crée l'icône « SuperRes Studio » sur le bureau (Windows)
```

La fenêtre utilise Edge ou Chrome en mode application (déjà présents sur Windows) ; sinon l'application
s'ouvre dans le navigateur. `--navigateur` force l'ouverture dans un onglet.

Les `.pth` sont lus dans `checkpoints/` (`edsr_lite_best.pth`, `edsr_gan_best.pth`, `diffusion_best.pth`,
à télécharger depuis l'onglet *Output* du notebook Kaggle). Une méthode dont le fichier manque est
signalée « indisponible » ; le bicubique et les Analyses marchent toujours. Sur un PC sans GPU, la taille
d'entrée est limitée (diffusion : 96 px de côté) pour garder un temps de quelques secondes. Vérification :
le bicubique refait dans l'application sur une image de Set5 redonne exactement le score de Kaggle.
La documentation de l'API est dans la fenêtre, bouton « API ».
