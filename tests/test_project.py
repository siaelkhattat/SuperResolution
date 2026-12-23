"""Petits tests sur CPU, sans données, sans GPU et sans modèles entraînés (moins d'une minute).
Lancer depuis la racine du dépôt :   python -m unittest discover -s tests -v
"""
import ast, importlib.util, io, json, os, shutil, sys, tempfile, time, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch
from PIL import Image


class TestModels(unittest.TestCase):
    def test_sortie_4_fois_plus_grande(self):
        from src.models.bicubic import Bicubic
        from src.models.edsr_lite import EDSRLite
        x = torch.rand(1, 3, 12, 16)
        for model in (Bicubic(4), EDSRLite(n_blocks=1, channels=8)):
            with torch.no_grad():
                self.assertEqual(tuple(model.eval()(x).shape), (1, 3, 48, 64))

    def test_diffusion_reproductible_avec_la_meme_graine(self):
        from src.models.diffusion import DiffusionSR
        torch.manual_seed(0)
        d = DiffusionSR(base=8, steps=2).eval()
        x = torch.rand(1, 3, 8, 8)
        with torch.no_grad():
            a, b = d(x), d(x)
            d.seed = 1
            c = d(x)
        self.assertEqual(tuple(a.shape), (1, 3, 32, 32))
        self.assertTrue(torch.equal(a, b))          # même graine -> même image
        self.assertFalse(torch.equal(a, c))         # autre graine -> autre image


class TestMetrics(unittest.TestCase):
    def test_images_identiques(self):
        from src.eval.metrics import psnr, ssim
        img = np.random.default_rng(0).random((40, 40, 3))
        self.assertEqual(psnr(img, img), 100.0)
        self.assertAlmostEqual(ssim(img, img), 1.0, places=6)

    def test_psnr_baisse_avec_le_bruit(self):
        from src.eval.metrics import psnr
        rng = np.random.default_rng(0)
        img = rng.random((40, 40, 3))
        faible = np.clip(img + 0.01 * rng.standard_normal(img.shape), 0, 1)
        fort = np.clip(img + 0.1 * rng.standard_normal(img.shape), 0, 1)
        self.assertGreater(psnr(faible, img), psnr(fort, img))


class TestEnv(unittest.TestCase):
    def test_configs_se_chargent(self):
        from src.utils.env import load_config
        for name in ("cnn", "gan", "diffusion"):
            cfg = load_config(f"configs/{name}.yaml")
            self.assertNotEqual(str(cfg["ckpt_dir"]), "auto")      # dossier réel choisi


class TestLeakage(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(ROOT)
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _img(path, seed):
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.random.default_rng(seed).integers(0, 255, (80, 80, 3), dtype=np.uint8)
        Image.fromarray(arr).save(path)

    def test_dossiers_vides_refuses_puis_fuite_detectee(self):
        from src.data.check_leakage import check
        raw = Path("data/raw")
        for i in range(3):
            self._img(raw / "DIV2K_train_HR" / f"{i}.png", i)
        Path("data/splits").mkdir(parents=True)
        for split, i in (("train", 0), ("val", 1), ("test", 2)):
            Path(f"data/splits/{split}.txt").write_text(f"{i}.png")
        (raw / "Set5").mkdir(); (raw / "Set14").mkdir()
        with self.assertRaises(AssertionError):            # avant : affichait « OK »
            check(str(raw))
        self._img(raw / "Set5" / "a.png", 10); self._img(raw / "Set14" / "b.png", 11)
        check(str(raw))                                     # cas propre
        self._img(raw / "Set14" / "copie.png", 2)           # image de test copiée dans Set14
        with self.assertRaises(AssertionError):
            check(str(raw))


class TestSpeed(unittest.TestCase):
    def test_relancer_ne_cree_pas_de_doublons(self):
        from src.eval.benchmark_speed import save_speed
        path = Path(tempfile.mkdtemp()) / "speed.csv"
        row = lambda ms: pd.DataFrame([{"method": "m", "device": "cpu", "lr_size": "8x8", "ms_median": ms}])
        save_speed(row(1.0), path)
        save_speed([row(2.0)], path)
        df = pd.read_csv(path)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.ms_median.iloc[0], 2.0)        # la nouvelle mesure remplace l'ancienne


class TestStats(unittest.TestCase):
    def test_intervalle_de_confiance(self):
        from src.eval.stats import bootstrap_ci
        mean, lo, hi = bootstrap_ci([2.0] * 10)
        self.assertEqual((mean, lo, hi), (2.0, 2.0, 2.0))
        mean, lo, hi = bootstrap_ci(np.random.default_rng(0).normal(1.0, 0.1, 50))
        self.assertTrue(lo < mean < hi and lo > 0)


class TestResults(unittest.TestCase):
    """Les tableaux versionnés doivent rester cohérents entre eux."""

    def test_resume_identique_aux_scores_par_image(self):
        from src.eval.evaluate import update_summary
        tmp = Path(tempfile.mkdtemp())
        for f in Path("results/tables").glob("per_image_*.csv"):
            shutil.copy(f, tmp)
        rebuilt = update_summary(tmp).set_index(["method", "dataset"])
        saved = pd.read_csv("results/tables/summary_all.csv").set_index(["method", "dataset"])
        self.assertEqual(len(saved), 12)
        diff = (rebuilt.loc[saved.index, ["psnr", "ssim", "lpips"]] - saved[["psnr", "ssim", "lpips"]]).abs()
        self.assertLess(diff.max().max(), 1e-4)

    def test_pas_de_doublons_dans_la_vitesse(self):
        df = pd.read_csv("results/tables/speed_all.csv")
        self.assertFalse(df.duplicated(["method", "device", "lr_size"]).any())


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
                     "application non installée : python -m pip install -r requirements-demo.txt")
class TestApp(unittest.TestCase):
    """Application SuperRes Studio : l'API répond, valide les envois et agrandit vraiment les images."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.old_root = os.environ.get("SR_ROOT")
        os.environ["SR_ROOT"] = cls.tmp                   # dossier vide : aucun modèle entraîné
        from fastapi.testclient import TestClient
        from app.backend.server import app
        cls.c = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        if cls.old_root is None:
            os.environ.pop("SR_ROOT", None)
        else:
            os.environ["SR_ROOT"] = cls.old_root
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def send(self, engines, mode="upscale", size=(40, 28), data=None):
        buf = io.BytesIO()
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(buf, "PNG")
        return self.c.post("/api/jobs", files={"file": ("x.png", data or buf.getvalue(), "image/png")},
                           data={"engines": engines, "mode": mode, "steps": "2"})

    def wait(self, jid):
        for _ in range(400):
            job = self.c.get(f"/api/jobs/{jid}").json()
            if job["state"] in ("done", "error"):
                return job
            time.sleep(0.05)
        self.fail("travail trop long")

    def test_bibliotheque(self):
        lib = self.c.get("/api/library").json()
        self.assertEqual([s["name"] for s in lib["sets"]], ["Set5", "Set14"])
        self.assertFalse(any(s["downloaded"] for s in lib["sets"]))             # dossier vide
        d = Path(self.tmp) / "data" / "raw" / "Set5"; d.mkdir(parents=True)
        Image.new("RGB", (64, 48), (200, 80, 40)).save(d / "baby.png")
        s5 = self.c.get("/api/library").json()["sets"][0]
        self.assertTrue(s5["downloaded"])
        self.assertEqual(s5["images"][0]["size"], [64, 48])
        self.assertIn("cnn", s5["images"][0]["kaggle"])                          # scores Kaggle de baby.png
        r = self.c.get("/api/library/Set5/baby.png?thumb=true")
        self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(Image.open(io.BytesIO(self.c.get("/api/library/Set5/baby.png").content)).size, (64, 48))
        self.assertEqual(self.c.get("/api/library/Set5/absente.png").status_code, 404)
        self.assertEqual(self.c.get("/api/library/Autre/baby.png").status_code, 404)

    def test_pages_et_resultats(self):
        self.assertEqual(self.c.get("/").status_code, 200)
        self.assertEqual(self.c.get("/analyses").status_code, 200)          # page unique
        self.assertEqual(self.c.get("/api/inconnu").status_code, 404)
        r = self.c.get("/api/results").json()
        self.assertEqual(len(r["per_image"]), 4 * (5 + 14 + 50))
        summary = pd.read_csv("results/tables/summary_all.csv")
        got = {(s["method"], s["dataset"]): s["psnr"] for s in r["summary"]}
        for s in summary.itertuples():
            self.assertAlmostEqual(got[(s.method, s.dataset)], s.psnr, places=4)
        for f in r["figures"]:
            self.assertEqual(self.c.get(f"/api/figures/figures/{f}").status_code, 200, f)

    def test_envois_refuses(self):
        self.assertEqual(self.send("gan").status_code, 409)                  # .pth absent
        self.assertEqual(self.send("inconnu").status_code, 400)
        self.assertEqual(self.send("bicubic", data=b"pas une image").status_code, 400)

    def test_agrandissement_et_test(self):
        job = self.wait(self.send("bicubic").json()["id"])
        self.assertEqual(job["state"], "done", job["message"])
        out = Image.open(io.BytesIO(self.c.get(f"/api/jobs/{job['id']}/bicubic.png").content))
        self.assertEqual(out.size, (160, 112))
        job = self.wait(self.send("bicubic", mode="test").json()["id"])
        self.assertIn("psnr", job["results"][0]["metrics"])
        self.assertTrue(any("trop petite" in n for n in job["notes"]))      # 40×28 -> 10×7 px : avertissement
        self.assertIn("hr", job["images"])

    def test_zone_de_test_sans_gpu(self):
        from app.backend import inference as inf
        big = Image.fromarray(np.random.default_rng(1).integers(0, 255, (800, 1000, 3), dtype=np.uint8))
        lr, hr, z = inf.make_test_pair(big, 96, crop=True)               # limite de la diffusion sur CPU
        self.assertEqual((hr.size, lr.size), ((384, 384), (96, 96)))
        self.assertEqual((z["x"], z["y"], z["w"], z["h"], z["full"]), (308, 208, 384, 384, False))
        self.assertEqual(hr.tobytes(), big.crop((308, 208, 692, 592)).tobytes())   # pleine résolution, pas réduite
        lr, hr, z = inf.make_test_pair(big.crop((0, 0, 202, 150)), 96, crop=True)  # plus petite que la zone
        self.assertEqual((hr.size, lr.size, z["full"]), ((200, 148), (50, 37), True))
        lr, hr, z = inf.make_test_pair(big, 96, crop=False)              # GPU : comportement d'origine
        self.assertEqual((hr.size, z), ((384, 304), None))
        old = dict(inf.MAX_SIDE)
        inf.MAX_SIDE["bicubic"] = 16                                      # limite forcée : zone de 64 px
        try:
            job = self.wait(self.send("bicubic", mode="test", size=(100, 80)).json()["id"])
            self.assertEqual(job["state"], "done", job["message"])
            if inf.DEVICE != "cuda":
                self.assertEqual(job["zone"], {"x": 18, "y": 8, "w": 64, "h": 64, "image": [100, 80], "full": False})
                self.assertEqual(job["input"]["lr"], [16, 16])
                self.assertIn("zone testée", job["notes"][0])
            self.assertIn("psnr", job["results"][0]["metrics"])
            job = self.wait(self.send("bicubic", size=(100, 80)).json()["id"])   # Agrandir : inchangé
            self.assertEqual((job["zone"], job["input"]["lr"]), (None, [16, 13]))
        finally:
            inf.MAX_SIDE.clear(); inf.MAX_SIDE.update(old)

    def test_diffusion_de_l_application_identique_au_modele(self):
        from app.backend.inference import diffusion_sample
        from src.models.diffusion import DiffusionSR
        torch.manual_seed(0)
        d = DiffusionSR(base=8, steps=3).eval()
        lr = torch.rand(1, 3, 8, 8)
        d.seed = 5
        with torch.no_grad():
            ref, got = d(lr), diffusion_sample(d, lr, steps=3, seed=5)
        self.assertLess((got - ref).abs().max().item(), 1e-5)


class TestNotebooks(unittest.TestCase):
    def test_notebooks_valides(self):
        for nb_path in sorted(Path("notebooks").rglob("*.ipynb")):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                # les lignes « !commande » et « %magie » ne sont pas du Python
                lines = [l if not l.lstrip().startswith(("!", "%")) else l[:len(l) - len(l.lstrip())] + "pass"
                         for l in "".join(cell["source"]).splitlines()]
                with self.subTest(notebook=nb_path.name, cellule=i):
                    ast.parse("\n".join(lines))


if __name__ == "__main__":
    unittest.main()
