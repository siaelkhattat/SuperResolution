"""Télécharge DIV2K (train HR) et Set5/Set14. Rien de lourd n'est versionné."""
import zipfile, tarfile, shutil, argparse, urllib.request
from pathlib import Path
import yaml

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
N_DIV2K = 800          # DIV2K_train_HR contient 800 images


def _zip_ok(path):
    """False si le zip est tronqué (téléchargement interrompu) ou corrompu."""
    try:
        with zipfile.ZipFile(path) as z:
            return sum(n.endswith(".png") for n in z.namelist()) >= N_DIV2K
    except zipfile.BadZipFile:
        return False


def download_div2k(cfg):
    raw = Path(cfg["raw_dir"]); raw.mkdir(parents=True, exist_ok=True)
    out = raw / "DIV2K_train_HR"
    if out.exists() and len(list(out.glob("*.png"))) >= N_DIV2K:
        print("DIV2K déjà prêt :", len(list(out.glob("*.png"))), "images")
        return
    zip_path = raw / "DIV2K_train_HR.zip"
    if zip_path.exists() and not _zip_ok(zip_path):
        print("Zip DIV2K incomplet ou corrompu : nouveau téléchargement")
        zip_path.unlink()
    if not zip_path.exists():
        print("Téléchargement DIV2K (~3.5 Go)...")
        part = zip_path.with_suffix(".zip.part")      # renommé seulement s'il est complet
        urllib.request.urlretrieve(cfg["div2k_url"], part)
        if not _zip_ok(part):
            part.unlink()
            raise RuntimeError("Téléchargement DIV2K incomplet : relance la cellule")
        part.replace(zip_path)
    with zipfile.ZipFile(zip_path) as z:            # ré-extrait aussi une extraction interrompue
        z.extractall(raw)
    print("DIV2K prêt :", len(list(out.glob("*.png"))), "images")


def _safe_extract(tf, dst):
    # Python >= 3.12 (et 3.8.17+, 3.9.17+...) : le filtre "data" bloque les chemins dangereux
    # et évite l'avertissement de dépréciation. Sinon : extraction classique.
    if hasattr(tarfile, "data_filter"):
        tf.extractall(dst, filter="data")
    else:
        tf.extractall(dst)


def download_benchmarks(cfg):
    from huggingface_hub import hf_hub_download
    raw = Path(cfg["raw_dir"])
    for name in ["Set5", "Set14"]:
        dst = raw / name
        if dst.exists() and any(p.suffix.lower() in IMG_EXT for p in dst.iterdir()):
            continue
        dst.mkdir(parents=True, exist_ok=True)
        archive = hf_hub_download(repo_id=f"eugenesiow/{name}", repo_type="dataset",
                                  filename=f"data/{name}_HR.tar.gz")
        tmp = raw / f"_{name}_extract"
        with tarfile.open(archive, "r:gz") as tf:
            _safe_extract(tf, tmp)
        for f in tmp.rglob("*"):
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                shutil.copy(f, dst / f.name)
        shutil.rmtree(tmp)
        n = len([p for p in dst.iterdir() if p.suffix.lower() in IMG_EXT])
        if n == 0:
            raise RuntimeError(f"{name} : aucune image trouvée dans l'archive")
        print(name, ":", n, "HR images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    download_div2k(cfg); download_benchmarks(cfg)
