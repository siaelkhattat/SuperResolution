"""Detecte ou tourne le code (Colab, Kaggle ou PC) et choisit les bons dossiers.

Pour imposer un autre dossier de travail, definir la variable d'environnement SR_ROOT.
"""
import os
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DRIVE_MOUNT = Path("/content/drive/MyDrive")


def detect_env():
    """Renvoie "kaggle", "colab" ou "local"."""
    # Sous Windows, "/kaggle/working" devient C:\kaggle\working : un dossier vide suffirait
    # à faire croire qu'on est sur Kaggle. Kaggle et Colab tournent sous Linux.
    linux = os.name != "nt"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or (linux and Path("/kaggle/working").is_dir()):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or (linux and (Path("/content/sample_data").is_dir() or DRIVE_MOUNT.is_dir())):
        return "colab"
    return "local"


def storage_root():
    """Dossier persistant qui contient checkpoints/ (et, sur Colab, data/ et results/)."""
    if os.environ.get("SR_ROOT"):
        return Path(os.environ["SR_ROOT"])
    return {"kaggle": Path("/kaggle/working"),
            "colab": DRIVE_MOUNT / "sr_low_cost",
            "local": REPO_ROOT}[detect_env()]


def ckpt_dir():
    return storage_root() / "checkpoints"


def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path):
    """Lit un fichier YAML et remplace ckpt_dir "auto" par le dossier de la machine.
    init_ckpt peut etre un simple nom de fichier : il est cherche dans ckpt_dir."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("ckpt_dir") == "auto":
        if detect_env() == "colab" and not os.environ.get("SR_ROOT") and not DRIVE_MOUNT.is_dir():
            raise RuntimeError("Google Drive n'est pas monte : lancer mount_drive() d'abord, "
                               "sinon les modeles seraient perdus a la fin de la session.")
        cfg["ckpt_dir"] = str(ckpt_dir())
    if "init_ckpt" in cfg and "/" not in cfg["init_ckpt"]:
        cfg["init_ckpt"] = str(Path(cfg["ckpt_dir"]) / cfg["init_ckpt"])
    return cfg
