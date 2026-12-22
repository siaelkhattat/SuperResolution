import hashlib
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def img_hash(p):
    from PIL import Image
    im = Image.open(p).convert("RGB").resize((64, 64))   # robuste au format/taille
    return hashlib.md5(im.tobytes()).hexdigest()


def _images(folder):
    folder = Path(folder)
    assert folder.is_dir(), f"Dossier introuvable : {folder} (lance d'abord data/download.py)"
    imgs = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT]
    assert imgs, f"Aucune image dans {folder} : le test de fuite ne prouverait rien"
    return imgs


def _split(name):
    path = Path(f"data/splits/{name}.txt")
    assert path.exists(), f"{path} introuvable (lance d'abord src/data/split.py)"
    names = path.read_text().split()
    assert names, f"{path} est vide"
    return names


def check(raw_dir="data/raw"):
    raw = Path(raw_dir)
    bench = {img_hash(p) for n in ["Set5", "Set14"] for p in _images(raw / n)}
    splits = {s: _split(s) for s in ["train", "val", "test"]}
    train, val, test = (set(splits[s]) for s in ["train", "val", "test"])
    assert not (train & val or train & test or val & test), "Chevauchement entre splits"
    paths = [raw / "DIV2K_train_HR" / n for s in splits.values() for n in s]
    missing = [p.name for p in paths if not p.exists()]
    assert not missing, f"Images DIV2K absentes : {missing[:5]}..."
    leaks = [p.name for p in paths if img_hash(p) in bench]
    assert not leaks, f"Fuite avec Set5/Set14 : {leaks}"
    print(f"OK : {len(train)}/{len(val)}/{len(test)} images train/val/test, "
          f"{len(bench)} images Set5+Set14, aucun chevauchement, aucune fuite")


if __name__ == "__main__":
    check()
