"""Download and verify the fixed 2026 homework archive."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def prepare_data(root: Path = ROOT) -> Path:
    root = Path(root).resolve()
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    archive = root / "data.zip"
    if not archive.exists():
        temporary = root / "data.zip.download"
        print("Downloading the fixed dataset archive...")
        request = urllib.request.Request(manifest["url"], headers={"User-Agent": "mlzoomcamp-hw08"})
        with urllib.request.urlopen(request, timeout=120) as source, temporary.open("wb") as target:
            while block := source.read(1024 * 1024):
                target.write(block)
        if sha256(temporary) != manifest["sha256"]:
            raise ValueError("Dataset checksum mismatch. Remove data.zip.download and try again.")
        temporary.replace(archive)

    actual = sha256(archive)
    if actual != manifest["sha256"]:
        raise ValueError("data.zip checksum mismatch. Move or remove that archive before downloading again.")

    data_dir = root / "data"
    if not (data_dir / "train").is_dir() or not (data_dir / "test").is_dir():
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                if not (root / member.filename).resolve().is_relative_to(root):
                    raise ValueError("Unsafe archive path")
            zipped.extractall(root)

    for split in ("train", "test"):
        for label in ("curly", "straight"):
            directory = data_dir / split / label
            actual_count = sum(
                path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                for path in directory.rglob("*")
            )
            expected = manifest["classes"][label][split]
            if actual_count != expected:
                raise ValueError(f"{split}/{label}: expected {expected} supported images, found {actual_count}")
    print(f"Dataset SHA-256 verified: {actual}")
    print("ImageFolder counts: train=800, evaluation=201; the provenance GIF is excluded.")
    return data_dir

if __name__ == "__main__":
    prepare_data()

