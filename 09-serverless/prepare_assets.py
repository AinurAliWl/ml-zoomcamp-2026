"""Download and verify the frozen 2026 Homework 9 assets."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from urllib import request

ROOT = Path(__file__).resolve().parent
FILES = {
    "model": "hair_classifier_v1.onnx",
    "external_data": "hair_classifier_v1.onnx.data",
    "sample_image": "sample.jpeg",
}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def prepare_assets(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    manifest = json.loads((root / "asset_manifest.json").read_text(encoding="utf-8"))
    verified = {}
    for key, filename in FILES.items():
        path = root / filename
        if not path.exists():
            print(f"Downloading {filename}...", flush=True)
            temporary = root / (filename + ".download")
            with request.urlopen(manifest[key]["url"], timeout=120) as source, temporary.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            if sha256(temporary) != manifest[key]["sha256"]:
                raise ValueError(f"Checksum mismatch for {filename}. Remove the .download file and retry.")
            temporary.replace(path)
        actual = sha256(path)
        if actual != manifest[key]["sha256"]:
            raise ValueError(f"Checksum mismatch for existing {filename}. Move it aside before downloading again.")
        verified[filename] = {"sha256": actual, "size_bytes": path.stat().st_size}
        print(f"Verified {filename}: {actual}")
    return verified

if __name__ == "__main__":
    prepare_assets()

