"""Install a model trained in Colab into this project.

Usage (from the project root):
    python scripts/install_model.py "C:/Users/you/Downloads/agricare_models.zip" --model resnet18
    python scripts/install_model.py path/to/folder_with_models --model mobilenet_v3_small

It copies <model>/best.pt -> checkpoints/<model>/best.pt, classes.json -> data/splits/classes.json,
checks that the checkpoint loads, and points params.yaml (inference section) at it.
"""
import argparse
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def find(base: Path, rel: str):
    hits = sorted(base.rglob(rel))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="agricare_models.zip downloaded from Colab, or an unzipped folder")
    ap.add_argument("--model", choices=["resnet18", "mobilenet_v3_small", "cnn"], default="resnet18")
    args = ap.parse_args()

    src = Path(args.source)
    if not src.exists():
        sys.exit(f"Not found: {src}")
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = tempfile.mkdtemp()
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = Path(tmp)

    best = find(src, f"{args.model}/best.pt")
    if best is None:
        sys.exit(f"Could not find {args.model}/best.pt inside {args.source}.\n"
                 f"Found: {[str(p.relative_to(src)) for p in src.rglob('*.pt')]}")
    dest = ROOT / "checkpoints" / args.model / "best.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)

    classes = find(src, "classes.json")
    if classes:
        (ROOT / "data" / "splits").mkdir(parents=True, exist_ok=True)
        shutil.copy2(classes, ROOT / "data" / "splits" / "classes.json")

    # check that it loads with the project's own model code
    import torch
    from agricare.models import build_model
    ck = torch.load(dest, map_location="cpu")
    model = build_model(ck["model_name"], len(ck["class_names"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    print(f"OK: {ck['model_name']} | {len(ck['class_names'])} classes | image size {ck['img_size']} | "
          f"val macro-F1 {ck.get('val_macro_f1', float('nan')):.4f}")

    p = ROOT / "params.yaml"
    text = p.read_text(encoding="utf-8")
    text = re.sub(r"(inference:\n\s+model_name:\s*)\S+", rf"\g<1>{args.model}", text)
    text = re.sub(r"(\n\s+checkpoint:\s*)\S+", rf"\g<1>checkpoints/{args.model}/best.pt", text, count=1)
    p.write_text(text, encoding="utf-8")
    print(f"Installed -> {dest.relative_to(ROOT)} ; params.yaml now serves '{args.model}'")
    print("Start the API:  uvicorn backend.app.main:app --reload --host 0.0.0.0")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
