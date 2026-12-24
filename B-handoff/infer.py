"""One local RGB image to one original-size 0/255 PNG. Never overwrite an existing file."""
import argparse
import importlib
from pathlib import Path

import numpy as np
from PIL import Image

from b_models.contracts import MODEL_IDS, TASK_IDS, validate_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_IDS, required=True)
    p.add_argument("--task", choices=TASK_IDS, required=True)
    p.add_argument("--device", default="cpu")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--faz-root", type=Path, help="Path to OCTA_3M containing ProjectionMaps")
    p.add_argument("--case-id", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        p.error("Choose a new PNG path")
    if args.faz_root is not None:
        if args.task != "octa500_3m_faz" or args.case_id is None:
            p.error("--faz-root requires --task octa500_3m_faz and --case-id")
        from b_models.faz import load_faz_image
        image = load_faz_image(args.faz_root, args.case_id)
    else:
        if args.case_id is not None:
            p.error("--case-id requires --faz-root")
        with Image.open(args.image) as im:
            if im.mode not in {"L", "RGB", "RGBA"}:
                p.error("Use a preprocessed 8-bit grayscale or RGB image")
            if args.task == "octa500_3m_faz" and (im.mode != "RGB" or im.size != (304,304)):
                p.error("FAZ requires a 304x304 OPL_BM, ILM_OPL, FULL stack")
            image = np.array(im.convert("RGB"))
        if args.task == "octa500_3m_faz" and np.all(image == image[:,:,:1]):
            p.error("Repeated grayscale is not a FAZ stack")
    adapter = importlib.import_module(f"models.{args.model}.adapter")
    net = adapter.load_model(task_id=args.task, device=args.device)
    mask = net.predict(image, prompt=None)
    validate_mask(mask, image.shape[:2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        Image.fromarray(mask * 255).save(f, format="PNG")
    print(f"Saved {mask.shape[1]}x{mask.shape[0]} mask, foreground={mask.sum()}")


if __name__ == "__main__":
    main()
