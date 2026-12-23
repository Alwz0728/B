"""Run one image through every adapter. Optional --data-root contains task_id/images."""
import argparse
import gc
import importlib
import io
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from verify import ROOT, read_csv, check
from b_models.contracts import validate_mask


def run(device, data_root, model):
    count = 0
    for r in read_csv("versions.csv"):
        mid, tid = r["model_id"], r["task_id"]
        if model and model != mid:
            continue
        target = None
        if data_root:
            sample = next(x for x in read_csv(f"splits/{tid}/splits.csv")
                          if x["split"] == "test" and x["has_foreground"] == "1")
            with Image.open(data_root / tid / sample["image_path"]) as im:
                image = np.array(im.convert("RGB"))
            with zipfile.ZipFile(ROOT / r["predictions"]) as archive:
                raw = archive.read(sample["sample_id"] + ".png")
            with Image.open(io.BytesIO(raw)) as im:
                target = np.array(im) != 0
        else:
            image = np.random.default_rng(42).integers(0, 256, (229, 287, 3), dtype=np.uint8)
        before = image.copy()
        adapter = importlib.import_module(f"models.{mid}.adapter")
        net = adapter.load_model(task_id=tid, device=device)
        mask = net.predict(image, prompt=None)
        validate_mask(mask, image.shape[:2])
        check(np.array_equal(image, before), "Input was modified")
        info = "shape/dtype/range OK"
        if target is not None:
            check(target.shape == mask.shape, "Reference size differs")
            info += f"  changed_pixels={np.count_nonzero(mask != target)}/{mask.size}"
        print(r["experiment"], mid, tid, info, flush=True)
        count += 1
        del net
        gc.collect()
    check(count == (4 if model else 16), "Missing task/model")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--model", choices=["unet", "unetplusplus", "segformer_b2", "nnunet"])
    a = p.parse_args()
    run(a.device, a.data_root, a.model)
