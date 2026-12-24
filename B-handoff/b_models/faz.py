"""Read the team OCTA_3M projections without using ground truth."""
from pathlib import Path
import numpy as np
from PIL import Image

CHANNELS = ("OCTA(OPL_BM)", "OCTA(ILM_OPL)", "OCTA(FULL)")


def load_faz_image(root, case_id):
    """Return a contiguous HWC uint8 stack for b_models.load_model()."""
    sid = str(case_id)
    if not (len(sid) == 5 and sid.isascii() and sid.isdigit() and 10301 <= int(sid) <= 10500):
        raise ValueError("Expected OCTA-500 3M case ID 10301-10500")
    inputs = []
    for layer in CHANNELS:
        path = Path(root) / "ProjectionMaps" / layer / (sid + ".bmp")
        with Image.open(path) as im:
            if im.size != (304, 304) or im.mode != "L":
                raise ValueError(f"Expected a 304x304 uint8 grayscale BMP at {path}")
            inputs.append(np.array(im))
    return np.stack(inputs, axis=-1)
