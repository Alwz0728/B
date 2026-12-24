"""B-portion portable inference. Imports exactly one network on demand."""
import hashlib
import importlib
import json
import os
from pathlib import Path

from .contracts import MODEL_IDS, TASK_IDS

ROOT = Path(__file__).resolve().parent.parent


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_model(*, model_id, task_id, device, checkpoint_path=None, config_path=None):
    """Load one selected model. Relative paths are resolved from the handoff root."""
    if model_id not in MODEL_IDS or task_id not in TASK_IDS:
        raise ValueError(f"Unknown B model or task: {model_id}/{task_id}")
    name = f"{model_id}_{task_id}"
    config = _path(config_path or f"configs/{name}.json")
    cfg = json.loads(config.read_bytes())
    expected_exp, digest = VERSIONS[name]
    if (cfg["model_id"], cfg["task_id"], str(cfg["spec_version"]),
        cfg.get("experiment_id", expected_exp)) != (model_id, task_id, "1.3", expected_exp):
        raise ValueError(f"Model/task/experiment mismatch: {config}")
    # The storage path can be changed without silently changing an inference parameter.
    settings = {k: v for k, v in cfg.items() if k not in ("checkpoint_path", "experiment_id")}
    raw = json.dumps(settings, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Different inference settings for {expected_exp}: {config}")
    if checkpoint_path is None:
        path = Path(cfg["checkpoint_path"])
        override = os.getenv("MEDSEG_CHECKPOINT_ROOT")
        if override and path.parts[0] == "checkpoints":
            path = Path(override).joinpath(*path.parts[1:])
    else:
        path = Path(checkpoint_path)
    path = _path(path)
    if sha256(path) != cfg["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint mismatch for {expected_exp}: {path}")

    import torch
    from .tiling import resolve_device, TiledPredictor
    requested = resolve_device(device)
    backend = importlib.import_module(f".{model_id}", __package__)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if model_id == "nnunet":
        return backend.build_predictor(cfg, state, requested)
    net = backend.build(cfg)
    net.load_state_dict(state, strict=True)
    return TiledPredictor(net.to(requested).eval(), requested, cfg)


# SHA-256 over the selected settings, independent of the local folder name.
VERSIONS = {
    "nnunet_chase_db1": [
        "B-EXP-015",
        "b49974f4a1b3e13128b9b815138fd8c956f0270671c881c704c0a69ae34f1f79"
    ],
    "nnunet_duke_dme": [
        "B-EXP-016",
        "47a07d87e121229a8b4c1ffe75f293e162a02e1bdd23ecb6c81161ddce2788b4"
    ],
    "nnunet_octa500_3m_faz": [
        "B-EXP-055",
        "b45d725fe6a3a7b7ffebf543f2acaca39e671fb2d54a371752d48c7c45757fc4"
    ],
    "nnunet_ultrasound": [
        "B-EXP-017",
        "10d8cc88438521c41360775e3ebd98617094c249ab402f15fb594be136d8f115"
    ],
    "segformer_b2_chase_db1": [
        "B-EXP-041",
        "8c19a026b9c4c1f3ca4de4af0c63c94eb6432610ca0ff6c2a10a31be9e4f86d6"
    ],
    "segformer_b2_duke_dme": [
        "B-EXP-042",
        "b3df03c929cb59a597a0f4578e01a20adf810ec68346299b47b5b3546c621e7d"
    ],
    "segformer_b2_octa500_3m_faz": [
        "B-EXP-057",
        "f4ba85360fa74f164f506b32a9b17ffd900d15431a072f1c1eea5aba64514468"
    ],
    "segformer_b2_ultrasound": [
        "B-EXP-045",
        "896460f5fe2989fd6ff71d96679e7857e69674b4a5220d020a892c8db00699b4"
    ],
    "unet_chase_db1": [
        "B-EXP-001",
        "221d5b911a6ad7c6bc55e5f62889c0f38e13de27ff0dc2bd08c146b411dbee92"
    ],
    "unet_duke_dme": [
        "B-EXP-002",
        "d6de3a11cb857341676bf35e904cc25de8850b1ad9e052dcda6beb5352ec6e1c"
    ],
    "unet_octa500_3m_faz": [
        "B-EXP-054",
        "867823e7d1f1290583e947822636365566f2703440984d67944e7ac3f7e6f120"
    ],
    "unet_ultrasound": [
        "B-EXP-003",
        "da350eaa531abecf22e4e6039b577e559a0ae87d642f6eb454f00f3f8ac114ab"
    ],
    "unetplusplus_chase_db1": [
        "B-EXP-019",
        "8215fd8134080aff7a5b2b89050a75528f59c71c1637ac5a9ceb76e8092956e5"
    ],
    "unetplusplus_duke_dme": [
        "B-EXP-020",
        "bfb41f818cfe03f5fa129e99419096041ac5294f48a28e9bad60e821f2dd4610"
    ],
    "unetplusplus_octa500_3m_faz": [
        "B-EXP-056",
        "64cb38d5382790543b956e3cb65fcc16aef90a7de03c98b84258c61fc54b0534"
    ],
    "unetplusplus_ultrasound": [
        "B-EXP-032",
        "c9ed0739cf8721dd72f2b23de6180497e3cc8d2b726188505da9f58c690f3153"
    ]
}
