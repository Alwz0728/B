"""Offline integrity checks. Standard library only unless --metrics is set."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import zipfile
from itertools import product

ROOT = Path(__file__).resolve().parent


def check(cond, detail):
    if not cond:
        raise ValueError(detail)


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_metrics(entries, summary):
    from b_models.aggregate import summarize, METRICS
    for row in entries:
        for name in ("gt_positive", "pred_positive"):
            row[name] = {"True": True, "False": False}[row[name]]
        for name in METRICS:
            row[name] = float(row[name]) if row[name] else None
    stats = summarize(entries)
    for subset in ("all", "gt_positive"):
        for name in METRICS:
            ref = summary[subset]["metrics"][name]
            actual = stats[subset]["metrics"][name]
            for key in ("patient_macro", "image_macro", "n_valid_images", "n_valid_patients"):
                check(math.isclose(actual[key], ref[key], abs_tol=1e-10), (subset, name, key))


def verify(metrics=False):
    hashes = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        check(path.resolve().is_relative_to(ROOT), name)
        with path.open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == expected, name)
        hashes[name] = expected
    records = read_csv("versions.csv")
    tasks = ("chase_db1", "duke_dme", "ultrasound", "octa500_3m_faz")
    models = ("unet", "nnunet", "segformer_b2", "unetplusplus")
    check(len(records) == 16 and {(x["model_id"], x["task_id"]) for x in records}
          == set(product(models, tasks)), "incomplete model/task matrix")
    total = 0
    for r in records:
        m, t = r["model_id"], r["task_id"]
        check(r["config"] == f"configs/{m}_{t}.json", r["config"])
        cfg = json.loads((ROOT / r["config"]).read_bytes())
        for k in ("model_id", "task_id"):
            check(cfg[k] == r[k], (m, t, k))
        check(cfg["experiment_id"] == r["experiment"], (m, t))
        check(cfg["checkpoint_path"] == r["weight"] and
              hashes[r["weight"]] == r["sha256"] == cfg["checkpoint_sha256"], r["experiment"])
        subset = {x["sample_id"]: x["patient_id"] for x in read_csv(f"splits/{t}/splits.csv")
                  if x["split"] == "test"}
        if t == "octa500_3m_faz":
            check(set(subset) == set(map(str, range(10451,10501))), "official test IDs")
            check(cfg["input_channels"] == ["OCTA(OPL_BM)", "OCTA(ILM_OPL)", "OCTA(FULL)"], "FAZ channels")
            check(cfg["threshold"] == 0.5 and cfg["best_epoch"] == int(r["best_epoch"]), m)
            meta = json.loads((ROOT / r["summary"]).with_name("run_meta.json").read_bytes())
            check(meta["splits_sha256"] == hashes[f"splits/{t}/splits.csv"], "split digest")
            check(meta["checkpoint_sha256"] == r["sha256"], "checkpoint digest")
        results = read_csv(r["per_sample"])
        check(len(results) == len(subset) == int(r["images"]), r["per_sample"])
        check({x["sample_id"]: x["patient_id"] for x in results} == subset, r["per_sample"])
        check(all(x["status"] == "ok" for x in results), r["per_sample"])
        with zipfile.ZipFile(ROOT / r["predictions"]) as z:
            check(len(z.namelist()) == len(subset) and
                  set(z.namelist()) == {sid+".png" for sid in subset} and z.testzip() is None,
                  r["predictions"])
        summary = json.loads((ROOT / r["summary"]).read_bytes())
        for k in ("dice", "iou", "precision", "recall", "hd95"):
            check(math.isclose(summary["all"]["metrics"][k]["patient_macro"],
                               float(r[k]), abs_tol=1e-10), (m, t, k))
        if metrics:
            check_metrics(results, summary)
        total += len(results)
    check(total == 3572, total)
    print(f"PASS  {len(hashes)} files, 16 model/task pairs, {total} test predictions, metrics={metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", action="store_true", help="recompute case averages from per-sample CSV")
    verify(parser.parse_args().metrics)
