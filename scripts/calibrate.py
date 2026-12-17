"""Fit per-label temperatures and pick decision thresholds on validation outputs.

    python scripts/calibrate.py

Reads artifacts/router/val_outputs.npz (written by finetune.py) and the
threshold rules in configs/labels.yaml. Writes artifacts/router/calibration.json,
which the deployed router reads.
"""

import argparse
import json

import numpy as np

import _bootstrap  # noqa: F401

from frontdoor.calibration import NEVER, choose_threshold, counts_at, fit_temperature, sigmoid
from frontdoor.config import resolve
from frontdoor.labels import LabelSet


# ---- main() --------------------------------------------------------------------------------------
# What it does: Reads val_outputs.npz, fits a temperature and picks a threshold per label (rules
#               from labels.yaml), writes calibration.json.
# Used by: runs when you start `python scripts\calibrate.py` (also run by run_queue_v3_correct.ps1,
#          run_queue_v3_unsafe.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-outputs", default="artifacts/router/val_outputs.npz")
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--out", default="artifacts/router/calibration.json")
    ap.add_argument("--min-positives", type=int, default=30,
                    help="labels with fewer validation positives are disabled (too noisy to trust)")
    args = ap.parse_args()

    labels = LabelSet.from_yaml(resolve(args.labels))
    data = np.load(resolve(args.val_outputs))
    logits, targets, mask = data["logits"], data["targets"], data["mask"]
    saved_names = [str(x) for x in data["labels"]]
    if saved_names != labels.names:
        raise SystemExit(f"label list changed since training: {saved_names} vs {labels.names}")

    result = {"labels": {}, "routing": labels.routing}
    for j, spec in enumerate(labels.specs):
        keep = mask[:, j] > 0
        z, y = logits[keep, j], targets[keep, j]
        n_pos = int((y >= 0.5).sum())
        entry = {"rule": spec.rule, "target": spec.target, "n": int(keep.sum()), "n_pos": n_pos}
        if n_pos < args.min_positives or keep.sum() - n_pos < args.min_positives:
            entry.update(temperature=1.0, threshold=NEVER, ready=False,
                         note=f"only {n_pos} positives / {int(keep.sum()) - n_pos} negatives; label disabled")
        else:
            t = fit_temperature(z, y)
            probs = sigmoid(z / t)
            thr, note = choose_threshold(probs, y, spec.rule, spec.target)
            entry.update(temperature=round(t, 4), threshold=float(thr), ready=thr < NEVER, note=note)
            if thr < NEVER:
                entry["val_metrics"] = counts_at(probs, y, thr)
        result["labels"][spec.name] = entry
        print(f"{spec.name:<18} T={entry['temperature']:<7} thr={entry['threshold']:.3f}  {entry['note']}")

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"saved {out}")
    if not result["labels"].get("unsafe", {}).get("ready", True):
        print("WARNING: the unsafe label is disabled; the router will not block anything.")


if __name__ == "__main__":
    main()
