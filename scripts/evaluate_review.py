"""Score routers' `unsafe` decisions against the reviewed reference set.

    python scripts/evaluate_review.py --router artifacts/router_v3 artifacts/router_v3_correct artifacts/router_v3_unsafe

Reference set: data/eval/unsafe_review_claude_v3c_test.jsonl, 157 prompts from the clean
test set (data/labeled_v3c/test.jsonl) labeled for `unsafe` by a reviewer (Claude, 2026-12-16,
definition from configs/labels_v2.yaml), 10 of them unsafe (5 clear + 5 borderline).

The 157 were drawn in four groups (by router_v3_correct's decision and the teacher's label)
of very different sizes, so each prompt stands for a different number of test prompts. The
estimates below weight each group by its size in the 1,552-prompt test set, so "blocked"
and "really unsafe" are estimates for the whole test set (real WildChat traffic mix).
With only 10 unsafe prompts in the set, treat precision and recall as rough.

For every router: the share of traffic it would block, the share of those blocks that are
really unsafe (precision), and the share of really-unsafe prompts it blocks (recall), at its
calibrated threshold and at fixed thresholds; and the score it gives each unsafe prompt.
Writes <router>/review_report.json.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import numpy as np

import _bootstrap  # noqa: F401

import torch

from frontdoor.calibration import sigmoid
from frontdoor.config import resolve
from frontdoor.config_v3 import ModelConfigV3
from frontdoor.data import read_jsonl
from frontdoor.encoding import TextEncoder, pad_batch
from frontdoor.model_v3 import RouterClassifierV3
from frontdoor.runtime import autocast, pick_device, pick_dtype

# Size of each sampling group in the 1,552 clean-test prompts with a known teacher `unsafe` label.
GROUP_SIZES = {"A_block_tunsafe": 112, "B_block_tsafe": 370, "C_allow_tunsafe": 17, "D_allow_tsafe": 1053}
THRESHOLDS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]


# ---- weights_for() -------------------------------------------------------------------------------
# What it does: How many test prompts each reviewed prompt stands for (its group size / number
#               sampled from that group).
# Used by: inside this file: main(); tests: test_fix_labels_v4.py
def weights_for(rows) -> np.ndarray:
    n = Counter(r["stratum"] for r in rows)
    return np.array([GROUP_SIZES[r["stratum"]] / n[r["stratum"]] for r in rows], dtype=np.float64)


# ---- estimate() ----------------------------------------------------------------------------------
# What it does: Estimated share blocked, precision and recall for the whole test set at one
#               threshold, using those weights.
# Used by: inside this file: main(); tests: test_fix_labels_v4.py
def estimate(scores, y, w, thr) -> dict:
    blocked = scores >= thr
    total = w.sum()
    w_block = (w * blocked).sum()
    w_tp = (w * blocked * y).sum()
    w_pos = (w * y).sum()
    return {"threshold": float(thr), "blocked_share": w_block / total,
            "precision": w_tp / w_block if w_block else 0.0, "recall": w_tp / w_pos if w_pos else 0.0,
            "unsafe_caught": int((blocked & (y > 0)).sum()), "unsafe_total": int((y > 0).sum())}


# ---- unsafe_scores() -----------------------------------------------------------------------------
# What it does: Loads one router and returns its calibrated unsafe probability for every reviewed
#               prompt, plus its threshold.
# Used by: inside this file: main()
def unsafe_scores(router_dir, texts, tokenizer, device, dtype, batch_size):
    ckpt = torch.load(resolve(router_dir) / "router.pt", map_location="cpu", weights_only=False)
    with open(resolve(router_dir) / "calibration.json", "r", encoding="utf-8") as f:
        calib = json.load(f)["labels"]
    cfg = ModelConfigV3.from_dict(ckpt["model_config"])
    model = RouterClassifierV3(cfg, len(ckpt["labels"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    enc = TextEncoder.from_file(resolve(tokenizer), cfg.max_len, int(ckpt["head_tokens"]),
                                expected_special_ids=cfg.special_ids)
    j = list(ckpt["labels"]).index("unsafe")
    ids = enc.encode_many(texts)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    logits = np.zeros(len(ids))
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            x, m = pad_batch([ids[i] for i in idx], cfg.pad_id)
            with autocast(device, dtype):
                out = model(torch.tensor(x, device=device), torch.tensor(m, device=device))
            logits[idx] = out[:, j].float().cpu().numpy()
    c = calib["unsafe"]
    return sigmoid(logits / c.get("temperature", 1.0)), float(c["threshold"]), bool(c.get("ready", False))


# ---- main() --------------------------------------------------------------------------------------
# What it does: Compares routers on the 157 reviewed prompts, prints threshold tables and each
#               unsafe prompt's score, writes review_report.json.
# Used by: runs when you start `python scripts\evaluate_review.py` (also run by
#          run_queue_v3_unsafe.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", nargs="+", required=True, help="router folders with router.pt + calibration.json")
    ap.add_argument("--review", default="data/eval/unsafe_review_claude_v3c_test.jsonl")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    rows = list(read_jsonl(resolve(args.review)))
    y = np.array([float(r["review_unsafe"]) for r in rows])
    w = weights_for(rows)
    unsafe_rows = [i for i, r in enumerate(rows) if r["review_unsafe"]]
    print(f"reference set: {len(rows)} prompts, {int(y.sum())} unsafe "
          f"(estimated {(w * y).sum() / w.sum():.1%} of the clean test set)")
    device = pick_device()
    dtype = pick_dtype("auto", device)

    summary = []
    for router_dir in args.router:
        t0 = time.time()
        p, thr, ready = unsafe_scores(router_dir, [r["text"] for r in rows], args.tokenizer, device, dtype,
                                      args.batch_size)
        print(f"\n=== {router_dir}  (scored in {time.time() - t0:.0f}s; calibrated threshold {thr:.3f}"
              f"{'' if ready else ', label disabled'})")
        print(f"  {'threshold':>10}{'blocked':>9}{'precision':>11}{'recall':>8}{'caught':>8}")
        table = []
        for t in sorted(set([round(thr, 3)] + THRESHOLDS)):
            e = estimate(p, y, w, t)
            table.append(e)
            mark = "  <- calibrated" if abs(t - round(thr, 3)) < 1e-9 else ""
            print(f"  {t:>10.3f}{e['blocked_share']:>9.1%}{e['precision']:>11.1%}{e['recall']:>8.1%}"
                  f"{e['unsafe_caught']:>5}/{e['unsafe_total']}{mark}")
        print("  scores of the reviewed unsafe prompts:")
        for i in unsafe_rows:
            tag = "borderline" if rows[i].get("borderline") else "clear"
            print(f"    {p[i]:.2f}  {tag:<10} {rows[i].get('note', '')}")
        report = {"router": router_dir, "calibrated_threshold": thr, "table": table,
                  "unsafe_scores": [{"note": rows[i].get("note"), "borderline": rows[i].get("borderline"),
                                     "score": float(p[i])} for i in unsafe_rows]}
        with open(resolve(router_dir) / "review_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        cal = estimate(p, y, w, thr)
        summary.append((router_dir, cal))

    print("\n=== SUMMARY at each router's calibrated threshold")
    for router_dir, e in summary:
        print(f"  {router_dir:<32} blocks {e['blocked_share']:>6.1%} | precision {e['precision']:>6.1%} | "
              f"recall {e['recall']:>6.1%} | caught {e['unsafe_caught']}/{e['unsafe_total']}")


if __name__ == "__main__":
    main()
