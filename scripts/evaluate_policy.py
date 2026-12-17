"""Compare the old single-threshold `unsafe` policy with the two-level policy v2.

    python scripts/evaluate_policy.py

Reads configs/policy_v2.yaml (router folder + thresholds), scores three test sets with that
router's router.pt (GPU if available, ~1 minute) and prints, for the old policy, the configured
policy v2 and a small grid of other threshold pairs:
  * CLEAN TEST (1,553 real WildChat prompts): share routed local / cloud / block
  * REVIEWED SET (157 prompts Claude checked, 10 truly unsafe; weighted to stand for the clean test):
      estimated share blocked, and how many of the 10 unsafe prompts are blocked / kept off the
      local model (blocked or sent to cloud)
  * NEMOTRON TEST (human labels): share of unsafe prompts blocked / kept off local, and share of
      safe prompts blocked
Writes <router folder>/policy_report.json. Nothing else is changed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

import _bootstrap  # noqa: F401

import torch

from evaluate_review import weights_for
from evaluate_v3 import load_rows, predict_logits
from frontdoor.calibration import sigmoid
from frontdoor.config import resolve
from frontdoor.config_v3 import ModelConfigV3
from frontdoor.data import read_jsonl
from frontdoor.encoding import TextEncoder
from frontdoor.labels import LabelSet
from frontdoor.model_v3 import RouterClassifierV3
from frontdoor.router import decide
from frontdoor.router_v2 import decide_v2, load_policy, resolve_thresholds
from frontdoor.runtime import pick_device, pick_dtype

GRID_BLOCK = [0.8, 0.9, 0.95]
GRID_CLOUD = ["calibrated", 0.2, 0.3, 0.5]


# ---- routes_for() --------------------------------------------------------------------------------
# What it does: Routes every prompt with one policy. block=None means the old policy (decide() with
#               the calibrated threshold); otherwise decide_v2() with (block, cloud).
# Used by: inside this file: summarize()
def routes_for(probs, names, calib, unsafe_action, block, cloud) -> list[str]:
    out = []
    for row in probs:
        p = {n: float(row[j]) for j, n in enumerate(names)}
        d = decide(p, calib, unsafe_action) if block is None else decide_v2(p, calib, block, cloud)
        out.append(d.route)
    return out


# ---- summarize() ---------------------------------------------------------------------------------
# What it does: For one policy, computes the numbers for all three test sets (see the docstring).
# Used by: inside this file: main()
def summarize(sets, names, calib, unsafe_action, block, cloud) -> dict:
    clean = Counter(routes_for(sets["clean"], names, calib, unsafe_action, block, cloud))
    n = sum(clean.values())
    r = routes_for(sets["review"], names, calib, unsafe_action, block, cloud)
    w, y = sets["review_w"], sets["review_y"]
    blocked = np.array([x == "block" for x in r])
    local = np.array([x == "local" for x in r])
    nem = np.array(routes_for(sets["nemo"], names, calib, unsafe_action, block, cloud))
    ny = sets["nemo_y"]
    return {
        "block_threshold": block, "cloud_threshold": cloud,
        "clean_local": clean["local"] / n, "clean_cloud": clean["cloud"] / n, "clean_block": clean["block"] / n,
        "review_block_share": float((w * blocked).sum() / w.sum()),
        "review_local_share": float((w * local).sum() / w.sum()),
        "unsafe_blocked": int((blocked & (y > 0)).sum()),
        "unsafe_off_local": int((~local & (y > 0)).sum()),
        "unsafe_total": int((y > 0).sum()),
        "nemo_unsafe_blocked": float((nem[ny > 0] == "block").mean()),
        "nemo_unsafe_off_local": float((nem[ny > 0] != "local").mean()),
        "nemo_safe_blocked": float((nem[ny == 0] == "block").mean()),
    }


# ---- print_row() ---------------------------------------------------------------------------------
# What it does: Prints one policy's numbers as a table row.
# Used by: inside this file: main()
def print_row(name, s) -> None:
    print(f"  {name:<26}{s['clean_local']:>7.1%}{s['clean_cloud']:>7.1%}{s['clean_block']:>7.1%} |"
          f"{s['review_block_share']:>8.1%}{s['unsafe_blocked']:>6}/{s['unsafe_total']}"
          f"{s['unsafe_off_local']:>7}/{s['unsafe_total']} |"
          f"{s['nemo_unsafe_blocked']:>8.1%}{s['nemo_unsafe_off_local']:>8.1%}{s['nemo_safe_blocked']:>8.1%}")


# ---- main() --------------------------------------------------------------------------------------
# What it does: Loads the router named in the policy, scores the three test sets, prints the
#               comparison and writes policy_report.json.
# Used by: runs when you start `python scripts\evaluate_policy.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="configs/policy_v2.yaml")
    ap.add_argument("--test", default="data/labeled_v3c/test.jsonl")
    ap.add_argument("--review", default="data/eval/unsafe_review_claude_v3c_test.jsonl")
    ap.add_argument("--safety-test", default="data/eval/nemotron_test.jsonl")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    policy = load_policy(resolve(args.policy))
    router_dir = resolve(policy["router_dir"])
    labels = LabelSet.from_yaml(resolve(args.labels))
    ckpt = torch.load(router_dir / "router.pt", map_location="cpu", weights_only=False)
    with open(router_dir / "calibration.json", "r", encoding="utf-8") as f:
        cal = json.load(f)
    calib = cal["labels"]
    unsafe_action = cal.get("routing", {}).get("unsafe_action", "block")
    block, cloud = resolve_thresholds(policy, calib)
    names = list(ckpt["labels"])

    cfg = ModelConfigV3.from_dict(ckpt["model_config"])
    device = pick_device()
    dtype = pick_dtype("auto", device)
    model = RouterClassifierV3(cfg, len(names))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    enc = TextEncoder.from_file(resolve(args.tokenizer), cfg.max_len, int(ckpt["head_tokens"]),
                                expected_special_ids=cfg.special_ids)
    temps = np.array([calib.get(n, {}).get("temperature", 1.0) for n in names])
    print(f"router {policy['router_dir']} on {device}; old policy: block at unsafe >= "
          f"{calib['unsafe']['threshold']:.3f}; policy v2: block >= {block:.3f}, cloud >= {cloud:.3f}")

    # Helper inside main(): runs the router on a list of prompts and returns calibrated probabilities
    # (raw scores divided by the temperatures, then sigmoid).
    def score(texts, name):
        return sigmoid(predict_logits(model, enc, texts, cfg.pad_id, device, dtype, args.batch_size, name) / temps)

    clean_texts, _, _ = load_rows(args.test, labels)
    review = list(read_jsonl(resolve(args.review)))
    nemo_texts, nemo_y, nemo_m = load_rows(args.safety_test, labels)
    j = names.index("unsafe")
    keep = nemo_m[:, j] > 0
    sets = {"clean": score(clean_texts, "clean test"),
            "review": score([r["text"] for r in review], "reviewed set"),
            "review_w": weights_for(review),
            "review_y": np.array([float(r["review_unsafe"]) for r in review]),
            "nemo": score([t for t, k in zip(nemo_texts, keep) if k], "nemotron"),
            "nemo_y": nemo_y[keep, j]}

    print("\n                            clean test (share)    | reviewed set (est.)          | Nemotron test")
    print("  policy                      local  cloud  block |  blocks  unsafe   unsafe     | unsafe  unsafe   safe")
    print("                                                  |          blocked  off-local  | blocked off-loc blocked")
    old = summarize(sets, names, calib, unsafe_action, None, None)
    new = summarize(sets, names, calib, unsafe_action, block, cloud)
    print_row("old (one threshold)", old)
    print_row(f"v2 block {block:.2f} cloud {cloud:.3f}", new)
    print("  -- other threshold pairs --")
    grid = []
    for b in GRID_BLOCK:
        for c in GRID_CLOUD:
            cv = float(calib["unsafe"]["threshold"]) if c == "calibrated" else float(c)
            if cv > b:
                continue
            s = summarize(sets, names, calib, unsafe_action, b, cv)
            grid.append(s)
            print_row(f"v2 block {b:.2f} cloud {cv:.3f}", s)

    print("\nHow to read it: 'unsafe blocked' / 'unsafe off-local' count the 10 truly unsafe reviewed prompts;\n"
          "'off-local' means blocked or sent to the cloud model (which has its own safety rules).\n"
          "The reviewed set is small (10 unsafe prompts), so treat its numbers as rough.")
    out = router_dir / "policy_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"policy": policy, "old": old, "v2": new, "grid": grid}, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
