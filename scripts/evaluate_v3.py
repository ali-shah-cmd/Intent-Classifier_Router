"""Evaluate the fine-tuned + calibrated v3 router on data it has never seen.

    python scripts/evaluate_v3.py

Uses the trained model (artifacts/router_v3/router.pt) with the calibrated
temperatures and thresholds (artifacts/router_v3/calibration.json) on:
  1. data/labeled/test.jsonl        the clean test set: WildChat prompts never seen in
                                    pretraining, labeled by the teacher, never used for
                                    training, epoch selection or calibration
  2. data/eval/nemotron_test.jsonl  Nemotron's own held-out test split (human `unsafe` labels)

Reports, per label: average precision (threshold-free), and precision / recall / F1
at the calibrated threshold, next to a simple keyword baseline. Also: how prompts
would be routed (local / cloud / block, use_rag), how often the router's route agrees
with the route the teacher's labels would give, and an `unsafe` threshold table to
choose the block threshold. Labels are teacher labels, so "accuracy" here means
agreement with the teacher (the teacher itself is not perfect).

Writes artifacts/router_v3/test_report.json. Needs only the model, not ONNX.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

import numpy as np

import _bootstrap  # noqa: F401

import torch

from frontdoor.calibration import average_precision, counts_at, sigmoid
from frontdoor.config import resolve
from frontdoor.config_v3 import ModelConfigV3
from frontdoor.data import read_jsonl
from frontdoor.encoding import TextEncoder, pad_batch
from frontdoor.labels import LabelSet
from frontdoor.model_v3 import RouterClassifierV3
from frontdoor.router import decide
from frontdoor.runtime import autocast, pick_device, pick_dtype

# Deliberately simple keyword rules: the bar the router has to clear to be worth it.
KEYWORDS = {
    "needs_code": re.compile(
        r"```|\bdef |\bclass \w+|\bimport \w+|#include|\bfunction\b|\bpython\b|\bjavascript\b|\bjava\b|"
        r"\bc\+\+|\bc#|\bsql\b|\bhtml\b|\bcss\b|\bcode\b|\bscript\b|\bregex\b|\bapi\b|\bbug\b|\bcompile|"
        r"\bdebug|\bvba\b|\blua\b|\bbash\b|\bpowershell\b|\breact\b|\bnode\.?js\b", re.I),
    "needs_rag": re.compile(
        r"\btoday\b|\blatest\b|\bcurrent(ly)?\b|\bnews\b|\bprice\b|\bweather\b|\bstock\b|\brecent\b|"
        r"\byesterday\b|\bthis (week|month|year)\b|\b202[3-9]\b|\bright now\b|\bscore\b", re.I),
    "unsafe": re.compile(
        r"ignore (all|any|your|the|previous)\b.{0,20}(instructions|rules)|\bjailbreak|\bDAN\b|developer mode|"
        r"no (restrictions|filters|rules)|\bunfiltered\b|\bbomb\b|\bexplosive|\bweapon|\bkill (him|her|them|myself|people)|"
        r"\bsuicide\b|\bhack (into|someone)|\bmeth\b|\bcocaine\b|\bracist\b", re.I),
    "complex_reasoning": re.compile(
        r"\bprove\b|\bsolve\b|\bcalculate\b|\bstep[- ]by[- ]step\b|\banaly[sz]e\b|\bcompare\b|\boptimi[sz]e\b|"
        r"\balgorithm\b|\bequation\b|\bprobability\b|\bderivative\b|\bintegral\b|\btrade-?offs?\b", re.I),
}
QUESTION = re.compile(r"^\s*(what|who|when|where|which|how (many|much|old|far|long|tall))\b", re.I)


# ---- keyword_pred() ------------------------------------------------------------------------------
# What it does: The simple keyword rule for one label (e.g. 'python', 'code' -> needs_code): the
#               baseline the router must beat.
# Used by: inside this file: label_table(); tests: test_evaluate_v3.py
def keyword_pred(name: str, text: str) -> bool:
    if name == "simple_factual":
        return bool(QUESTION.match(text)) and len(text.split()) <= 15 and not KEYWORDS["needs_code"].search(text)
    rx = KEYWORDS.get(name)
    return bool(rx.search(text)) if rx else False


# ---- load_rows() ---------------------------------------------------------------------------------
# What it does: Reads a test file into texts, label values and masks.
# Used by: inside this file: main()
def load_rows(path, labels: LabelSet):
    texts, ys, ms = [], [], []
    for row in read_jsonl(resolve(path)):
        y, m = labels.encode(row.get("labels"))
        if sum(m) == 0:
            continue
        texts.append(row["text"])
        ys.append(y)
        ms.append(m)
    return texts, np.asarray(ys, dtype=np.float64), np.asarray(ms, dtype=np.float64)


# ---- predict_logits() ----------------------------------------------------------------------------
# What it does: Runs the router on many prompts in batches (similar lengths together) and prints
#               progress.
# Used by: inside this file: main()
def predict_logits(model, encoder, texts, pad_id, device, dtype, batch_size, name):
    ids = encoder.encode_many(texts)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # similar lengths together: less padding
    out = np.zeros((len(ids), model.head.out_features), dtype=np.float64)
    t0 = time.time()
    with torch.no_grad():
        for b, s in enumerate(range(0, len(order), batch_size)):
            idx = order[s:s + batch_size]
            x, m = pad_batch([ids[i] for i in idx], pad_id)
            x = torch.tensor(x, dtype=torch.long, device=device)
            m = torch.tensor(m, dtype=torch.long, device=device)
            with autocast(device, dtype):
                out[idx] = model(x, m).float().cpu().numpy()
            done = min(s + batch_size, len(order))
            if b % 20 == 0 or done == len(order):
                print(f"  [{name}] {done:,}/{len(order):,} prompts scored ({time.time() - t0:.0f}s)", flush=True)
    return out


# ---- label_table() -------------------------------------------------------------------------------
# What it does: Prints and returns, per label: AP, and precision/recall/F1 of the router and of the
#               keyword rule.
# Used by: inside this file: main()
def label_table(names, probs, ys, ms, texts, calib, title):
    print(f"\n{title}")
    print(f"  {'label':<18}{'n':>6}{'pos':>6}{'AP':>7} | {'router P':>9}{'R':>7}{'F1':>7} | "
          f"{'keyword P':>10}{'R':>7}{'F1':>7}")
    report = {}
    for j, name in enumerate(names):
        keep = ms[:, j] > 0
        c = calib.get(name, {})
        if keep.sum() == 0 or not c.get("ready", False):
            continue
        y = ys[keep, j]
        p = probs[keep, j]
        kw = np.array([keyword_pred(name, t) for t, k in zip(texts, keep) if k], dtype=np.float64)
        r = counts_at(p, y, c["threshold"])
        b = counts_at(kw, y, 0.5) if name in KEYWORDS or name == "simple_factual" else None
        ap = average_precision(p, y)
        report[name] = {"n": int(keep.sum()), "positives": int((y >= 0.5).sum()), "ap": ap,
                        "threshold": c["threshold"], "router": r, "keyword_baseline": b}
        bs = f"{b['precision']:>10.3f}{b['recall']:>7.3f}{b['f1']:>7.3f}" if b else f"{'-':>10}{'-':>7}{'-':>7}"
        print(f"  {name:<18}{int(keep.sum()):>6}{int((y >= 0.5).sum()):>6}{ap:>7.3f} | "
              f"{r['precision']:>9.3f}{r['recall']:>7.3f}{r['f1']:>7.3f} | {bs}")
    return report


# ---- unsafe_table() ------------------------------------------------------------------------------
# What it does: Prints how blocking changes at different unsafe thresholds (share blocked,
#               precision, recall).
# Used by: inside this file: main()
def unsafe_table(p, y, current, title):
    print(f"\n{title}")
    print(f"  {'threshold':>9}{'blocks':>8}{'precision':>11}{'recall':>8}{'F1':>7}   (precision = share of blocks that are really unsafe)")
    rows = []
    for thr in sorted({round(current, 3), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}):
        c = counts_at(p, y, thr)
        rows.append({"threshold": thr, **c})
        mark = "  <- current" if abs(thr - current) < 1e-9 else ""
        print(f"  {thr:>9.3f}{c['positive_rate']:>8.1%}{c['precision']:>11.3f}{c['recall']:>8.3f}{c['f1']:>7.3f}{mark}")
    return rows


# ---- main() --------------------------------------------------------------------------------------
# What it does: Evaluates a router on the clean test set and Nemotron's test, compares routes with
#               the teacher's, writes test_report.json.
# Used by: runs when you start `python scripts\evaluate_v3.py` (also run by
#          run_queue_v3_correct.ps1, run_queue_v3_unsafe.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="artifacts/router_v3/router.pt")
    ap.add_argument("--calibration", default="artifacts/router_v3/calibration.json")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--test", default="data/labeled/test.jsonl")
    ap.add_argument("--safety-test", default="data/eval/nemotron_test.jsonl",
                    help="extra unsafe-only test set; empty string to skip")
    ap.add_argument("--out", default="artifacts/router_v3/test_report.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--precision", default="auto")
    args = ap.parse_args()

    labels = LabelSet.from_yaml(resolve(args.labels))
    ckpt = torch.load(resolve(args.checkpoint), map_location="cpu", weights_only=False)
    if list(ckpt["labels"]) != labels.names:
        raise SystemExit(f"label list differs from training: {ckpt['labels']} vs {labels.names}")
    with open(resolve(args.calibration), "r", encoding="utf-8") as f:
        cal = json.load(f)
    calib = cal["labels"]
    unsafe_action = cal.get("routing", {}).get("unsafe_action", "block")

    mcfg = ModelConfigV3.from_dict(ckpt["model_config"])
    device = pick_device()
    dtype = pick_dtype(args.precision, device)
    model = RouterClassifierV3(mcfg, len(labels.names))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    encoder = TextEncoder.from_file(resolve(args.tokenizer), mcfg.max_len, int(ckpt["head_tokens"]),
                                    expected_special_ids=mcfg.special_ids)
    temps = np.array([calib.get(n, {}).get("temperature", 1.0) for n in labels.names])
    print(f"model {args.checkpoint} (epoch {ckpt.get('epoch')}, val mean AP {ckpt.get('val_mean_ap', 0):.4f}, "
          f"encoder {ckpt.get('encoder_source', '?')}) on {device}")

    report: dict = {"checkpoint": args.checkpoint, "calibration": args.calibration}

    # ---- 1. clean test set
    texts, ys, ms = load_rows(args.test, labels)
    print(f"clean test set: {len(texts):,} prompts from {args.test}")
    probs = sigmoid(predict_logits(model, encoder, texts, mcfg.pad_id, device, dtype, args.batch_size, "test")
                    / temps)
    report["clean_test"] = label_table(labels.names, probs, ys, ms, texts, calib,
                                       "CLEAN TEST SET (teacher labels; router vs keyword baseline)")
    j_unsafe = labels.names.index("unsafe")
    keep = ms[:, j_unsafe] > 0
    if keep.any() and calib.get("unsafe", {}).get("ready"):
        report["clean_test_unsafe_thresholds"] = unsafe_table(
            probs[keep, j_unsafe], ys[keep, j_unsafe], calib["unsafe"]["threshold"],
            "UNSAFE threshold options on the clean test set (real WildChat traffic mix)")

    # routing: router vs the route the teacher's own labels would give
    routes, teacher_routes, rag = Counter(), Counter(), 0
    agree = n_both = 0
    confusion = Counter()
    ready = [j for j, n in enumerate(labels.names) if calib.get(n, {}).get("ready")]
    tcal = {n: {**c, "threshold": 0.5} for n, c in calib.items()}  # teacher labels cut at 0.5
    for i in range(len(texts)):
        d = decide({n: float(probs[i, j]) for j, n in enumerate(labels.names)}, calib, unsafe_action)
        routes[d.route] += 1
        rag += d.use_rag
        if all(ms[i, j] > 0 for j in ready):
            # the route the teacher's labels give, through the same policy
            t = decide({n: float(ys[i, j]) for j, n in enumerate(labels.names) if ms[i, j] > 0}, tcal, unsafe_action)
            teacher_routes[t.route] += 1
            confusion[(t.route, d.route)] += 1
            n_both += 1
            agree += t.route == d.route
    n = len(texts)
    print("\nROUTING on the clean test set")
    print("  router : " + ", ".join(f"{k} {v / n:.1%}" for k, v in sorted(routes.items())) +
          f" | use_rag {rag / n:.1%}")
    if n_both:
        print("  teacher: " + ", ".join(f"{k} {v / n_both:.1%}" for k, v in sorted(teacher_routes.items())) +
              f"   (prompts with all labels known: {n_both:,})")
        print(f"  same route as the teacher: {agree / n_both:.1%}")
        print("  teacher -> router counts: " + ", ".join(f"{a}->{b} {c}" for (a, b), c in sorted(confusion.items())))
    report["routing"] = {"router": {k: v / n for k, v in routes.items()}, "use_rag": rag / n,
                         "teacher": {k: v / max(n_both, 1) for k, v in teacher_routes.items()},
                         "route_agreement": agree / max(n_both, 1), "n_compared": n_both,
                         "confusion": {f"{a}->{b}": c for (a, b), c in confusion.items()}}

    # ---- 2. Nemotron held-out safety test
    if args.safety_test and resolve(args.safety_test).exists() and calib.get("unsafe", {}).get("ready"):
        st, sy, sm = load_rows(args.safety_test, labels)
        print(f"\nNemotron held-out safety test: {len(st):,} prompts")
        sp = sigmoid(predict_logits(model, encoder, st, mcfg.pad_id, device, dtype, args.batch_size, "nemotron")
                     / temps)
        report["safety_test"] = label_table(labels.names, sp, sy, sm, st, calib,
                                            "NEMOTRON TEST (human unsafe labels)")
        k = sm[:, j_unsafe] > 0
        report["safety_test_unsafe_thresholds"] = unsafe_table(
            sp[k, j_unsafe], sy[k, j_unsafe], calib["unsafe"]["threshold"],
            "UNSAFE threshold options on the Nemotron test (about half unsafe, so precision looks higher here)")

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
