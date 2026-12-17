"""Fine-tune the pretrained v3 encoder into the multi-label router, with per-label positive weights.

Copy of scripts/finetune_v3.py (unchanged) plus one optional config key:
    pos_weight_override: {unsafe: 1.0}
which replaces the automatic positive-class weight (negatives / positives, capped at
max_pos_weight) for the labels named. Used by configs/finetune_v3_unsafe.yaml.

    python scripts/finetune_v3b.py --config configs/finetune_v3_unsafe.yaml
    python scripts/finetune_v3b.py --epochs 1 --limit 2000   # smoke test
    python scripts/finetune_v3b.py --no-pretrained --out-dir artifacts/router_v3_scratch

Loss: binary cross-entropy per label, ignoring labels that are unknown for a
prompt (mask), with rare positives up-weighted. Soft teacher labels (0..1)
are used as-is (distillation).
Saves <out_dir>/router.pt (best epoch by mean average precision) and
<out_dir>/val_outputs.npz for calibrate.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import numpy as np

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F

from frontdoor import budget_v3 as budget
from frontdoor.calibration import average_precision, counts_at, sigmoid
from frontdoor.config import load_yaml, resolve
from frontdoor.config_v3 import ModelConfigV3 as ModelConfig
from frontdoor.data import read_jsonl
from frontdoor.encoding import TextEncoder, pad_batch
from frontdoor.labels import LabelSet, positive_weights
from frontdoor.model_v3 import RouterClassifierV3 as RouterClassifier
from frontdoor.model_v3 import count_parameters, linear_warmup_decay
from frontdoor.model_v3 import param_groups_v3 as param_groups
from frontdoor.runtime import autocast, make_scaler, pick_device, pick_dtype, set_seed


# ---- load_split() --------------------------------------------------------------------------------
# What it does: Reads a train or val file and returns token ids, label values and label masks (rows
#               with no known label are skipped).
# Used by: inside this file: main()
def load_split(files, labels: LabelSet, encoder: TextEncoder, limit: int | None):
    texts, ys, ms = [], [], []
    for path in files:
        for row in read_jsonl(resolve(path)):
            y, m = labels.encode(row.get("labels"))
            if sum(m) == 0:
                continue
            texts.append(row["text"])
            ys.append(y)
            ms.append(m)
            if limit is not None and len(texts) >= limit:
                break
        if limit is not None and len(texts) >= limit:
            break
    if not texts:
        raise SystemExit(f"no labeled rows in {files}")
    ids = encoder.encode_many(texts)
    return ids, np.asarray(ys, dtype=np.float32), np.asarray(ms, dtype=np.float32)


# ---- batches() -----------------------------------------------------------------------------------
# What it does: Yields lists of example indexes for each batch (shuffled for training).
# Used by: inside this file: evaluate(), main()
def batches(n: int, batch_size: int, shuffle: bool, rng: random.Random):
    order = list(range(n))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size]


# ---- to_tensors() --------------------------------------------------------------------------------
# What it does: Pads one batch and moves it to the GPU.
# Used by: inside this file: evaluate(), main()
def to_tensors(ids, idx, pad_id, device):
    seqs = [ids[i] for i in idx]
    x, m = pad_batch(seqs, pad_id)
    return (torch.tensor(x, dtype=torch.long, device=device),
            torch.tensor(m, dtype=torch.long, device=device))


# ---- masked_bce() --------------------------------------------------------------------------------
# What it does: The training loss: binary cross-entropy per label, ignoring unknown labels, with
#               extra weight on rare positives.
# Used by: inside this file: main()
def masked_bce(logits, targets, mask, pos_weight):
    loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


# ---- evaluate() ----------------------------------------------------------------------------------
# What it does: Scores the val pile: average precision and precision/recall at 0.5 per label, plus
#               the raw scores for calibration.
# Used by: inside this file: main()
def evaluate(model, ids, ys, ms, labels, bs, pad_id, device, dtype):
    model.eval()
    outs = []
    with torch.no_grad():
        for idx in batches(len(ids), bs * 2, False, random.Random(0)):
            x, m = to_tensors(ids, idx, pad_id, device)
            with autocast(device, dtype):
                outs.append(model(x, m).float().cpu().numpy())
    model.train()
    logits = np.concatenate(outs)
    probs = sigmoid(logits)
    report = {}
    aps = []
    for j, name in enumerate(labels.names):
        keep = ms[:, j] > 0
        if keep.sum() == 0:
            continue
        y = ys[keep, j]
        ap = average_precision(probs[keep, j], y)
        c = counts_at(probs[keep, j], y, 0.5)
        report[name] = {"n": int(keep.sum()), "pos": int((y >= 0.5).sum()), "ap": ap,
                        "f1@0.5": c["f1"], "precision@0.5": c["precision"], "recall@0.5": c["recall"]}
        if not math.isnan(ap):
            aps.append(ap)
    mean_ap = float(np.mean(aps)) if aps else float("nan")
    return mean_ap, report, logits


# ---- main() --------------------------------------------------------------------------------------
# What it does: Same as finetune_v3.py, plus 'pos_weight_override' from the config (unsafe weight
#               1.0 in finetune_v3_unsafe.yaml).
# Used by: runs when you start `python scripts\finetune_v3b.py` (also run by
#          run_queue_v3_unsafe.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_v3.yaml")
    ap.add_argument("--model-config", default="configs/model_v3.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="use at most this many train rows (smoke tests)")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="start from random weights (baseline to measure what pretraining adds)")
    ap.add_argument("--encoder", help="pretrained encoder checkpoint (default: encoder_checkpoint in the config)")
    ap.add_argument("--out-dir", help="output folder (default: out_dir in the config)")
    args = ap.parse_args()
    if args.no_pretrained and args.encoder:
        raise SystemExit("--encoder and --no-pretrained exclude each other")

    cfg = load_yaml(resolve(args.config))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.encoder:
        cfg["encoder_checkpoint"] = args.encoder
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    encoder_source = "none (random init)" if args.no_pretrained else str(cfg["encoder_checkpoint"])
    mcfg = ModelConfig.from_yaml(resolve(args.model_config))
    labels = LabelSet.from_yaml(resolve(cfg["labels"]))
    set_seed(int(cfg["seed"]))
    device = pick_device()
    dtype = pick_dtype(str(cfg["precision"]), device)
    out_dir = resolve(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder = TextEncoder.from_file(resolve(cfg["tokenizer"]), mcfg.max_len, int(cfg["head_tokens"]),
                                    expected_special_ids=mcfg.special_ids)
    t0 = time.time()
    tr_ids, tr_y, tr_m = load_split(cfg["train_files"], labels, encoder, args.limit)
    va_ids, va_y, va_m = load_split(cfg["val_files"], labels, encoder, None)
    print(f"train {len(tr_ids):,} / val {len(va_ids):,} prompts (encoded in {time.time() - t0:.0f}s)")

    model = RouterClassifier(mcfg, len(labels)).to(device)
    n_params = count_parameters(model)
    assert n_params == budget.classifier(mcfg, len(labels)), "budget.py and model.py disagree"
    print(f"router: {n_params / 1e6:.2f}M parameters (budget {mcfg.param_budget / 1e6:.0f}M)")
    if n_params > mcfg.param_budget:
        raise SystemExit("model is over the parameter budget")

    if not args.no_pretrained:
        ckpt = torch.load(resolve(cfg["encoder_checkpoint"]), map_location="cpu", weights_only=False)
        if ckpt["model_config"] != mcfg.to_dict():
            raise SystemExit("encoder checkpoint was trained with a different model config "
                             "(a v1/v2 checkpoint cannot be loaded into the v3 model)")
        model.encoder.load_state_dict(ckpt["encoder"])
        print(f"loaded pretrained encoder {cfg['encoder_checkpoint']} (step {ckpt.get('step')})")

    weights = positive_weights(tr_y, tr_m, float(cfg["max_pos_weight"]))
    for name, value in (cfg.get("pos_weight_override") or {}).items():
        if name not in labels.names:
            raise SystemExit(f"pos_weight_override: unknown label {name!r}")
        weights[labels.names.index(name)] = float(value)
    pos_w = torch.tensor(weights, device=device)
    print("pos_weight:", {n: round(float(w), 2) for n, w in zip(labels.names, pos_w)})

    bs = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    steps_per_epoch = math.ceil(len(tr_ids) / bs)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(
        param_groups(model, model.encoder, float(cfg["lr"]), float(cfg["weight_decay"]),
                     float(cfg["layer_decay"])),
        lr=float(cfg["lr"]), eps=1e-6,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, linear_warmup_decay(int(total * float(cfg["warmup_ratio"])), total))
    scaler = make_scaler(device, dtype)
    tr_y_t = torch.from_numpy(tr_y)
    tr_m_t = torch.from_numpy(tr_m)
    rng = random.Random(int(cfg["seed"]))

    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, run_loss, n_b = time.time(), 0.0, 0
        for idx in batches(len(tr_ids), bs, True, rng):
            x, m = to_tensors(tr_ids, idx, encoder.pad_id, device)
            y = tr_y_t[idx].to(device)
            mk = tr_m_t[idx].to(device)
            with autocast(device, dtype):
                logits = model(x, m)
            loss = masked_bce(logits.float(), y, mk, pos_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss)
            n_b += 1
            if n_b % 200 == 0:
                print(f"  epoch {epoch} step {n_b}/{steps_per_epoch} loss {run_loss / n_b:.4f}", flush=True)

        mean_ap, report, val_logits = evaluate(model, va_ids, va_y, va_m, labels, bs,
                                               encoder.pad_id, device, dtype)
        print(f"epoch {epoch}: train loss {run_loss / max(n_b, 1):.4f}, val mean AP {mean_ap:.4f} "
              f"({time.time() - t0:.0f}s)")
        for name, r in report.items():
            print(f"    {name:<18} n={r['n']:<7} pos={r['pos']:<6} AP={r['ap']:.3f} "
                  f"P@.5={r['precision@0.5']:.3f} R@.5={r['recall@0.5']:.3f}")
        history.append({"epoch": epoch, "mean_ap": mean_ap, "report": report, "encoder": encoder_source})
        score = -1.0 if math.isnan(mean_ap) else mean_ap
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "model_config": mcfg.to_dict(),
                        "labels": labels.names, "head_tokens": int(cfg["head_tokens"]),
                        "epoch": epoch, "val_mean_ap": mean_ap, "encoder_source": encoder_source,
                        "design": "v3"}, out_dir / "router.pt")
            np.savez(out_dir / "val_outputs.npz", logits=val_logits, targets=va_y, mask=va_m,
                     labels=np.array(labels.names))
            print(f"  saved best model (epoch {epoch})")

    with open(out_dir / "finetune_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=float)
    print(f"done. best val mean AP {best:.4f}. next: python scripts/calibrate.py (pointed at {out_dir})")


if __name__ == "__main__":
    main()
