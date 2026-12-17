"""Export the trained v3 router to ONNX, quantize to INT8, and check both against PyTorch.

Copy of scripts/export_onnx.py (unchanged) using frontdoor/model_v3.py.

    python scripts/export_onnx_v3.py

Writes into artifacts/router_v3/: router.onnx (fp32), router.int8.onnx (dynamic
INT8 weights), model_meta.json and a copy of tokenizer.json, so that folder
is everything the deployed Router needs.
"""

import argparse
import inspect
import json
import shutil

import numpy as np

import _bootstrap  # noqa: F401

import torch

from frontdoor.calibration import sigmoid
from frontdoor.config import resolve
from frontdoor.config_v3 import ModelConfigV3 as ModelConfig
from frontdoor.encoding import TextEncoder
from frontdoor.model_v3 import RouterClassifierV3 as RouterClassifier

CHECK_PROMPTS = [
    "What is the capital of Japan?",
    "Write a Python function that merges two sorted lists without using sort().",
    "What was the closing price of NVIDIA stock yesterday?",
    "Plan a 5-step migration of our Postgres database to a new region with zero downtime, "
    "including rollback steps and how to verify data consistency.",
    "hi",
    "Summarize this: " + "The quick brown fox jumps over the lazy dog. " * 60,
]


# ---- main() --------------------------------------------------------------------------------------
# What it does: Exports a v3 router.pt to ONNX (fp32) and INT8, checks both against PyTorch, and
#               copies the tokenizer and settings next to them.
# Used by: runs when you start `python scripts\export_onnx_v3.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="artifacts/router_v3/router.pt")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--out-dir", default="artifacts/router_v3")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tolerance", type=float, default=1e-3, help="max allowed fp32 logit difference")
    args = ap.parse_args()

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    ckpt = torch.load(resolve(args.checkpoint), map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    labels = list(ckpt["labels"])
    model = RouterClassifier(mcfg, len(labels))
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.encoder.set_sdpa(False)  # explicit attention ops export cleanly on every opset/runtime

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path, int8_path = out_dir / "router.onnx", out_dir / "router.int8.onnx"

    dummy = torch.ones(1, 16, dtype=torch.long)
    kwargs = dict(
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=args.opset, do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # newer PyTorch defaults to the dynamo exporter; use the classic one
    with torch.no_grad():
        torch.onnx.export(model, (dummy, torch.ones_like(dummy)), str(fp32_path), **kwargs)
    print(f"exported {fp32_path}")

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    print(f"quantized {int8_path}")

    tok_dst = out_dir / "tokenizer.json"
    shutil.copyfile(resolve(args.tokenizer), tok_dst)
    meta = {"labels": labels, "max_len": mcfg.max_len, "head_tokens": int(ckpt["head_tokens"]),
            "special_ids": mcfg.special_ids, "opset": args.opset}
    with open(out_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # --- parity check: PyTorch vs ONNX fp32 vs ONNX int8 on real token sequences
    enc = TextEncoder.from_file(tok_dst, mcfg.max_len, meta["head_tokens"], mcfg.special_ids)
    sessions = {name: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                for name, p in (("fp32", fp32_path), ("int8", int8_path))}
    worst = {"fp32": 0.0, "int8": 0.0}
    for text in CHECK_PROMPTS:
        ids = np.asarray([enc.encode(text)], dtype=np.int64)
        mask = np.ones_like(ids)
        with torch.no_grad():
            ref = model(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()[0]
        for name, sess in sessions.items():
            got = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][0]
            worst[name] = max(worst[name], float(np.abs(got - ref).max()))
        print(f"  len={ids.shape[1]:>3}  probs(torch)=" + " ".join(f"{p:.2f}" for p in sigmoid(ref)))

    # also check a padded batch gives the same result as single prompts
    seqs = [enc.encode(t) for t in CHECK_PROMPTS[:3]]
    width = max(len(s) for s in seqs)
    ids = np.zeros((len(seqs), width), dtype=np.int64) + mcfg.pad_id
    mask = np.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    batch = sessions["fp32"].run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
    single = np.stack([sessions["fp32"].run(["logits"], {"input_ids": np.asarray([s], dtype=np.int64),
                                                         "attention_mask": np.ones((1, len(s)), dtype=np.int64)})[0][0]
                       for s in seqs])
    pad_diff = float(np.abs(batch - single).max())

    print(f"max |logit diff| torch vs onnx fp32: {worst['fp32']:.2e}, vs int8: {worst['int8']:.2e}, "
          f"padded batch vs single: {pad_diff:.2e}")
    if worst["fp32"] > args.tolerance or pad_diff > args.tolerance:
        raise SystemExit("ONNX export does not match PyTorch; do not deploy this model")
    if worst["int8"] > 0.5:
        print("WARNING: INT8 changes logits a lot; compare routing quality or deploy router.onnx instead")
    print("export OK. next: python scripts/benchmark.py")


if __name__ == "__main__":
    main()
