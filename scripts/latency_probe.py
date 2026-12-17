"""Pick the context length BEFORE training: measure CPU latency of untrained models.

    python scripts/latency_probe.py                          # max_len 128, 256, 512
    python scripts/latency_probe.py --max-lens 128 256 --threads 1 2
    python scripts/latency_probe.py --layers 6               # also try a shallower model

Latency does not depend on the weights, so a randomly initialised model gives
the same numbers as the trained one. For each max_len this builds the router
exactly as configured in configs/model.yaml (only max_len / layers changed),
exports it the same way as export_onnx.py (ONNX opset 17 + dynamic INT8), and
times batch-size-1 inference at several prompt lengths on this machine's CPU.

Tokenization (~0.05 ms) and the routing policy are not included; benchmark.py
measures the full path once a real model exists. Run it on the machine where
the router will actually be deployed. Nothing is written to the project:
models go to a temporary folder that is deleted afterwards.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import tempfile
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401

import torch

from frontdoor import budget
from frontdoor.config import ModelConfig, resolve
from frontdoor.model import RouterClassifier

NUM_LABELS = 6
PROMPT_LENGTHS = [16, 32, 64, 128, 256, 512]  # tokens incl. [CLS]/[SEP]; 16-40 is a typical chat prompt


# ---- export() ------------------------------------------------------------------------------------
# What it does: Exports an UNTRAINED model of the given size to ONNX (and INT8), only to measure speed.
# Used by: inside this file: main()
def export(cfg: ModelConfig, path: Path, int8: bool) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.manual_seed(0)
    model = RouterClassifier(cfg, NUM_LABELS).eval()
    model.encoder.set_sdpa(False)  # same attention path as export_onnx.py
    dummy = torch.ones(1, 16, dtype=torch.long)
    kwargs = dict(
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, (dummy, torch.ones_like(dummy)), str(path), **kwargs)
    if not int8:
        return path
    q = path.with_name(path.stem + ".int8.onnx")
    quantize_dynamic(str(path), str(q), weight_type=QuantType.QInt8)
    return q


# ---- time_session() ------------------------------------------------------------------------------
# What it does: Times the ONNX model on the CPU for several prompt lengths (with warm-up runs) and
#   returns p50 / p99 in milliseconds.
# Used by: inside this file: main()
def time_session(onnx_path: Path, threads: int, lengths: list[int], vocab: int,
                 runs: int, warmup: int) -> dict[int, tuple[float, float]]:
    import onnxruntime as ort

    so = ort.SessionOptions()  # same settings as frontdoor/router.py
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    out: dict[int, tuple[float, float]] = {}
    for n in lengths:
        x = rng.integers(5, vocab, size=(1, n), dtype=np.int64)
        feeds = {"input_ids": x, "attention_mask": np.ones_like(x)}
        for _ in range(warmup):
            sess.run(["logits"], feeds)
        ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(["logits"], feeds)
            ms.append((time.perf_counter() - t0) * 1e3)
        out[n] = (float(np.percentile(ms, 50)), float(np.percentile(ms, 99)))
    return out


# ---- main() --------------------------------------------------------------------------------------
# What it does: (v1/v2 design tool) Measures CPU speed for several context lengths and thread
#   counts before training, to choose max_len; prints a table against the 2 ms target.
# Used by: runs when you start `python scripts\latency_probe.py` (used on 11 Dec to pick 512)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--max-lens", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--layers", type=int, help="override the number of encoder layers")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--fp32", action="store_true", help="time the fp32 model instead of INT8")
    ap.add_argument("--target-ms", type=float, default=2.0)
    args = ap.parse_args()

    base = ModelConfig.from_yaml(resolve(args.model_config))
    print(f"CPU latency, batch size 1, {'fp32' if args.fp32 else 'INT8'}, ms as p50 / p99. "
          f"Target: p99 < {args.target_ms} ms.\n")
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        for max_len in args.max_lens:
            changes = {"max_len": max_len}
            if args.layers:
                changes["layers"] = args.layers
            cfg = dataclasses.replace(base, **changes)
            n_params = budget.classifier(cfg, NUM_LABELS)
            print(f"== max_len {max_len}, {cfg.layers} layers, {n_params / 1e6:.2f}M params "
                  f"({'OK' if n_params <= cfg.param_budget else 'OVER BUDGET'})", flush=True)
            path = export(cfg, Path(tmp) / f"probe_{max_len}.onnx", int8=not args.fp32)
            lengths = [n for n in PROMPT_LENGTHS if n <= max_len]
            if max_len not in lengths:
                lengths.append(max_len)
            print("   threads | " + " | ".join(f"{n:>4} tok" + " " * 8 for n in lengths))
            for threads in args.threads:
                res = time_session(path, threads, lengths, cfg.vocab_size, args.runs, args.warmup)
                cells = []
                for n in lengths:
                    p50, p99 = res[n]
                    flag = "*" if p99 >= args.target_ms else " "
                    cells.append(f"{p50:6.2f} / {p99:6.2f}{flag}")
                print(f"   {threads:>7} | " + " | ".join(cells), flush=True)
                summary.append((max_len, threads, res[max_len][1], res[min(32, max_len)][1]))
            print()
    print("* = p99 at or over the target.\n")
    print("Summary (p99 ms): worst case = a prompt that fills max_len; typical = 32 tokens.")
    for max_len, threads, worst, typical in summary:
        print(f"   max_len {max_len:>4}, {threads} thread(s): worst {worst:7.2f}   typical {typical:6.2f}")
    print("\nShort prompts cost the same at every max_len; only long prompts get slower.")


if __name__ == "__main__":
    main()
