"""Make a copy of the router's ONNX file with a FIXED input shape (batch 1 x 1024 tokens) and every
tensor shape inferred and stored in the file.

    python scripts/make_fixed_onnx.py                                   # fp32 and INT8 of router_v3_correct
    python scripts/make_fixed_onnx.py --router-dir artifacts/router_v3_correct --seq-len 1024

Why: some tools (graph viewers, compilers, hardware toolchains) need static shapes. The normal export
has a variable batch and sequence length. This script writes NEW files next to the originals
(router_seq1024.onnx, router.int8_seq1024.onnx); the originals are not changed.

Steps for each file:
  1. set the input sizes: batch -> 1, seq -> --seq-len
  2. replace the position-ids Range (which depends on the input length) with a fixed constant
     0..seq_len-1, and drop the Shape/Gather/Cast nodes that fed it
  3. run ONNX shape inference (strict) and the ONNX checker, and report any tensor that is not static
  4. check the new file gives the same scores as the original on a padded test input

Using a fixed-length model: pad every prompt to seq_len with [PAD] (id 0) and set attention_mask to 0
there. Padding does not change the fp32 scores. With the INT8 model, padding changes scores slightly
(dynamic quantization looks at the whole input), so prefer the fp32 file when exact scores matter.
"""

from __future__ import annotations

import argparse

import numpy as np

import _bootstrap  # noqa: F401

from frontdoor.config import resolve


# ---- fix_model() ---------------------------------------------------------------------------------
# What it does: Loads one ONNX file, fixes batch/seq, folds the position-ids Range into a constant,
#   infers every shape, checks the model and saves it; returns the names of any non-static tensors.
# Used by: inside this file: main()
def fix_model(src: str, dst: str, seq_len: int) -> list[str]:
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_dim_param_fixed

    m = onnx.load(src)
    g = m.graph
    g.ClearField("value_info")
    make_dim_param_fixed(g, "batch", 1)
    make_dim_param_fixed(g, "seq", seq_len)
    fix_output_shapes(m)

    ranges = [n for n in g.node if n.op_type == "Range" and n.name == "/encoder/embeddings/Range"]
    if len(ranges) != 1:
        raise SystemExit(f"{src}: expected one /encoder/embeddings/Range node, found {len(ranges)}")
    rng = ranges[0]
    start = next(n for n in g.node if n.output and n.output[0] == rng.input[0])
    dtype = numpy_helper.to_array(start.attribute[0].t).dtype
    const = helper.make_node("Constant", [], [rng.output[0]], name=f"/encoder/embeddings/Range_fixed{seq_len}",
                             value=numpy_helper.from_array(np.arange(seq_len, dtype=dtype)))
    idx = list(g.node).index(rng)
    g.node.remove(rng)
    g.node.insert(idx, const)

    outputs = {o.name for o in g.output}
    while True:  # drop nodes whose outputs nobody uses any more (Shape -> Gather -> Cast, ...)
        used = {i for n in g.node for i in n.input} | outputs
        dead = [n for n in g.node if all(o not in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)

    m = shape_inference.infer_shapes(m, check_type=True, strict_mode=True, data_prop=True)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return [v.name for v in m.graph.value_info
            if not v.type.tensor_type.HasField("shape")
            or any(not d.HasField("dim_value") for d in v.type.tensor_type.shape.dim)]


# ---- compare() -----------------------------------------------------------------------------------
# What it does: Runs the original and the fixed model on the same padded inputs (graph optimisations
#   off, so both run exactly the stored graph) and returns the largest score difference.
# Used by: inside this file: main()
def compare(src: str, dst: str, seq_len: int) -> float:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    a = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for n in (12, min(300, seq_len), seq_len):
        ids = np.zeros((1, seq_len), np.int64)
        mask = np.zeros((1, seq_len), np.int64)
        ids[0, :n] = np.concatenate([[2], rng.integers(5, 16384, n - 2), [3]])
        mask[0, :n] = 1
        feeds = {"input_ids": ids, "attention_mask": mask}
        worst = max(worst, float(np.abs(a.run(None, feeds)[0] - b.run(None, feeds)[0]).max()))
    return worst


# ---- main() --------------------------------------------------------------------------------------
# What it does: Makes the fixed-shape copies of router.onnx and router.int8.onnx and prints the
#   input/output shapes, whether every tensor shape is static, and the check against the original.
# Used by: runs when you start `python scripts\make_fixed_onnx.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router-dir", default="artifacts/router_v3_correct")
    ap.add_argument("--seq-len", type=int, default=1024)
    args = ap.parse_args()

    import onnx

    d = resolve(args.router_dir)
    for name in ("router.onnx", "router.int8.onnx"):
        src = d / name
        if not src.exists():
            print(f"[skip] {src} not found (run export_onnx_v3.py first)")
            continue
        dst = d / name.replace(".onnx", f"_seq{args.seq_len}.onnx")
        print(f"[{name}] fixing shapes to 1 x {args.seq_len} ...", flush=True)
        not_static = fix_model(str(src), str(dst), args.seq_len)
        m = onnx.load(str(dst), load_external_data=False)
        shapes = lambda vs: ", ".join(f"{v.name} {[x.dim_value for x in v.type.tensor_type.shape.dim]}" for v in vs)
        print(f"  wrote {dst.name}: inputs {shapes(m.graph.input)}; output {shapes(m.graph.output)}")
        print(f"  {len(m.graph.value_info)} intermediate tensor shapes stored; "
              f"{'all static' if not not_static else 'NOT static: ' + ', '.join(not_static)}")
        diff = compare(str(src), str(dst), args.seq_len)
        print(f"  same scores as {name}: max difference {diff:.2e} ({'OK' if diff < 1e-4 else 'CHECK'})", flush=True)


if __name__ == "__main__":
    main()
