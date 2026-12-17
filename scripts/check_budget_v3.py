"""Print the parameter budget for the v3 design (PLE + squared ReLU). Needs no GPU and no torch.

    python scripts/check_budget_v3.py
    python scripts/check_budget_v3.py --model-config configs/model_v3.yaml
"""

import argparse

import _bootstrap  # noqa: F401

from frontdoor import budget_v3 as budget
from frontdoor.config import resolve
from frontdoor.config_v3 import ModelConfigV3 as ModelConfig
from frontdoor.labels import LabelSet


# ---- main() --------------------------------------------------------------------------------------
# What it does: Prints the v3 parameter breakdown and whether it fits the 30M budget.
# Used by: runs when you start `python scripts\check_budget_v3.py`
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-config", default="configs/model_v3.yaml")
    ap.add_argument("--labels", default="configs/labels.yaml")
    args = ap.parse_args()

    cfg = ModelConfig.from_yaml(resolve(args.model_config))
    n_labels = len(LabelSet.from_yaml(resolve(args.labels)))
    parts = budget.breakdown(cfg, n_labels)

    print(f"d={cfg.hidden} layers={cfg.layers} heads={cfg.heads} ffn={cfg.ffn} "
          f"vocab={cfg.vocab_size} max_len={cfg.max_len} labels={n_labels} "
          f"activation={cfg.activation} ple_dim={cfg.ple_dim}")
    for k, v in parts.items():
        print(f"  {k:<24} {v:>12,}")
    total = parts["total_deployed"]
    share = (parts["embeddings"] + parts["ple_table"]) / total
    print(f"  lookup-table share       {share:>11.1%}   (token + position embeddings + PLE table)")
    print(f"  forward FLOPs/token      {budget.approx_flops_per_token(cfg):>12,}")
    ok = total <= cfg.param_budget
    print(f"\nDeployed model: {total / 1e6:.2f}M of {cfg.param_budget / 1e6:.0f}M budget -> "
          f"{'OK' if ok else 'OVER BUDGET'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
