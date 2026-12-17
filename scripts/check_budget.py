"""Print the parameter budget for a model config. Needs no GPU and no torch.

    python scripts/check_budget.py
    python scripts/check_budget.py --model-config configs/model.yaml --labels configs/labels.yaml
"""

import argparse

import _bootstrap  # noqa: F401

from frontdoor import budget
from frontdoor.config import ModelConfig, resolve
from frontdoor.labels import LabelSet


# ---- main() --------------------------------------------------------------------------------------
# What it does: Prints the v1/v2 model's parameter breakdown and says OK or OVER BUDGET (30M);
#   exits with an error code if over budget.
# Used by: runs when you start `python scripts\check_budget.py`
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--labels", default="configs/labels.yaml")
    args = ap.parse_args()

    cfg = ModelConfig.from_yaml(resolve(args.model_config))
    n_labels = len(LabelSet.from_yaml(resolve(args.labels)))
    parts = budget.breakdown(cfg, n_labels)

    print(f"d={cfg.hidden} layers={cfg.layers} heads={cfg.heads} ffn={cfg.ffn} "
          f"vocab={cfg.vocab_size} max_len={cfg.max_len} labels={n_labels}")
    for k, v in parts.items():
        print(f"  {k:<24} {v:>12,}")
    total = parts["total_deployed"]
    share = parts["embeddings"] / total
    print(f"  embeddings share         {share:>11.1%}")
    print(f"  forward FLOPs/token      {budget.approx_flops_per_token(cfg):>12,}")
    ok = total <= cfg.param_budget
    print(f"\nDeployed model: {total / 1e6:.2f}M of {cfg.param_budget / 1e6:.0f}M budget -> "
          f"{'OK' if ok else 'OVER BUDGET'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
