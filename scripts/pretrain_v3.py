"""ELECTRA-style pretraining of the v3 encoder (squared ReLU + per-layer embeddings, context 1024).

Copy of scripts/pretrain.py (unchanged) using frontdoor/model_v3.py and the v3 configs.

    python scripts/pretrain_v3.py                      # uses configs/pretrain_v3.yaml + configs/model_v3.yaml
    python scripts/pretrain_v3.py --resume             # continue from the last checkpoint
    python scripts/pretrain_v3.py --max-steps 300 --eval-every 100 --save-every 100   # smoke test

Saves in out_dir (configs/pretrain_v3.yaml, default artifacts/pretrain_v3):
  last.pt          full state, for resuming (every save_every steps)
  encoder.pt       the discriminator encoder at the latest save
  encoder_best.pt  the discriminator encoder at the evaluation where the generator's
                   eval MLM loss was lowest (use this one for fine-tuning)

Why the generator's loss decides "best": the discriminator's own loss is not
comparable over time. If the generator degrades, its replacements become easy to
spot and the discriminator's loss drops even though training got worse (this
happened in the first full run). A warning is printed when the generator's eval
loss rises above collapse_warn_ratio x its best value.
"""

import argparse
import json
import math
import time

import numpy as np

import _bootstrap  # noqa: F401

import torch

from frontdoor import budget_v3 as budget
from frontdoor.config import load_yaml, resolve
from frontdoor.config_v3 import ModelConfigV3 as ModelConfig
from frontdoor.encoding import SPECIAL_TOKENS
from frontdoor.model_v3 import ElectraPretrainerV3 as ElectraPretrainer
from frontdoor.model_v3 import count_parameters, linear_warmup_decay
from frontdoor.model_v3 import param_groups_v3 as param_groups
from frontdoor.runtime import autocast, make_scaler, pick_device, pick_dtype, set_seed


# ---- check_eval() --------------------------------------------------------------------------------
# What it does: After each evaluation: 'best' if the generator loss is the lowest so far (save
#               encoder_best.pt), 'warn' if it rose far above the best (collapse warning).
# Used by: inside this file: main()
def check_eval(mlm_loss: float, best: float, warn_ratio: float) -> str:
    """'best' if this is the lowest generator loss so far, 'warn' if it is far above the best, else 'ok'."""
    if mlm_loss < best:
        return "best"
    if mlm_loss > best * warn_ratio:
        return "warn"
    return "ok"


# ---- fmt_duration() ------------------------------------------------------------------------------
# What it does: Seconds -> '18h 13m' style text for the progress lines.
# Used by: inside this file: main()
def fmt_duration(seconds: float) -> str:
    """Seconds -> 'Hh MMm' (or 'MMm SSs' under an hour)."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


# ---- class WindowSampler -------------------------------------------------------------------------
# What it does: Serves random 1,024-token windows from data/tokens/*.bin, with [CLS] and [SEP]
#               added.
# Used by: inside this file: main()
class WindowSampler:
    """Random fixed-length windows from a uint16 token file, wrapped in [CLS] ... [SEP]."""

    # Opens the token file without loading it all into memory, and checks it is long enough.
    def __init__(self, path, max_len: int, cls_id: int, sep_id: int, seed: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.body = max_len - 2
        if len(self.data) <= self.body + 1:
            raise SystemExit(f"{path} has only {len(self.data)} tokens; need more than {self.body + 1}")
        self.cls_id, self.sep_id = cls_id, sep_id
        self.rng = np.random.default_rng(seed)
        self.offsets = np.arange(self.body)

    # Returns one batch of random windows as a tensor.
    def batch(self, batch_size: int) -> torch.Tensor:
        starts = self.rng.integers(0, len(self.data) - self.body, size=batch_size)
        body = self.data[starts[:, None] + self.offsets[None, :]].astype(np.int64)
        ids = np.empty((batch_size, self.body + 2), dtype=np.int64)
        ids[:, 0] = self.cls_id
        ids[:, 1:-1] = body
        ids[:, -1] = self.sep_id
        return torch.from_numpy(ids)


# ---- main() --------------------------------------------------------------------------------------
# What it does: The whole v3 pretraining: builds the model, trains 100k steps with warmup/decay,
#               evaluates and saves every 5,000 steps, resumes with --resume.
# Used by: runs when you start `python scripts\pretrain_v3.py` (also run by run_queue_v3.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pretrain_v3.yaml")
    ap.add_argument("--model-config", default="configs/model_v3.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--save-every", type=int)
    args = ap.parse_args()

    cfg = load_yaml(resolve(args.config))
    for key in ("max_steps", "batch_size", "eval_every", "save_every"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    mcfg = ModelConfig.from_yaml(resolve(args.model_config))

    # --- tokenizer must agree with the model config
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(resolve(cfg["tokenizer"])))
    if [tok.token_to_id(t) for t in SPECIAL_TOKENS] != mcfg.special_ids:
        raise SystemExit("tokenizer special ids do not match the model config")
    if tok.get_vocab_size() > mcfg.vocab_size:
        raise SystemExit(f"tokenizer vocab {tok.get_vocab_size()} > model vocab_size {mcfg.vocab_size}")

    out_dir = resolve(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(cfg["seed"]))
    device = pick_device()
    dtype = pick_dtype(str(cfg["precision"]), device)
    print(f"device={device} autocast={dtype}")

    model = ElectraPretrainer(mcfg).to(device)
    n_disc = count_parameters(model.discriminator)
    if n_disc != budget.encoder(mcfg):
        raise SystemExit(f"internal error: encoder has {n_disc} params, budget.py says {budget.encoder(mcfg)}")
    print(f"discriminator (kept): {n_disc / 1e6:.2f}M params (incl. PLE {budget.ple(mcfg) / 1e6:.2f}M); "
          f"whole pretrainer: {count_parameters(model) / 1e6:.2f}M params")
    print(f"v3 design: activation={mcfg.activation} ple_dim={mcfg.ple_dim} max_len={mcfg.max_len}")

    max_steps = int(cfg["max_steps"])
    warmup = min(int(cfg["warmup_steps"]), max(1, max_steps // 10))
    opt = torch.optim.AdamW(
        param_groups(model, model.discriminator, float(cfg["lr"]), float(cfg["weight_decay"])),
        lr=float(cfg["lr"]), betas=tuple(cfg["adam_betas"]), eps=1e-6,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, linear_warmup_decay(warmup, max_steps))
    scaler = make_scaler(device, dtype)

    train = WindowSampler(resolve(cfg["train_tokens"]), mcfg.max_len, mcfg.cls_id, mcfg.sep_id,
                          seed=int(cfg["seed"]))
    val_path = resolve(cfg["val_tokens"])
    WindowSampler(val_path, mcfg.max_len, mcfg.cls_id, mcfg.sep_id, seed=0)  # fail early if too small

    step = 0
    best_mlm, best_step = math.inf, 0
    warn_ratio = float(cfg.get("collapse_warn_ratio", 1.15))
    last_path = out_dir / "last.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume given but {last_path} does not exist")
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        train.rng.bit_generator.state = ckpt["sampler_rng"]
        torch.set_rng_state(ckpt["torch_rng"].cpu())  # must be a CPU ByteTensor
        step = int(ckpt["step"])
        best_mlm = float(ckpt.get("best_mlm", math.inf))
        best_step = int(ckpt.get("best_step", 0))
        print(f"resumed from step {step} (best generator eval loss so far: {best_mlm:.4f} at step {best_step})")

    fwd = torch.compile(model) if cfg.get("compile") else model

    accum = int(cfg["grad_accum"])
    bs = int(cfg["batch_size"])
    tokens_per_step = bs * accum * mcfg.max_len
    total_tokens = tokens_per_step * max_steps
    train_tokens = len(train.data)
    print("run summary:")
    print(f"  steps            {max_steps:,} (starting at {step:,}, {max_steps - step:,} to go)")
    print(f"  batch            {bs} x grad_accum {accum} x max_len {mcfg.max_len} "
          f"= {tokens_per_step:,} tokens/step")
    print(f"  total tokens     {total_tokens / 1e9:.2f}B "
          f"(~{total_tokens / train_tokens:.2f} passes over {train_tokens / 1e9:.2f}B training tokens)")
    print(f"  lr               peak {float(cfg['lr']):.1e}, warmup {warmup:,} steps, linear decay to 0")
    print(f"  log / eval / save every {int(cfg['log_every']):,} / {int(cfg['eval_every']):,} / "
          f"{int(cfg['save_every']):,} steps -> {out_dir}")
    print(f"  best checkpoint  encoder_best.pt at the lowest generator eval loss; "
          f"warning if it rises above {warn_ratio:.2f}x the best", flush=True)

    # Helper inside main(): saves everything needed to resume (last.pt) plus the current encoder (encoder.pt);
    # writes to a temporary file first so a crash never leaves a broken checkpoint.
    def save() -> None:
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
            "sampler_rng": train.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "step": step, "model_config": mcfg.to_dict(), "pretrain_config": cfg,
            "best_mlm": best_mlm, "best_step": best_step,
        }, out_dir / "last.tmp")
        (out_dir / "last.tmp").replace(last_path)
        torch.save({"encoder": model.discriminator.state_dict(), "model_config": mcfg.to_dict(),
                    "step": step}, out_dir / "encoder.pt")

    # Helper inside main(): saves the encoder as encoder_best.pt when the generator reaches a new best
    # (this is the file fine-tuning starts from).
    def save_best(ev: dict) -> None:
        torch.save({"encoder": model.discriminator.state_dict(), "model_config": mcfg.to_dict(),
                    "step": step, "eval": ev}, out_dir / "encoder_best.tmp")
        (out_dir / "encoder_best.tmp").replace(out_dir / "encoder_best.pt")

    # Helper inside main(): measures losses and accuracies on the validation tokens with fixed randomness,
    # so numbers from different steps can be compared.
    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        sampler = WindowSampler(val_path, mcfg.max_len, mcfg.cls_id, mcfg.sep_id, seed=0)
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        torch.manual_seed(0)  # same masks every evaluation -> comparable numbers
        sums: dict[str, float] = {}
        n = int(cfg["eval_batches"])
        for _ in range(n):
            ids = sampler.batch(int(cfg["batch_size"])).to(device)
            with autocast(device, dtype):
                out = model(ids, torch.ones_like(ids), float(cfg["mask_prob"]), float(cfg["disc_weight"]))
            for k in ("mlm_loss", "disc_loss", "disc_acc", "gen_acc"):
                sums[k] = sums.get(k, 0.0) + float(out[k])
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.train()
        return {k: v / n for k, v in sums.items()}

    log_path = out_dir / "log.jsonl"
    model.train()
    t0, tokens_since = time.time(), 0
    run_start, run_start_step = time.time(), step  # for elapsed / ETA (includes eval and save time)
    while step < max_steps:
        opt.zero_grad(set_to_none=True)
        stats: dict[str, float] = {}
        for _ in range(accum):
            ids = train.batch(bs).to(device, non_blocking=True)
            with autocast(device, dtype):
                out = fwd(ids, torch.ones_like(ids), float(cfg["mask_prob"]), float(cfg["disc_weight"]))
            scaler.scale(out["loss"] / accum).backward()
            for k, v in out.items():
                stats[k] = stats.get(k, 0.0) + float(v) / accum
            tokens_since += ids.numel()
        if not math.isfinite(stats["loss"]):
            raise SystemExit(f"loss became {stats['loss']} at step {step}; lower lr or use bf16/fp32")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % int(cfg["log_every"]) == 0 or step == 1:
            dt = time.time() - t0
            elapsed = time.time() - run_start
            done = step - run_start_step
            eta = fmt_duration(elapsed / done * (max_steps - step)) if done >= 10 else "..."
            rec = {"step": step, "lr": sched.get_last_lr()[-1], "tok_per_s": tokens_since / max(dt, 1e-9),
                   **{k: round(v, 5) for k, v in stats.items()}}
            print(f"step {step:>7} loss {stats['loss']:.4f} mlm {stats['mlm_loss']:.3f} "
                  f"disc {stats['disc_loss']:.4f} disc_acc {stats['disc_acc']:.3f} "
                  f"replaced {stats['replaced_rate']:.3f} lr {rec['lr']:.2e} "
                  f"{rec['tok_per_s'] / 1e3:.0f}k tok/s | {step / max_steps:5.1%} "
                  f"elapsed {fmt_duration(elapsed)} ETA {eta}", flush=True)
            if device.type == "cuda" and step <= int(cfg["log_every"]):
                print(f"  GPU memory: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB allocated, "
                      f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GB reserved", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            t0, tokens_since = time.time(), 0
        if step % int(cfg["eval_every"]) == 0 or step == max_steps:
            ev = evaluate()
            print(f"  eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in ev.items()), flush=True)
            verdict = check_eval(ev["mlm_loss"], best_mlm, warn_ratio)
            if verdict == "best":
                best_mlm, best_step = ev["mlm_loss"], step
                save_best(ev)
                print(f"  new best (generator eval loss {best_mlm:.4f}) -> saved encoder_best.pt", flush=True)
            elif verdict == "warn":
                print(f"  WARNING: generator eval loss {ev['mlm_loss']:.4f} is {ev['mlm_loss'] / best_mlm:.2f}x "
                      f"its best ({best_mlm:.4f} at step {best_step}); the generator may be collapsing. "
                      f"encoder_best.pt (step {best_step}) is kept.", flush=True)
            else:
                print(f"  best so far: {best_mlm:.4f} at step {best_step}", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "eval": ev, "best_mlm": best_mlm, "best_step": best_step}) + "\n")
        if step % int(cfg["save_every"]) == 0 or step == max_steps:
            save()
            print(f"  saved checkpoint at step {step}")

    print(f"done. best encoder for fine-tuning: {out_dir / 'encoder_best.pt'} (step {best_step}, "
          f"generator eval loss {best_mlm:.4f}); latest: {out_dir / 'encoder.pt'}")


if __name__ == "__main__":
    main()
