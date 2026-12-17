# ================================================================================================
# WHAT THIS FILE DOES
#   Hardware and repeatability settings shared by the training scripts.
#   - pick_device(): NVIDIA GPU if available, else Apple GPU, else CPU.
#   - pick_dtype() / autocast() / make_scaler(): use the faster bf16 number format on GPUs that
#     support it (the RTX 5060 does): half the memory, much faster; fp16 or full fp32 otherwise.
#   - set_seed(): fixes all random-number generators so a run can be repeated.
# USED FOR: pretrain*.py, finetune*.py, evaluate_v3.py, evaluate_review.py, evaluate_policy.py.
# NEEDS: PyTorch (not used by the deployed router).
# ================================================================================================
"""Device / precision helpers shared by the training scripts (PyTorch)."""

from __future__ import annotations

import contextlib
import random

import numpy as np
import torch


# ---- pick_device() -------------------------------------------------------------------------------
# What it does: Chooses the GPU (CUDA), Apple GPU or CPU, whichever is available.
# Used by: evaluate_review.py, evaluate_v3.py, finetune.py, finetune_v3.py, finetune_v3b.py,
#          pretrain.py, pretrain_v3.py
def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---- pick_dtype() --------------------------------------------------------------------------------
# What it does: Chooses the number format for training: bf16 on GPUs that support it, else fp16 or
#               fp32.
# Used by: evaluate_review.py, evaluate_v3.py, finetune.py, finetune_v3.py, finetune_v3b.py,
#          pretrain.py, pretrain_v3.py
def pick_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """Autocast dtype, or None for plain fp32."""
    precision = precision.lower()
    if precision == "fp32" or device.type == "cpu":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return None
    raise ValueError(f"unknown precision {precision!r} (use auto, bf16, fp16 or fp32)")


# ---- autocast() ----------------------------------------------------------------------------------
# What it does: Turns on mixed precision (bf16/fp16) for the code inside it, or does nothing for
#               fp32.
# Used by: evaluate_review.py, evaluate_v3.py, finetune.py, finetune_v3.py, finetune_v3b.py,
#          pretrain.py, pretrain_v3.py
def autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


# ---- make_scaler() -------------------------------------------------------------------------------
# What it does: Creates a loss scaler, needed only for fp16 on CUDA.
# Used by: finetune.py, finetune_v3.py, finetune_v3b.py, pretrain.py, pretrain_v3.py
def make_scaler(device: torch.device, dtype: torch.dtype | None) -> torch.amp.GradScaler:
    """Loss scaling is only needed for fp16 on CUDA."""
    return torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))


# ---- set_seed() ----------------------------------------------------------------------------------
# What it does: Fixes all random number generators so a run can be repeated.
# Used by: finetune.py, finetune_v3.py, finetune_v3b.py, pretrain.py, pretrain_v3.py
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
