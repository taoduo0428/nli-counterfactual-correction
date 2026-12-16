"""Faithful self-contained Schedule-Free AdamW (Defazio et al., NeurIPS 2024).

Avoids adding third-party packages to shared server environments while supporting
per-group learning rates (LLRD / head_lr), decoupled weight decay, linear warmup,
and mandatory `optimizer.train()` / `optimizer.eval()` iterate switching.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
from torch.optim import Optimizer


class ScheduleFreeAdamW(Optimizer):
    """Schedule-Free AdamW (Algorithm 1 in Defazio et al., NeurIPS 2024).

    During training (`optimizer.train()`), parameters hold the interpolated point `y`.
    During evaluation and checkpointing (`optimizer.eval()`), parameters hold the
    Polyak-averaged iterate `x`. No external LR decay scheduler should be attached.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 2e-5,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            warmup_steps=int(warmup_steps),
            r=float(r),
            weight_lr_power=float(weight_lr_power),
            k=0,
            weight_sum=0.0,
            lr_max=-1.0,
            train_mode=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval(self) -> None:
        """Switch active parameters from `y` (training) to `x` (averaged evaluation iterate)."""
        for group in self.param_groups:
            if not group["train_mode"]:
                continue
            beta1 = group["betas"][0]
            for p in group["params"]:
                state = self.state.get(p)
                if state and "z" in state:
                    # y = (1 - beta1) * z + beta1 * x  =>  x = (y - (1 - beta1) * z) / beta1
                    p.data.lerp_(end=state["z"], weight=1.0 - 1.0 / beta1)
            group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        """Switch active parameters from `x` (eval) back to `y` (training iterate)."""
        for group in self.param_groups:
            if group["train_mode"]:
                continue
            beta1 = group["betas"][0]
            for p in group["params"]:
                state = self.state.get(p)
                if state and "z" in state:
                    # y = (1 - beta1) * z + beta1 * x
                    p.data.lerp_(end=state["z"], weight=1.0 - beta1)
            group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if not group["train_mode"]:
                raise RuntimeError("ScheduleFreeAdamW.step() called while optimizer is in eval() mode.")
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            k = int(group["k"])
            warmup_steps = int(group["warmup_steps"])
            r = float(group["r"])
            weight_lr_power = float(group["weight_lr_power"])

            sched = min(1.0, (k + 1) / warmup_steps) if warmup_steps > 0 else 1.0
            lr = float(group["lr"]) * sched
            lr_max = max(lr, float(group["lr_max"]))
            group["lr_max"] = lr_max

            weight = ((k + 1) ** r) * (lr_max ** weight_lr_power)
            weight_sum = float(group["weight_sum"]) + weight
            group["weight_sum"] = weight_sum
            ckp1 = weight / weight_sum if weight_sum > 0.0 else 0.0

            bias_correction2 = 1.0 - (beta2 ** (k + 1))
            step_size = lr * math.sqrt(bias_correction2)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ScheduleFreeAdamW does not support sparse gradients.")

                state = self.state[p]
                if "z" not in state:
                    state["z"] = p.data.clone()
                    state["exp_avg_sq"] = torch.zeros_like(p.data)

                z = state["z"]
                exp_avg_sq = state["exp_avg_sq"]
                y = p.data

                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                denom = exp_avg_sq.sqrt().add_(eps)
                grad_normed = grad / denom
                if wd != 0.0:
                    grad_normed.add_(y, alpha=wd)

                # Update y directly toward the next interpolated point without storing x separately:
                # 1) Move y toward z by ckp1, then apply step to both y (scaled by 1-beta1) and z.
                y.lerp_(end=z, weight=ckp1)
                y.add_(grad_normed, alpha=step_size * (beta1 * (1.0 - ckp1) - 1.0))
                z.add_(grad_normed, alpha=-step_size)

            group["k"] = k + 1

        return loss
