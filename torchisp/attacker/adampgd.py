
# Reference: Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks," ICLR, 2018.
# Modified version using AdamW optimizer.

import torch
import torch.nn as nn
from torchisp.constants import NUMERIC_FLOOR

def _linear_to_perceptual(x: torch.Tensor) -> torch.Tensor:
    """C1-smooth sRGB OETF with linear toe near 0 (finite slope 12.92 at x=0)."""
    x = x.clamp(0.0, 1.0)
    return torch.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * x.clamp_min(1e-12).pow(1.0 / 2.4) - 0.055,
    )


def _perceptual_to_linear(u: torch.Tensor) -> torch.Tensor:
    """C1-smooth sRGB EOTF with linear toe near 0 (slope in [0.0774, 2.275], no singularity at 0)."""
    u = u.clamp(0.0, 1.0)
    return torch.where(
        u <= 0.04045,
        u / 12.92,
        ((u + 0.055) / 1.055).clamp_min(0.0).pow(2.4),
    )


class RawSolver(nn.Module):
    """
    A helper class for optimizing the adversarial input using Adam.

    Arguments:
    - x (torch.Tensor): The initial linear RGGB input tensor in [0, 1].
    - param_space (str): ``"perceptual"`` (C1-smooth sRGB EOTF parameterization, avoids
      dark-region overshoot and 0-point gradient singularity) or ``"linear"``.
    """
    def __init__(self, x, param_space: str = "perceptual"):
        super(RawSolver, self).__init__()
        if param_space not in ("perceptual", "linear"):
            raise ValueError(f"Unsupported param_space: {param_space!r}")
        self.param_space = param_space
        with torch.no_grad():
            init_val = _linear_to_perceptual(x) if param_space == "perceptual" else x.clone()
        params = init_val.clone().requires_grad_(True)
        self.params = nn.Parameter(params)

    def auto_clip(self):
        """
        Clamps the parameter values to their valid domain.
        """
        with torch.no_grad():
            if self.param_space == "perceptual":
                self.params.clamp_(0.0, 1.0)
            else:
                self.params.clamp_(NUMERIC_FLOOR, 1.0)

    def forward(self):
        if self.param_space == "perceptual":
            return _perceptual_to_linear(self.params).clamp(NUMERIC_FLOOR, 1.0)
        return self.params

class AdamPGD():
    """
    Adam-based Projected Gradient Descent (PGD) solver for inverse ISP.

    Arguments:
    - predict (callable): A function or model that converts RAW RGGB input to RGB.
    - loss_fn (callable): The loss function used to calculate the reconstruction loss.
    - lr (float): Peak learning rate for Adam (default: 2.5e-3).
    - nb_iter (int): Total optimization iterations when ``stages`` is None (default: 40).
    - eps_iter (float): Per-element gradient clip ceiling after resolution-invariant scaling (default: 10.0).
    - betas (tuple[float, float]): Adam betas tuned for short-horizon convergence (default: (0.8, 0.95)).
    - warmup_steps (int): Linear warmup steps from 0.2*lr to 1.0*lr at start (default: 3).
    - stages (sequence[tuple[int, float]] | None): Optional explicit ``[(steps, lr), ...]`` milestone stages.
      When None, uses 3-stage 50%/30%/20% schedule with ``(1.0, 0.32, 0.06) * lr``
      (for default ``lr=2.5e-3, nb_iter=40`` -> ``20@2.5e-3, 12@8e-4, 8@1.5e-4``).
    """
    def __init__(
        self,
        predict,
        loss_fn,
        lr=1e-3,
        nb_iter=40,
        eps_iter=10.0,
        betas=(0.8, 0.95),
        warmup_steps=3,
        stages=None,
        param_space="perceptual",
    ):
        self.predict = predict
        self.loss_fn = loss_fn
        self.lr = float(lr)
        self.nb_iter = int(nb_iter)
        self.eps_iter = float(eps_iter)
        self.betas = tuple(betas)
        self.warmup_steps = int(warmup_steps)
        self.stages = list(stages) if stages is not None else None
        self.param_space = str(param_space)

    def _build_lr_table(self) -> tuple[float, list[float]]:
        if self.stages is not None:
            lrs: list[float] = []
            for n_steps, stage_lr in self.stages:
                lrs.extend([float(stage_lr)] * int(n_steps))
            base_lr = float(self.stages[0][1]) if self.stages else self.lr
        else:
            n = max(1, self.nb_iter)
            n1 = max(1, int(round(n * 0.50)))
            n2 = max(0, int(round(n * 0.30)))
            n3 = max(0, n - n1 - n2)
            base_lr = self.lr
            lrs = [base_lr] * n1 + [base_lr * 0.32] * n2 + [base_lr * 0.06] * n3
        wu = min(max(0, self.warmup_steps), len(lrs))
        for i in range(wu):
            lrs[i] = lrs[i] * (0.2 + 0.8 * (i + 1) / wu)
        return base_lr, lrs
        
    def perturb(self, x, gt):
        """
        Optimize the RGGB tensor to match target RGB ``gt``.

        Arguments:
        - x (torch.Tensor): Initial RGGB tensor in [0, 1].
        - gt (torch.Tensor): Target RGB tensor in [0, 1].

        Returns:
        - torch.Tensor: Optimized RGGB tensor in [NUMERIC_FLOOR, 1.0].
        """
        base_lr, lr_table = self._build_lr_table()
        total_iters = len(lr_table)

        x_adv = RawSolver(x, param_space=self.param_space)
        # No weight_decay on image intensities; small eps avoids damping on large resolutions.
        opt = torch.optim.Adam(x_adv.parameters(), lr=base_lr, betas=self.betas, eps=1e-12)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda s: lr_table[min(s, total_iters - 1)] / base_lr
        )
        scale_by_numel = getattr(self.loss_fn, "reduction", "mean") == "mean"
        grad_scale = float(gt.numel()) if scale_by_numel else 1.0
        # Keep per-element clip ceiling generous enough not to turn smooth gradients into signSGD.
        grad_clip = max(float(self.eps_iter), 10.0) if scale_by_numel else float(self.eps_iter)

        for _ in range(total_iters):
            opt.zero_grad(set_to_none=True)
            pred_out = self.predict(x_adv())
            if isinstance(pred_out, (list, tuple)):
                loss = sum(float(w) * self.loss_fn(y, gt) for w, y in pred_out)
            else:
                loss = self.loss_fn(pred_out, gt)
            (loss * grad_scale).backward()

            grad = x_adv.params.grad
            if grad is not None:
                grad.copy_(torch.nan_to_num(grad, nan=0.0, posinf=grad_clip, neginf=-grad_clip))
                torch.nn.utils.clip_grad_value_(x_adv.parameters(), grad_clip)

            opt.step()
            lr_scheduler.step()
            x_adv.auto_clip()
        
        return x_adv().detach()
