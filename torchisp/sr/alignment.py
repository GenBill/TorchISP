"""Alignment, clip restoration, and 2x/1x RAW utilities for SR2x + InvISP.

Implements the validated 2x SR post-processing and RAW downsampling/blending
helpers:
- ``lowfreq_align_2x``: low-frequency brightness alignment + 0/255 clip restoration
- ``area_align_2x``: POCS exact 2x2 area-consistency alignment + 0/255 clip restoration
- ``clip_restore_2x``: forces 2x2 children of 0/255 LR pixels back to exact 0/1
- ``downsample_rggb_2x``: exact equal-weight 2x2 same-color Bayer downsampling in RGGB space
- ``hybrid_blend_1x_raw``: chroma-error-masked blending of 1x RAW and 2x-downsampled RAW
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def quantize_8bit(x: torch.Tensor) -> torch.Tensor:
    """Round an RGB tensor in [0, 1] to 8-bit grid values ``k / 255``."""
    return (x.clamp(0.0, 1.0) * 255.0).round() / 255.0


def _area_down2(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(x, kernel_size=2, stride=2)


def _nearest_up2(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2, mode="nearest")


def _gaussian_blur_2d(
    x: torch.Tensor,
    sigma: float,
    *,
    pad_mode: str = "reflect",
) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = int(math.ceil(3.0 * float(sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-(coords * coords) / (2.0 * float(sigma) * float(sigma)))
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    k_h = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    k_v = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    out = F.pad(x, (radius, radius, 0, 0), mode=pad_mode)
    out = F.conv2d(out, k_h, groups=channels)
    out = F.pad(out, (0, 0, radius, radius), mode=pad_mode)
    return F.conv2d(out, k_v, groups=channels)


def clip_restore_2x(
    sr: torch.Tensor,
    lr: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Force 2x2 child blocks of clipped LR pixels (0 or 1) back to exact 0 / 1."""
    up_lr = _nearest_up2(lr.to(dtype=sr.dtype, device=sr.device))
    out = torch.where(up_lr >= 1.0 - eps, torch.ones_like(sr), sr)
    out = torch.where(up_lr <= eps, torch.zeros_like(out), out)
    return out


def lowfreq_align_2x(
    sr: torch.Tensor,
    lr: torch.Tensor,
    *,
    sigma: float = 1.5,
    iters: int = 3,
    restore_clip: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Low-frequency brightness alignment + optional 0/255 clip restoration.

    Corrects only low-frequency residual ``gauss_sigma(lr - avg_pool2d(sr, 2))``
    upsampled via bicubic interpolation so high-frequency SR detail is preserved,
    then optionally restores exact 0 and 1 (0/255) plateaus from ``lr``.
    """
    orig_dtype = sr.dtype
    x = sr.double()
    lr_d = lr.double().to(device=x.device)
    for _ in range(int(iters)):
        residual = _gaussian_blur_2d(lr_d - _area_down2(x), sigma, pad_mode="reflect")
        x = x + F.interpolate(residual, scale_factor=2, mode="bicubic", align_corners=False)
    x = x.clamp(0.0, 1.0)
    if restore_clip:
        x = clip_restore_2x(x, lr_d, eps=eps)
    return x.to(dtype=orig_dtype)


def area_align_2x(
    sr: torch.Tensor,
    lr: torch.Tensor,
    *,
    iters: int = 60,
    restore_clip: bool = True,
    eps: float = 1e-9,
) -> torch.Tensor:
    """POCS projection onto ``{x in [0, 1] : avg_pool2d(x, 2) == lr}``."""
    orig_dtype = sr.dtype
    x = sr.double().clamp(0.0, 1.0)
    lr_d = lr.double().to(device=x.device)
    for _ in range(int(iters)):
        x = (x + _nearest_up2(lr_d - _area_down2(x))).clamp(0.0, 1.0)
    if restore_clip:
        x = clip_restore_2x(x, lr_d, eps=eps)
    return x.to(dtype=orig_dtype)


def verify_clip_restore_2x(sr: torch.Tensor, lr: torch.Tensor) -> None:
    """Verify that every 0/255 pixel in ``lr`` maps to exact 0/255 across its 2x2 block in ``sr``."""
    lr8 = (lr.detach().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    sr8 = (sr.detach().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    b, c, h, w = lr8.shape
    groups = sr8.view(b, c, h, 2, w, 2)
    hi_mask = lr8 == 255
    lo_mask = lr8 == 0
    if lo_mask.any() and (groups.amax(dim=(3, 5))[lo_mask] != 0).any():
        raise RuntimeError("0/255 clip restoration check failed for 0-valued LR pixels.")
    if hi_mask.any() and (groups.amin(dim=(3, 5))[hi_mask] != 255).any():
        raise RuntimeError("0/255 clip restoration check failed for 255-valued LR pixels.")


def downsample_rggb_2x(
    raw4_2x: torch.Tensor,
    *,
    blacklevel: float = 4096.0,
) -> torch.Tensor:
    """Downsample 2x packed RGGB RAW ``(B, 4, H, W)`` to 1x ``(B, 4, H/2, W/2)``.

    Equivalent to averaging the 4 same-color pixels within every 4x4 Bayer block
    in linear sensor space above ``blacklevel``.
    """
    if raw4_2x.dim() != 4 or raw4_2x.shape[1] != 4:
        raise ValueError(f"Expected 4D RGGB tensor (B, 4, H, W), got {tuple(raw4_2x.shape)}")
    orig_dtype = raw4_2x.dtype
    x = raw4_2x.double() - float(blacklevel)
    out = F.avg_pool2d(x, kernel_size=2, stride=2) + float(blacklevel)
    return out.to(dtype=orig_dtype)


def _rgb_to_cbcr(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b
    return torch.stack((cb, cr), dim=1)


def _chroma_error_map(pred_rgb: torch.Tensor, target_rgb: torch.Tensor, window: int = 31) -> torch.Tensor:
    diff = (_rgb_to_cbcr(pred_rgb) - _rgb_to_cbcr(target_rgb)).abs().mean(dim=1, keepdim=True)
    pad = window // 2
    return F.avg_pool2d(diff, kernel_size=window, stride=1, padding=pad, count_include_pad=False)


def _predict_rgb_01(rggb2rgb, raw4_01: torch.Tensor) -> torch.Tensor:
    out = rggb2rgb(raw4_01, apply_normalize=False)
    if isinstance(out, (list, tuple)):
        return out[0][1]
    return out


@torch.no_grad()
def hybrid_blend_1x_raw(
    raw4_1x: torch.Tensor,
    raw4_2x: torch.Tensor,
    rgb_1x: torch.Tensor,
    rggb2rgb,
    *,
    blacklevel: float = 4096.0,
    whitelevel: float = 65535.0,
    tau: float = 0.02,
    k: float = 1.5,
    sigma: float = 8.0,
    window: int = 31,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Blend 1x RAW with 2x-downsampled RAW where 1x has high chroma aliasing error.

    Args:
        raw4_1x: 1x RGGB RAW in sensor count range ``[blacklevel, whitelevel]``, shape ``(B, 4, H/2, W/2)``.
        raw4_2x: 2x RGGB RAW in sensor count range, shape ``(B, 4, H, W)``.
        rgb_1x: Target 1x RGB tensor in ``[0, 1]``, shape ``(B, 3, H, W)``.
        rggb2rgb: Forward ISP callable supporting ``(raw4_01, apply_normalize=False)``.
        blacklevel: Sensor black level.
        whitelevel: Sensor white level.
        tau: Minimum chroma error threshold for replacement.
        k: Relative improvement factor required over downsampled 2x RAW.
        sigma: Gaussian feathering sigma (in 1x RGB pixels) for the blend mask.
        window: Local averaging window size (in 1x RGB pixels) for chroma error.

    Returns:
        ``(blended_raw4, mask_rgb, stats)`` where ``blended_raw4`` has shape ``(B, 4, H/2, W/2)``,
        ``mask_rgb`` has shape ``(B, 1, H, W)`` in ``[0, 1]``, and ``stats`` summarizes mask
        coverage and L1 / chroma errors before and after blending.
    """
    raw4_down = downsample_rggb_2x(raw4_2x, blacklevel=blacklevel).to(
        device=raw4_1x.device, dtype=raw4_1x.dtype
    )
    denom = float(whitelevel) - float(blacklevel)
    r1_01 = (raw4_1x - float(blacklevel)) / denom
    rd_01 = (raw4_down - float(blacklevel)) / denom

    h, w = raw4_1x.shape[-2] * 2, raw4_1x.shape[-1] * 2
    tgt = rgb_1x[:, :, :h, :w].to(device=raw4_1x.device, dtype=torch.float32)

    y1 = _predict_rgb_01(rggb2rgb, r1_01.float())
    yd = _predict_rgb_01(rggb2rgb, rd_01.float())

    cerr_1x = _chroma_error_map(y1, tgt, window=window)
    cerr_down = _chroma_error_map(yd, tgt, window=window)

    raw_mask = ((cerr_1x - torch.clamp(float(k) * cerr_down, min=float(tau))) / float(tau)).clamp(0.0, 1.0)
    mask_rgb = _gaussian_blur_2d(raw_mask, sigma, pad_mode="replicate").clamp(0.0, 1.0)

    # Map RGB-resolution blend mask to 4-channel RGGB positions (exact 2x2 subpixel alignment).
    mask_rggb = torch.cat(
        (
            mask_rgb[:, :, 0::2, 0::2],
            mask_rgb[:, :, 0::2, 1::2],
            mask_rgb[:, :, 1::2, 0::2],
            mask_rgb[:, :, 1::2, 1::2],
        ),
        dim=1,
    ).to(dtype=raw4_1x.dtype)

    blended = ((1.0 - mask_rggb) * raw4_1x + mask_rggb * raw4_down).clamp(0.0, float(whitelevel))
    rh_01 = (blended - float(blacklevel)) / denom
    yh = _predict_rgb_01(rggb2rgb, rh_01.float())
    cerr_h = _chroma_error_map(yh, tgt, window=window)

    stats = {
        "mask_area": float((mask_rgb > 0.5).float().mean().item()),
        "mask_mean": float(mask_rgb.mean().item()),
        "l1_1x": float((y1 - tgt).abs().mean().item()),
        "l1_hybrid": float((yh - tgt).abs().mean().item()),
        "cerr_1x": float(cerr_1x.mean().item()),
        "cerr_hybrid": float(cerr_h.mean().item()),
    }
    return blended, mask_rgb, stats
