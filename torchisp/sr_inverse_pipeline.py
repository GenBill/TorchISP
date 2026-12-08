"""2x Super-Resolution + RAW Inverse ISP pipeline (``SR2xInvISP``).

Upsamples an input RGB image by 2x (using HAT 2x, a custom SR callable/module,
or bicubic interpolation), applies low-frequency brightness alignment + 0/255
clip restoration so the 2x RGB preserves tone and highlight/shadow plateaus
without suppressing SR detail, and then runs ``InvISP`` to synthesize 2x RGGB
RAW (or optionally downsampled / chroma-blended 1x RGGB RAW).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchisp.sr.alignment import (
    area_align_2x,
    clip_restore_2x,
    downsample_rggb_2x,
    hybrid_blend_1x_raw,
    lowfreq_align_2x,
    quantize_8bit,
    verify_clip_restore_2x,
)
from torchisp.sr.hat import load_hat_sr2x, tiled_sr2x


class SR2xInvISP(nn.Module):
    """Run 2x RGB super-resolution + alignment before RAW ``InvISP``.

    Pipeline:
        ``RGB (B, 3, H, W)``
        -> 2x SR (HAT 2x with feathered tiling, custom callable, or bicubic)
        -> optional 8-bit quantization
        -> alignment (``'lowf'`` low-frequency alignment + 0/255 clip restoration,
           ``'area'`` POCS area alignment, or ``'none'``)
        -> optional 8-bit quantization
        -> ``InvISP`` -> 2x RGGB RAW ``(B, 4, H, W)`` (Bayer ``2H x 2W``)
        -> optional 2x->1x RGGB downsampling ``(B, 4, H/2, W/2)``

    Arguments:
        inv_isp (InvISP): Configured ``InvISP`` instance used to invert the 2x RGB.
        sr_model (callable | nn.Module | None): Custom 2x SR model mapping
            ``(B, 3, H, W) -> (B, 3, 2H, 2W)``. If None, ``hat_weights_path`` is
            loaded when provided, or ``sr_mode='bicubic'`` can be used.
        hat_weights_path (str | Path | None): Optional path to HAT 2x weights
            (``.pth``). Loaded via ``load_hat_sr2x`` when ``sr_model`` is None.
        hat_cfg (dict | None): Optional overrides for ``HAT_SRX2_DEFAULT_CFG``.
        sr_mode (str): Fallback mode when neither ``sr_model`` nor
            ``hat_weights_path`` is provided: ``'hat'`` (requires weights) or
            ``'bicubic'``.
        use_tiling (bool): Whether to run ``sr_model`` through feathered
            ``tiled_sr2x`` (default: True for HAT / nn.Module, ignored for bicubic).
        tile (int): Tile size in LR pixels for ``tiled_sr2x`` (default: 192).
        overlap (int): Tile overlap in LR pixels for ``tiled_sr2x`` (default: 32).
        pad_multiple (int): Tile spatial padding multiple (default: 16 for HAT).
        align_mode (str): ``'lowf'`` (default, low-frequency alignment + clip
            restore), ``'area'`` (POCS), or ``'none'``.
        align_sigma (float): Gaussian sigma in LR pixels for ``align_mode='lowf'``
            (default: 1.5).
        align_iters (int | None): Alignment iterations (defaults to 3 for ``'lowf'``,
            60 for ``'area'``).
        restore_clip (bool): Restore exact 0 and 1 (0/255) 2x2 child blocks from
            the LR input (default: True).
        quantize_8bit (bool): Round SR output before and after alignment to the
            8-bit grid ``k / 255`` (default: True, matching M15 / HF-SR2x).
        verify_clip_restore (bool): Raise ``RuntimeError`` if any 0/255 LR pixel
            fails exact 2x2 child restoration (default: False).
    """

    def __init__(
        self,
        inv_isp,
        sr_model=None,
        *,
        hat_weights_path=None,
        hat_cfg=None,
        sr_mode: str = "hat",
        use_tiling: bool = True,
        tile: int = 192,
        overlap: int = 32,
        pad_multiple: int = 16,
        align_mode: str = "lowf",
        align_sigma: float = 1.5,
        align_iters: int | None = None,
        restore_clip: bool = True,
        quantize_8bit: bool = True,
        verify_clip_restore: bool = False,
    ) -> None:
        super().__init__()
        self.inv_isp = inv_isp
        self.device = getattr(inv_isp, "device", "cuda")
        self.sr_mode = str(sr_mode).lower()
        self.use_tiling = bool(use_tiling)
        self.tile = int(tile)
        self.overlap = int(overlap)
        self.pad_multiple = int(pad_multiple)

        align_mode = str(align_mode).lower()
        if align_mode not in ("lowf", "area", "none"):
            raise ValueError(
                f"Unsupported align_mode: {align_mode!r}. Expected 'lowf', 'area', or 'none'."
            )
        self.align_mode = align_mode
        self.align_sigma = float(align_sigma)
        self.align_iters = align_iters
        self.restore_clip = bool(restore_clip)
        self.quantize_8bit = bool(quantize_8bit)
        self.verify_clip_restore = bool(verify_clip_restore)

        if sr_model is not None:
            self.sr_model = sr_model
        elif hat_weights_path is not None:
            self.sr_model = load_hat_sr2x(hat_weights_path, device=self.device, cfg=hat_cfg)
        elif self.sr_mode == "bicubic":
            self.sr_model = None
        else:
            raise ValueError(
                "Provide `sr_model`, `hat_weights_path`, or set `sr_mode='bicubic'`."
            )

    @torch.no_grad()
    def upsample_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        """Upsample ``rgb`` ``(B, 3, H, W)`` in ``[0, 1]`` by 2x and apply alignment."""
        if rgb.dim() != 4 or rgb.shape[1] != 3:
            raise ValueError(f"Expected 4D RGB tensor (B, 3, H, W), got {tuple(rgb.shape)}")

        if self.sr_model is None:
            sr = F.interpolate(rgb, scale_factor=2, mode="bicubic", align_corners=False)
        elif self.use_tiling:
            sr = tiled_sr2x(
                self.sr_model,
                rgb,
                tile=self.tile,
                overlap=self.overlap,
                scale=2,
                pad_multiple=self.pad_multiple,
            )
        else:
            sr = self.sr_model(rgb)

        if self.quantize_8bit:
            sr = quantize_8bit(sr)
        else:
            sr = sr.clamp(0.0, 1.0)

        if self.align_mode == "lowf":
            iters = 3 if self.align_iters is None else int(self.align_iters)
            sr = lowfreq_align_2x(
                sr,
                rgb,
                sigma=self.align_sigma,
                iters=iters,
                restore_clip=self.restore_clip,
            )
        elif self.align_mode == "area":
            iters = 60 if self.align_iters is None else int(self.align_iters)
            sr = area_align_2x(
                sr,
                rgb,
                iters=iters,
                restore_clip=self.restore_clip,
            )
        elif self.restore_clip:
            sr = clip_restore_2x(sr, rgb)

        if self.quantize_8bit:
            sr = quantize_8bit(sr)
        else:
            sr = sr.clamp(0.0, 1.0)

        if not bool(torch.isfinite(sr).all()):
            raise RuntimeError("Non-finite values produced during 2x SR upsampling/alignment.")
        if self.verify_clip_restore:
            verify_clip_restore_2x(sr, rgb)

        return sr

    def forward(
        self,
        rgb: torch.Tensor,
        *,
        return_sr_rgb: bool = False,
        downsample_1x: bool = False,
    ):
        """Run 2x SR + alignment + RAW InvISP.

        Args:
            rgb: Input RGB tensor in ``[0, 1]`` of shape ``(B, 3, H, W)``.
            return_sr_rgb: If True, return ``(raw4, sr_rgb)`` instead of ``raw4``.
            downsample_1x: If True, downsample the resulting 2x RGGB RAW back to
                1x RGGB ``(B, 4, H/2, W/2)`` via equal-weight 2x2 same-color
                averaging above ``inv_isp.blacklevel``. Note: ``H`` and ``W``
                must be even when ``downsample_1x=True``.

        Returns:
            ``raw4`` (shape ``(B, 4, H, W)`` for 2x RAW, or ``(B, 4, H/2, W/2)``
            when ``downsample_1x=True``), or ``(raw4, sr_rgb)`` if ``return_sr_rgb=True``.
        """
        sr_rgb = self.upsample_rgb(rgb)
        raw4_2x = self.inv_isp(sr_rgb)
        if downsample_1x:
            if rgb.shape[-2] % 2 != 0 or rgb.shape[-1] % 2 != 0:
                raise ValueError(
                    f"downsample_1x=True requires even H and W, got {tuple(rgb.shape[-2:])}."
                )
            raw4 = downsample_rggb_2x(raw4_2x, blacklevel=self.inv_isp.blacklevel)
        else:
            raw4 = raw4_2x

        if return_sr_rgb:
            return raw4, sr_rgb
        return raw4

    def invert_hybrid_1x(
        self,
        rgb: torch.Tensor,
        raw4_1x: torch.Tensor | None = None,
        *,
        tau: float = 0.02,
        k: float = 1.5,
        sigma: float = 8.0,
        window: int = 31,
    ) -> dict:
        """Compute 2x SR InvISP RAW and chroma-mask-blended 1x hybrid RAW.

        Useful for high-frequency aliasing textures where 1x InvISP suffers
        chroma moire while 2x SR InvISP downsampled to 1x removes aliasing.

        Returns:
            Dict with keys ``'raw4_2x'``, ``'raw4_1x'``, ``'raw4_hybrid'``,
            ``'sr_rgb'``, ``'mask'``, and ``'stats'``.
        """
        _, _, h, w = rgb.shape
        h2, w2 = h - (h % 2), w - (w % 2)
        rgb_even = rgb[:, :, :h2, :w2].contiguous()

        raw4_2x, sr_rgb = self.forward(rgb_even, return_sr_rgb=True, downsample_1x=False)
        if raw4_1x is None:
            raw4_1x = self.inv_isp(rgb_even)

        raw4_hybrid, mask, stats = hybrid_blend_1x_raw(
            raw4_1x,
            raw4_2x,
            rgb_even,
            self.inv_isp.rggb2rgb,
            blacklevel=self.inv_isp.blacklevel,
            whitelevel=self.inv_isp.whitelevel,
            tau=tau,
            k=k,
            sigma=sigma,
            window=window,
        )
        return {
            "raw4_2x": raw4_2x,
            "raw4_1x": raw4_1x,
            "raw4_hybrid": raw4_hybrid,
            "sr_rgb": sr_rgb,
            "mask": mask,
            "stats": stats,
        }
