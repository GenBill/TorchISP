import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchisp import ISP, InvISP, SR2xInvISP
from torchisp.dataloader import raw4_to_uint16_bayer
from torchisp.sr import (
    HAT,
    area_align_2x,
    clip_restore_2x,
    downsample_rggb_2x,
    hybrid_blend_1x_raw,
    lowfreq_align_2x,
    quantize_8bit,
    tiled_sr2x,
    verify_clip_restore_2x,
)


class _BicubicSR2x(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)


class _TinyScale2x(nn.Module):
    """Exact nearest 2x upsampler for verifying feathered tiled_sr2x equivalence."""

    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="nearest")


def test_clip_restore_and_verify():
    torch.manual_seed(0)
    lr = quantize_8bit(torch.rand(1, 3, 8, 8))
    lr[0, 0, 1, 2] = 1.0
    lr[0, 1, 3, 4] = 0.0
    sr = torch.full((1, 3, 16, 16), 0.5)

    restored = clip_restore_2x(sr, lr)
    assert torch.all(restored[0, 0, 2:4, 4:6] == 1.0)
    assert torch.all(restored[0, 1, 6:8, 8:10] == 0.0)
    verify_clip_restore_2x(quantize_8bit(restored), lr)


def test_lowfreq_align_2x_preserves_clip_and_reduces_lowfreq_error():
    torch.manual_seed(1)
    lr = quantize_8bit(torch.rand(1, 3, 16, 16))
    lr[:, :, :2, :2] = 1.0
    lr[:, :, -2:, -2:] = 0.0

    # Simulate an SR output with a brightness bias and sub-white highlights
    sr = (F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False) * 0.9 + 0.05).clamp(0, 1)
    aligned = quantize_8bit(lowfreq_align_2x(sr, lr, sigma=1.5, iters=3))

    assert aligned.shape == (1, 3, 32, 32)
    assert torch.isfinite(aligned).all()
    verify_clip_restore_2x(aligned, lr)

    err_before = (F.avg_pool2d(sr, 2) - lr).abs().mean().item()
    err_after = (F.avg_pool2d(aligned, 2) - lr).abs().mean().item()
    assert err_after < err_before


def test_area_align_2x_exact_area_consistency():
    torch.manual_seed(2)
    lr = torch.rand(1, 3, 12, 12)
    lr[0, 0, 0, 0] = 1.0
    lr[0, 2, 5, 5] = 0.0
    sr = torch.rand(1, 3, 24, 24)

    aligned = area_align_2x(sr, lr, iters=60)
    assert torch.allclose(F.avg_pool2d(aligned, 2), lr, atol=1e-4)
    assert torch.all(aligned[0, 0, 0:2, 0:2] == 1.0)
    assert torch.all(aligned[0, 2, 10:12, 10:12] == 0.0)


def test_tiled_sr2x_matches_full_image_on_various_sizes():
    net = _TinyScale2x()
    torch.manual_seed(3)
    for h, w in [(13, 19), (64, 64), (70, 50)]:
        x = torch.rand(1, 3, h, w)
        full = net(x)
        tiled = tiled_sr2x(net, x, tile=32, overlap=8, scale=2, pad_multiple=16)
        assert tiled.shape == (1, 3, 2 * h, 2 * w)
        assert torch.allclose(tiled, full, atol=1e-5)


def test_hat_pure_pytorch_forward_cpu():
    net = HAT(
        upscale=2,
        in_chans=3,
        img_size=16,
        window_size=4,
        compress_ratio=3,
        squeeze_factor=4,
        conv_scale=0.01,
        overlap_ratio=0.5,
        img_range=1.0,
        depths=[1, 1],
        embed_dim=16,
        num_heads=[2, 2],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    ).eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (1, 3, 32, 32)
    assert torch.isfinite(y).all()


def test_downsample_rggb_2x_matches_bayer_4x4_average():
    torch.manual_seed(4)
    bl = 4096.0
    raw4_2x = torch.rand(1, 4, 16, 16) * (65535.0 - bl) + bl
    raw4_1x = downsample_rggb_2x(raw4_2x, blacklevel=bl)
    assert raw4_1x.shape == (1, 4, 8, 8)

    # Compare against explicit Bayer-plane 4x4 same-color average (gen_hybrid.down_v0)
    b2 = raw4_to_uint16_bayer(raw4_2x, blacklevel=bl, normalized=False).astype(np.float64) - bl
    q = lambda y0, x0: (
        b2[y0::4, x0::4]
        + b2[y0::4, x0 + 2 :: 4]
        + b2[y0 + 2 :: 4, x0::4]
        + b2[y0 + 2 :: 4, x0 + 2 :: 4]
    ) / 4.0
    b1_ref = np.empty((16, 16), dtype=np.float64)
    b1_ref[0::2, 0::2] = q(0, 0)
    b1_ref[0::2, 1::2] = q(0, 1)
    b1_ref[1::2, 0::2] = q(1, 0)
    b1_ref[1::2, 1::2] = q(1, 1)
    b1_ref = np.rint(b1_ref + bl).astype(np.uint16)

    # Round raw4_2x to integer counts first so both operate on identical uint16 Bayer inputs
    raw4_2x_int = raw4_2x.round()
    b1_got = raw4_to_uint16_bayer(
        downsample_rggb_2x(raw4_2x_int, blacklevel=bl), blacklevel=bl, normalized=False
    )
    assert np.array_equal(b1_got, b1_ref)


def test_sr2x_invisp_end_to_end_cpu():
    torch.manual_seed(5)
    isp = ISP(device="cpu", whitelevel=65535, blacklevel=4096)
    isp.r_gain, isp.b_gain = 2.0, 2.0

    inv = InvISP(
        loss_fn=nn.L1Loss(),
        rggb2rgb=isp,
        lr=2.5e-3,
        nb_iter=5,
        device="cpu",
        whitelevel=65535,
        blacklevel=4096,
        param_space="linear",
        fallback_nb_iter=0,
    )
    sr_inv = SR2xInvISP(
        inv,
        sr_model=_BicubicSR2x(),
        use_tiling=True,
        tile=16,
        overlap=4,
        pad_multiple=8,
        align_mode="lowf",
        verify_clip_restore=True,
    )

    rgb = quantize_8bit(torch.rand(1, 3, 16, 16))
    rgb[0, 0, 2, 2] = 1.0
    rgb[0, 1, 4, 4] = 0.0

    raw4_2x, sr_rgb = sr_inv(rgb, return_sr_rgb=True)
    assert sr_rgb.shape == (1, 3, 32, 32)
    assert raw4_2x.shape == (1, 4, 16, 16)
    assert torch.isfinite(raw4_2x).all()

    raw4_1x = sr_inv(rgb, downsample_1x=True)
    assert raw4_1x.shape == (1, 4, 8, 8)
    assert torch.isfinite(raw4_1x).all()


def test_sr2x_invisp_hybrid_1x_cpu():
    torch.manual_seed(6)
    isp = ISP(device="cpu", whitelevel=65535, blacklevel=4096)
    isp.r_gain, isp.b_gain = 2.0, 2.0

    inv = InvISP(
        loss_fn=nn.L1Loss(),
        rggb2rgb=isp,
        lr=2.5e-3,
        nb_iter=4,
        device="cpu",
        whitelevel=65535,
        blacklevel=4096,
        param_space="linear",
        fallback_nb_iter=0,
    )
    sr_inv = SR2xInvISP(inv, sr_mode="bicubic", align_mode="lowf")
    rgb = quantize_8bit(torch.rand(1, 3, 16, 16))

    res = sr_inv.invert_hybrid_1x(rgb, window=7, sigma=2.0)
    assert res["raw4_2x"].shape == (1, 4, 16, 16)
    assert res["raw4_1x"].shape == (1, 4, 8, 8)
    assert res["raw4_hybrid"].shape == (1, 4, 8, 8)
    assert res["mask"].shape == (1, 1, 16, 16)
    assert float(res["mask"].min()) >= 0.0
    assert float(res["mask"].max()) <= 1.0
    for key in ("mask_area", "mask_mean", "l1_1x", "l1_hybrid", "cerr_1x", "cerr_hybrid"):
        assert key in res["stats"]


def test_sr2x_invisp_invalid_args():
    isp = ISP(device="cpu")
    inv = InvISP(nn.L1Loss(), isp, device="cpu", nb_iter=1, fallback_nb_iter=0)
    with pytest.raises(ValueError, match="Provide `sr_model`"):
        SR2xInvISP(inv)
    with pytest.raises(ValueError, match="Unsupported align_mode"):
        SR2xInvISP(inv, sr_mode="bicubic", align_mode="invalid")
