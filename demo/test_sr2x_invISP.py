import argparse
import torch
import torch.nn as nn
from torchvision.utils import save_image

from torchisp import ISP, InvISP, SR2xInvISP
from torchisp.dataloader import RGBLoader, save_raw4_as_bayer


def main():
    parser = argparse.ArgumentParser(description="2x SR + RAW InvISP demo")
    parser.add_argument("--rgb", default="rawdata/lsdir_1000.png", help="Input RGB image path")
    parser.add_argument("--hat-weights", default=None, help="Path to HAT_SRx2 .pth weights (uses bicubic if omitted)")
    parser.add_argument("--out-raw", default="outputs/lsdir_1000_sr2x.raw", help="Output 2x Bayer RAW path")
    parser.add_argument("--out-rgb", default="outputs/lsdir_1000_sr2x_render.png", help="Output rendered RGB path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rgb_img = RGBLoader()(args.rgb).to(args.device)

    rggb2rgb = ISP(device=args.device, whitelevel=65535, blacklevel=4096)
    rggb2rgb.r_gain, rggb2rgb.b_gain = 2.0, 2.0

    inv_isp = InvISP(
        nn.L1Loss(),
        rggb2rgb,
        device=args.device,
        lr=2.5e-3,
        nb_iter=40,
        eps_iter=10.0,
        whitelevel=65535,
        blacklevel=4096,
        param_space="linear",
        fallback_l1_thresh=None,
        fallback_outlier_frac=None,
        fallback_nb_iter=0,
    )

    if args.hat_weights is not None:
        sr_inv = SR2xInvISP(inv_isp, hat_weights_path=args.hat_weights, align_mode="lowf")
    else:
        sr_inv = SR2xInvISP(inv_isp, sr_mode="bicubic", align_mode="lowf")

    raw4_2x, sr_rgb = sr_inv(rgb_img, return_sr_rgb=True)
    print("Input RGB:", tuple(rgb_img.shape), "-> SR RGB:", tuple(sr_rgb.shape), "-> 2x RAW4:", tuple(raw4_2x.shape))

    rgb_render = rggb2rgb(raw4_2x)
    save_image(rgb_render, args.out_rgb)
    save_raw4_as_bayer(raw4_2x, args.out_raw)


if __name__ == "__main__":
    main()
