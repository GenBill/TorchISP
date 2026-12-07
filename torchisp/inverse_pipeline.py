import torch
import torch.nn as nn
from torchisp.attacker.pgd import TargetLinfPGD
from torchisp.attacker.adampgd import AdamPGD
from torchisp import RGB2RGGB

class InvISP(nn.Module):
    """
    Inverse ISP Pipeline

    This class takes an RGB image and reconstructs the original RGGB RAW data using an adversarial optimization approach.
    The optimization starts from a initialized RGGB input, iteratively adjusted using the AdamPGD method.

    Arguments:
    - loss_fn (callable): Loss function used to calculate the adversarial loss.
    - rggb2rgb (callable): Function to convert RGGB to RGB.
    - lr (float): Learning rate for the AdamPGD optimizer (default: 1e-4).
    - nb_iter (int): Number of iterations for the AdamPGD optimization (default: 1000).
    - eps_iter (float): Maximum perturbation step for each iteration (default: 4/255).
    - device (str): Device to run the computations on (default: 'cuda').
    """
    def __init__(
        self,
        loss_fn,
        rggb2rgb,
        lr=1e-3,
        nb_iter=40,
        eps_iter=10.0,
        device='cuda',
        whitelevel=65535,
        blacklevel=4096,
        betas=(0.8, 0.95),
        warmup_steps=3,
        stages=None,
        param_space='perceptual',
        fallback_l1_thresh=0.025,
        fallback_outlier_frac=0.05,
        fallback_lr=3e-4,
        fallback_nb_iter=150,
    ) -> None:
        super(InvISP, self).__init__()
        self.device = device
        self.whitelevel = whitelevel
        self.blacklevel = blacklevel
        self.nb_iter = nb_iter
        self.lr = lr
        self.eps_iter = eps_iter
        self.loss_fn = loss_fn
        self.rggb2rgb = rggb2rgb

        # Align initial WB gains with forward predictor if available; use fixed RGGB phase.
        r_gain, b_gain = 2.0, 2.0
        isp_obj = getattr(getattr(rggb2rgb, "_display", None), "_isp", rggb2rgb)
        if getattr(isp_obj, "r_gain", None) is not None and getattr(isp_obj, "b_gain", None) is not None:
            r_gain = float(isp_obj.r_gain)
            b_gain = float(isp_obj.b_gain)
        self.rgb2rggb_init = RGB2RGGB(rgb_gain=(r_gain, 1.0, b_gain), device=self.device, fixed_phase=True)
        
        # AdamPGD optimizes in [0,1] RGGB; ISP must not run normalize() on that tensor again.
        # If predictor exposes ``forward_branches``, use weighted multi-demosaic ensemble loss.
        if hasattr(self.rggb2rgb, "forward_branches"):
            def predict_no_norm(x):
                return self.rggb2rgb.forward_branches(x, apply_normalize=False)
        else:
            def predict_no_norm(x):
                return self.rggb2rgb(x, apply_normalize=False)
        self._predict_no_norm = predict_no_norm
        self.fallback_l1_thresh = fallback_l1_thresh
        self.fallback_outlier_frac = fallback_outlier_frac
        self.attacker = AdamPGD(
            predict=predict_no_norm,
            loss_fn=self.loss_fn,
            lr=self.lr,
            nb_iter=self.nb_iter,
            eps_iter=self.eps_iter,
            betas=betas,
            warmup_steps=warmup_steps,
            stages=stages,
            param_space=param_space,
        )
        self.fallback_attacker = None
        if fallback_nb_iter and int(fallback_nb_iter) > 0 and (
            fallback_l1_thresh is not None or fallback_outlier_frac is not None
        ):
            self.fallback_attacker = AdamPGD(
                predict=predict_no_norm,
                loss_fn=self.loss_fn,
                lr=float(fallback_lr),
                nb_iter=int(fallback_nb_iter),
                eps_iter=self.eps_iter,
                betas=betas,
                warmup_steps=max(5, int(warmup_steps)),
                stages=None,
                param_space=param_space,
            )
        # self.attacker = TargetLinfPGD(predict=self.rggb2rgb, loss_fn=self.loss_fn, nb_iter=self.nb_iter, eps_iter=self.eps_iter)

    def normalize(self, rggb):
        return (rggb - self.blacklevel) / (self.whitelevel - self.blacklevel)
    
    def denormalize(self, rggb):
        return rggb * (self.whitelevel - self.blacklevel) + self.blacklevel
    
    def _eval_primary_metrics(self, rggb_01, rgb_gt):
        with torch.no_grad():
            pred_out = self._predict_no_norm(rggb_01)
            pred_primary = pred_out[0][1] if isinstance(pred_out, (list, tuple)) else pred_out
            diff = (pred_primary - rgb_gt).abs()
            l1 = float(diff.mean().item())
            outlier_frac = float((diff.amax(dim=1) > 0.15).float().mean().item())
        return l1, outlier_frac

    def forward(self, rgb):
        """
        Reconstruct the RGGB RAW image from an RGB image using the inverse ISP.

        Arguments:
        - rgb (torch.Tensor): RGB image tensor, assumed to be in range [0, 1].

        Returns:
        - torch.Tensor: Reconstructed RGGB RAW tensor.
        """
        with torch.no_grad():
            rggb_init = self.rgb2rggb_init(rgb)
        
        # Optimize RGGB from fixed-phase analytical initialization
        rggb_optimized = self.attacker.perturb(rggb_init, rgb)

        # Conservative fallback when reconstruction error or localized outliers remain high
        if self.fallback_attacker is not None:
            l1, outlier_frac = self._eval_primary_metrics(rggb_optimized, rgb)
            need_fb = (
                (self.fallback_l1_thresh is not None and l1 > self.fallback_l1_thresh)
                or (self.fallback_outlier_frac is not None and outlier_frac > self.fallback_outlier_frac)
            )
            if need_fb:
                rggb_fb = self.fallback_attacker.perturb(rggb_init, rgb)
                l1_fb, out_fb = self._eval_primary_metrics(rggb_fb, rgb)
                if l1_fb < l1 or (l1_fb <= l1 * 1.02 and out_fb < outlier_frac):
                    rggb_optimized = rggb_fb

        rggb_optimized = self.denormalize(rggb_optimized)
        
        return rggb_optimized

# Example usage
if __name__ == "__main__":
    loss_fn = nn.MSELoss()

    def rggb2rgb(x, apply_normalize=False):  # signature matches ISP for InvISP inner predict
        return x
    
    lr = 1e-4
    nb_iter = 1000
    eps_iter = 2/255
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = InvISP(loss_fn=loss_fn, rggb2rgb=rggb2rgb, lr=lr, nb_iter=nb_iter, eps_iter=eps_iter, device=device, whitelevel=65535, blacklevel=4096)
    
    # Placeholder RGB image tensor with batch size of 1
    rgb_image = torch.rand((1, 3, 256, 256), device=device)
    
    rggb_output = model(rgb_image)
    print(rggb_output.shape)  # Expected output shape: (1, 4, 128, 128) for RGGB output
