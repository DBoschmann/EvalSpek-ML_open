import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import pytorch_lightning as pl
from _01_base_nn import BaseLightningModule
from _04_dataloader_class import load_spectra_data
from torchvision.models import MobileNet_V3_Small_Weights


# You may need to install pyts for GADF
from pyts.image import GramianAngularField

class CustomNet(BaseLightningModule):
    def __init__(self, 
                 backbone='mobilenet_v3_small', 
                 crop_start=0, crop_end=0, 
                 rebin_factor=1,  
                 fc_dims=[256, 128], 
                 output_dim=56, 
                 lr=1e-3, 
                 **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.crop_start = crop_start
        self.crop_end = crop_end
        self.rebin_factor = rebin_factor
        self.gadf_size = (2**14 - (crop_start + crop_end)) // rebin_factor
        self.output_dim = output_dim

        # Choose backbone
        if backbone == 'mobilenet_v3_small':
            self.backbone = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
            backbone_out = self.backbone.classifier[0].in_features
        elif backbone == 'inception_v3':
            self.backbone = models.inception_v3(pretrained=True, aux_logits=False)
            backbone_out = self.backbone.fc.in_features
        elif backbone == 'nasnetmobile':
            # NASNetMobile is not in torchvision; you may need keras2onnx or timm
            import timm
            self.backbone = timm.create_model('nasnetamobile', pretrained=True)
            backbone_out = self.backbone.num_features
        else:
            raise ValueError("Unknown backbone")

        # Replace classifier head with identity
        if hasattr(self.backbone, 'classifier'):
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            self.backbone.fc = nn.Identity()
        else:
            self.backbone.head = nn.Identity()

        # 1x1 Conv to get 3 channels
        self.conv1x1 = nn.Conv2d(1, 3, kernel_size=1)

        # Fully connected layers
        fc_layers = []
        in_dim = backbone_out
        for dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, dim))
            fc_layers.append(nn.ReLU())
            in_dim = dim
        fc_layers.append(nn.Linear(in_dim, output_dim))
        self.fc = nn.Sequential(*fc_layers)

        # For CAM
        self.cam_weights = None

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args
        ----
        x : Tensor
            Shape (B, 1, L) or (B, L) where B = batch size, L = #bins.

        Returns
        -------
        Tensor
            GADF images with shape (B, 1, L', L'),
            where L' is the length after crop+rebin.
        """
        # ---------- 1. Ensure shape (B, L) ----------
        if x.dim() == 3 and x.shape[1] == 1:
            x = x.squeeze(1)

        # ---------- 2. Crop ----------
        if self.crop_start or self.crop_end:
            x = x[:, self.crop_start : x.shape[1] - self.crop_end]

        # ---------- 3. Re-bin ----------
        if self.rebin_factor > 1:
            n_bins = x.shape[1] // self.rebin_factor
            x = x[:, : n_bins * self.rebin_factor]                      # trim excess
            x = x.view(x.size(0), n_bins, self.rebin_factor).sum(2)     # sum-pool

        # ---------- 4. Normalise to [-1, 1] (pyts default) ----------
        xmin = x.amin(dim=1, keepdim=True)
        xmax = x.amax(dim=1, keepdim=True)
        x_norm = (x - xmin) / (xmax - xmin + 1e-8)      # [0,1]
        x_norm = x_norm * 2.0 - 1.0                     # [-1,1]
        x_norm = x_norm.clamp_(-0.999999, 0.999999)     # avoid NaNs in acos

        # ---------- 5. Angle encoding ----------
        phi = torch.acos(x_norm)                        # (B, L')

        # ---------- 6. Gramian Angular Difference Field ----------
        #   GADF[i,j] = sin(phi_i - phi_j)
        phi_i = phi.unsqueeze(2)                        # (B, L', 1)
        phi_j = phi.unsqueeze(1)                        # (B, 1,  L')
        gadf = torch.sin(phi_i - phi_j)                 # (B, L', L')

        # ---------- 7. Add channel dim ----------
        return gadf.unsqueeze(1)                        # (B, 1, L', L')

    def forward(self, x):
        # x: (batch, bins)
        x = self.preprocess(x)
        x = self.conv1x1(x)  # (batch, 3, H, W)
        features = self.backbone(x)
        out = self.fc(features)
        out = torch.sigmoid(out) * 100  # Output between 0 and 100
        return out

    def loss_fn(self, y_hat, y):
        # y_hat: [batch, 56]
        # y: [batch, 2, 56] -> y[:,0,:] is target, y[:,1,:] is scale
        target = y[:, 0, :]           # [batch, 56]
        scale = y[:, 1, :]            # [batch, 56]
        # Avoid division by zero
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        # Compute scaled MSE
        loss = F.mse_loss(y_hat ,target)
        return loss

    # --- CAM functionality ---
    def get_cam(self, x):
        # Forward hook to get feature maps and weights
        x = self.preprocess(x)
        x = self.conv1x1(x)
        # Assume last conv layer is self.backbone.features[-1]
        fmap = None
        def hook_fn(m, inp, outp):
            nonlocal fmap
            fmap = outp.detach()
        handle = self.backbone.features[-1].register_forward_hook(hook_fn)
        features = self.backbone(x)
        handle.remove()
        # Get weights from the first FC layer
        weights = self.fc[0].weight.detach()
        # Compute CAM
        cam = torch.einsum('oc,bcxy->boxy', weights, fmap)
        return cam

# Example usage:
if __name__ == "__main__":
    data_loader = load_spectra_data('sc', 'all')
    model = CustomNet(backbone='mobilenet_v3_small', crop_start=128, crop_end=2048, rebin_factor=8)
    model.setup_trainer_and_data(data_loader=data_loader, max_epochs=500)
    model.start_training()