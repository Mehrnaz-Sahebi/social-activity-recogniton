import torch
import torch.nn as nn
from pytorchvideo.models.hub import i3d_r50  # Pretrained I3D (ResNet‑50 backbone)

class I3DFeatureExtractor(nn.Module):
    """o
    Extracts:
      - deep spatio‑temporal features from final conv layer (Mixed‑5c)
      - fine spatio‑temporal features from intermediate layer (Mixed‑4f)
      - automatically selects temporally‑centered frame from Mixed‑4f
    """
    def __init__(self, pretrained=True):
        super().__init__()

        # Load I3D pretrained on Kinetics‑400
        self.backbone = i3d_r50(pretrained=pretrained)

        # We will hook into two layers:
        #   - Mixed 4f  (intermediate)
        #   - Mixed 5c  (final conv block)
        self._register_hooks()

        self.feat_4f = None
        self.feat_5c = None

    def _register_hooks(self):
        """
        Register forward hooks to capture:
          - mixed_4f output
          - mixed_5c output
        """
        def hook_4f(module, input, output):
            self.feat_4f = output  # shape: (B, C, T, H, W)

        def hook_5c(module, input, output):
            self.feat_5c = output  # deep features

        # Register on the right blocks
        # ignore the ide warning it's wrong
        self.backbone.blocks[4].register_forward_hook(hook_4f)  # Mixed‑4f
        self.backbone.blocks[5].register_forward_hook(hook_5c)  # Mixed‑5c (final)

    def forward(self, x):
        """
        Input: x of shape (B, 3, T, H, W)
        Output:
            deep_features:    Mixed‑5c (B, C5, T/32, H/32, W/32)
            fine_features:    center frame from Mixed‑4f (B, C4, H/16, W/16)
        """
        _ = self.backbone(x)  # triggers hooks

        # Extract center frame index from temporal axis
        B, C4, T4, H4, W4 = self.feat_4f.shape
        center = T4 // 2
        fine_center_frame = self.feat_4f[:, :, center, :, :]  # (B, C4, H4, W4)

        # Return:
        #   - deep spatio‑temporal features (Mixed‑5c)
        #   - intermediate features of single center frame (for ROI Align)
        return fine_center_frame, self.feat_5c, center
