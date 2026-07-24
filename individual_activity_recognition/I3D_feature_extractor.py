import torch
import torch.nn as nn
from pytorchvideo.models.hub import i3d_r50


class I3DFeatureExtractor(nn.Module):
    """
    Extracts:
      • Mixed‑5c deep spatio‑temporal features
      • Mixed‑4f intermediate features (center temporal slice)
    """
    def __init__(self, pretrained=True):
        super().__init__()

        # Pretrained I3D (ResNet‑50 backbone)
        self.backbone = i3d_r50(pretrained=pretrained)
        # for i, b in enumerate(self.backbone.blocks):
        #     print(i, b)
        # Buffers for captured activations
        self.feat_4f = None
        self.feat_5c = None

        self._register_hooks()

    def _register_hooks(self):
        """Attach forward hooks to capture Mixed‑4f and Mixed‑5c."""
        def hook_4f(_, __, output):
            # output: (B, C, T, H, W)
            self.feat_4f = output

        def hook_5c(_, __, output):
            self.feat_5c = output

        self.backbone.blocks[4].register_forward_hook(hook_4f)  # Mixed‑4f
        self.backbone.blocks[5].register_forward_hook(hook_5c)  # Mixed‑5c

    def forward(self, x):
        """
        Args:
            x: (B, 3, T, H, W)

        Returns:
            fine_center_frame: (B, C4, H4, W4) — center frame of Mixed‑4f
            deep_features:     (B, C5, T5, H5, W5) — Mixed‑5c full tensor
            center:            temporal index used
        """
        _ = self.backbone(x)

        # Mixed‑4f should now be populated
        B, C4, T4, H4, W4 = self.feat_4f.shape
        print(self.feat_4f.shape)
        print(self.feat_5c.shape)
        center = T4 // 2
        print(center)
        print(T4)

        fine_center_frame = self.feat_4f[:, :, center, :, :]  # (B, C4, H4, W4)

        return fine_center_frame, self.feat_5c, center
