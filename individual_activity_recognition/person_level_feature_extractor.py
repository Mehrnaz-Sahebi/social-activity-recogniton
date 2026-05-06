import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align


class PersonFeatureExtractor(nn.Module):
    def __init__(
        self,
        roi_size=5,
        feat4_dim=1024,
        feat5_dim=2048,
        heads=4,
        dropout=0.5,
        alpha=1.0
    ):
        super().__init__()

        self.roi_size = roi_size
        self.feat4_dim = feat4_dim
        self.feat5_dim = feat5_dim
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)

        # ============================================================
        # 1️⃣  Self-Attention on ROI tokens (single-head manual impl)
        # ============================================================
        proj_qk_dim = feat4_dim // 8                   # projection dim for Q,K (1/8 of input)
        self.q_proj = nn.Linear(feat4_dim, proj_qk_dim)
        self.k_proj = nn.Linear(feat4_dim, proj_qk_dim)
        self.v_proj = nn.Linear(feat4_dim, feat4_dim)

        self.attn_softmax = nn.Softmax(dim=-1)

        # Positional embedding (currently unused)
        self.pos_embed = nn.Parameter(
            torch.randn(1, roi_size * roi_size, feat4_dim)
        )

        # Two normalization layers for attention + MLP blocks
        self.norm1 = nn.LayerNorm(feat4_dim)
        self.norm2 = nn.LayerNorm(feat4_dim)

        # ============================================================
        # 2️⃣  Feed-forward MLP block with α-scaled residuals
        # ============================================================
        self.mlp = nn.Sequential(
            nn.Linear(feat4_dim, feat4_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim * 2, feat4_dim),
            nn.Dropout(dropout),
        )

        # ============================================================
        # 3️⃣  Global Context projection (2048→1024)
        # ============================================================
        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),
        )

        # ============================================================
        # (Optional) Cross‑Attention block for later experiments
        # ============================================================
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat4_dim,
            num_heads=heads,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(feat4_dim)
        # ⚠️ Currently unused in forward(), but kept for future use.


    def forward(self, f4, c5, boxes):
        """
        Args:
            f4: [B, 1024, H, W]  feature map from Mixed_4f (I3D)
            c5: [B, 2048, T, H', W']  global 3D features
            boxes: list of [Ni, 4] tensors, one per image (xyxy coords)
        Returns:
            [TotalPersons, 1024] tensor of per-person fused features
        """
        B, _, Hf, Wf = f4.shape
        img_h, img_w = 100, 100  # ⚙️ change if known precisely
        spatial_scale = Wf / img_w  # ≈ 0.14 for 14x14 @ 100x100 inputs

        # ------------------------------------------------------------
        # Build ROI tensors
        # ------------------------------------------------------------
        roi_list = []
        for b_idx, per_img_boxes in enumerate(boxes):
            if per_img_boxes.numel() == 0:
                continue
            batch_col = torch.full(
                (per_img_boxes.size(0), 1),
                b_idx,
                device=per_img_boxes.device
            )
            roi_list.append(torch.cat([batch_col, per_img_boxes], dim=1))

        if not roi_list:
            return torch.empty(0, self.feat4_dim, device=f4.device)

        rois = torch.cat(roi_list, dim=0)  # [N_total, 5]

        # ------------------------------------------------------------
        # ROIAlign → fixed spatial crops for each person
        # ------------------------------------------------------------
        roi_feats = roi_align(
            f4,
            rois,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=spatial_scale,
            aligned=True,
        )  # [N_total, 1024, 5, 5]

        # ------------------------------------------------------------
        # Tokenize spatial patches
        # ------------------------------------------------------------
        tokens = roi_feats.flatten(2).permute(0, 2, 1)  # [N, 25, 1024]

        # Optional positional encoding (currently disabled)
        # tokens = tokens + self.pos_embed

        # ============================================================
        # Self-Attention block
        # ============================================================
        Q = self.q_proj(tokens)
        K = self.k_proj(tokens)
        V = self.v_proj(tokens)

        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)
        attn_weights = self.attn_softmax(attn_scores)
        attn_weights = self.dropout(attn_weights)

        attn_out = torch.bmm(attn_weights, V)

        # α-scaled residual connection
        x = self.norm1(tokens + self.alpha * attn_out)

        # ------------------------------------------------------------
        # Feed-forward + residual
        # ------------------------------------------------------------
        mlp_out = self.mlp(x)
        tokens_out = self.norm2(x + self.alpha * mlp_out)
        tokens_out = self.dropout(tokens_out)

        # Token pooling (mean across 25 tokens)
        person_feats = tokens_out.mean(dim=1)  # [N,1024]

        # ============================================================
        # Global Context pooling
        # ============================================================
        g = c5.mean(dim=[2, 3, 4])      # [B,2048]
        global_ctx = self.context_proj(g)  # [B,1024]
        batch_indices = rois[:, 0].long()
        g_expanded = global_ctx[batch_indices]  # [N,1024]

        # ============================================================
        # Output fused features
        # ============================================================
        # Currently: additive fusion of context
        fused = person_feats

        return fused
