import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

class PersonFeatureExtractor(nn.Module):
    def __init__(self, roi_size=5, feat4_dim=1024, feat5_dim=2048, heads=4, dropout=0.5, alpha=1):
        super().__init__()

        self.roi_size = roi_size
        self.feat4_dim = feat4_dim
        self.feat5_dim = feat5_dim
        self.alpha = alpha                   # ✅ new scaling hyperparameter
        self.dropout = nn.Dropout(dropout)

        # ------------------------------------------------------------
        # 1️⃣  Custom Self‑Attention  (Q,K = 1/8, V = 1×)
        # ------------------------------------------------------------
        proj_qk_dim = feat4_dim // 8         # ✅ reduced 1/8 projection
        self.q_proj = nn.Linear(feat4_dim, proj_qk_dim)
        self.k_proj = nn.Linear(feat4_dim, proj_qk_dim)
        self.v_proj = nn.Linear(feat4_dim, feat4_dim)

        self.attn_softmax = nn.Softmax(dim=-1)
        self.pos_embed = nn.Parameter(torch.randn(1, roi_size * roi_size, feat4_dim))

        self.norm1 = nn.LayerNorm(feat4_dim)
        self.norm2 = nn.LayerNorm(feat4_dim)

        # ------------------------------------------------------------
        # 2️⃣  MLP with α–scaled residual and dropout=0.5
        # ------------------------------------------------------------
        self.mlp = nn.Sequential(
            nn.Linear(feat4_dim, feat4_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim * 2, feat4_dim),
            nn.Dropout(dropout),
        )

        # ------------------------------------------------------------
        # 3️⃣  Context projection (pooled version safe on memory)
        # ------------------------------------------------------------
        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),
        )

        # (Cross‑attention module will stay as is for now)
        self.cross_attn = nn.MultiheadAttention(embed_dim=feat4_dim, num_heads=heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(feat4_dim)

    def forward(self, f4, c5, boxes):
        B = f4.size(0)
        feature_map_h, feature_map_w = f4.shape[-2:]
        img_h, img_w = 480, 720  # <-- actual frame size

        # correct spatial scale for I3D Mixed_4f
        spatial_scale = feature_map_w / img_w  # 14 / 720 ≈ 0.0194

        roi_list = []
        for b_idx, per_img_boxes in enumerate(boxes):
            if per_img_boxes.numel() == 0:
                continue

            # no manual scaling or clamping
            batch_col = torch.full(
                (per_img_boxes.size(0), 1),
                b_idx,
                device=per_img_boxes.device
            )
            roi_list.append(torch.cat([batch_col, per_img_boxes], dim=1))

        if len(roi_list) == 0:
            return torch.empty(0, self.feat4_dim, device=f4.device)

        rois = torch.cat(roi_list, dim=0)  # [total_people, 5]

        # ROIAlign now handles scaling internally
        roi_feats = roi_align(
            f4,
            rois,
            output_size=(self.roi_size, self.roi_size),  # e.g., (5, 5)
            spatial_scale=spatial_scale,
            aligned=True,
        )  # [persons, 1024, 5, 5]


        tokens = roi_feats.flatten(2).permute(0, 2, 1)
        # tokens = tokens + self.pos_embed

        # ==============================================================
        # ✅ (2) Manual Self‑Attention with Q,K,V projections
        # ==============================================================
        Q = self.q_proj(tokens)                   # [N,25,128]
        K = self.k_proj(tokens)                   # [N,25,128]
        V = self.v_proj(tokens)                   # [N,25,1024]

        # attention weights → (Q*Kᵀ)/sqrt(d)
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)
        attn_weights = self.attn_softmax(attn_scores)
        attn_weights = self.dropout(attn_weights)

        attn_out = torch.bmm(attn_weights, V)     # [N,25,1024]

        # α scaling on residual
        x = self.norm1(tokens + self.alpha * attn_out)  # ✅ scaled residual

        mlp_out = self.mlp(x)
        tokens_out = self.norm2(x + self.alpha * mlp_out)  # ✅ scaled MLP residual
        tokens_out = self.dropout(tokens_out)

        person_feats = tokens_out.mean(dim=1)     # [N,1024]

        # ==============================================================
        # (3) Global Context pooling  (unchanged except dropout)
        # ==============================================================
        g = c5.mean(dim=[2, 3, 4])                # [B,2048]
        global_ctx = self.context_proj(g)         # [B,1024]
        batch_indices = rois[:, 0].long()
        g_expanded = global_ctx[batch_indices]    # [N,1024]

        # ==============================================================
        # (4) Output fused features (currently just ctx match)
        # ==============================================================

        return person_feats + g_expanded# [N,1024]
