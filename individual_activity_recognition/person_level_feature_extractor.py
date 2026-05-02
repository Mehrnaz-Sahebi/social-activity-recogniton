import torch
import torch.nn as nn
from torchvision.ops import roi_align


class PersonFeatureExtractor(nn.Module):
    def __init__(self, roi_size=5, feat4_dim=1024, feat5_dim=2048, heads=4, dropout=0.4):
        super().__init__()

        self.roi_size = roi_size
        self.feat4_dim = feat4_dim
        self.feat5_dim = feat5_dim

        # ------------------------------------------------------------
        # 1. Self‑Attention inside ROI (tokens = 5×5 = 25 tokens)
        # ------------------------------------------------------------
        self.attn = nn.MultiheadAttention(
            embed_dim=feat4_dim,
            num_heads=heads,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(feat4_dim)
        self.norm2 = nn.LayerNorm(feat4_dim)
        self.dropout = nn.Dropout(dropout)  # <<<<<<<<<<<<<< Added here!

        self.mlp = nn.Sequential(
            nn.Linear(feat4_dim, feat4_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),              # <<<<<<<<<<<< After activation
            nn.Linear(feat4_dim * 2, feat4_dim),
            nn.Dropout(dropout),              # <<<<<<<<<<<< After output
        )

        # ------------------------------------------------------------
        # 2. Global 5c context (SAFE version: pooled BEFORE linear)
        # ------------------------------------------------------------
        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),              # <<<<<<<<<<< Add dropout here
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),              # <<<<<<<<<<< Add dropout here
        )

        # ------------------------------------------------------------
        # 3. Cross‑attention (person queries, global ctx keys/values)
        # ------------------------------------------------------------
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat4_dim,
            num_heads=heads,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(feat4_dim)

    def forward(self, f4, c5, boxes):
        """
        f4:  [B,1024,14,14]
        c5:  [B,2048,16,7,7]
        boxes: list of B tensors, each is (Ni,4)
        """

        B = f4.size(0)

        # ==============================================================
        # (0) Build batched ROIs   [total_people,5]
        # ==============================================================
        spatial_scale = 14 / 224.0
        roi_list = []

        for b_idx, per_img_boxes in enumerate(boxes):
            if per_img_boxes.numel() == 0:
                continue

            scaled = per_img_boxes * spatial_scale
            scaled = scaled.clamp(0, 14)  # prevent ROIAlign crashes

            batch_col = torch.full(
                (scaled.size(0), 1),
                b_idx,
                device=scaled.device
            )

            roi_list.append(torch.cat([batch_col, scaled], dim=1))

        if len(roi_list) == 0:
            return torch.empty(0, self.feat4_dim, device=f4.device)

        rois = torch.cat(roi_list, dim=0)  # [total_people,5]
        total_people = rois.size(0)

        # ==============================================================
        # (1) ROIAlign on 4f
        # ==============================================================
        roi_feats = roi_align(
            f4,               # [B,1024,14,14]
            rois,             # [total_people,5]
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0,
            aligned=True,
        )                     # → [total_people,1024,5,5]

        # → Flatten to tokens per ROI
        tokens = roi_feats.flatten(2).permute(0, 2, 1)  # [people,25,1024]

        # ==============================================================
        # (2) Self‑attention inside each ROI
        # ==============================================================
        attn_out, _ = self.attn(tokens, tokens, tokens)
        x = self.norm1(tokens + attn_out)

        mlp_out = self.mlp(x)
        tokens_out = self.norm2(x + mlp_out)

        tokens_out = self.dropout(tokens_out)           # <<<<<<< Regularize tokens

        # Pool all tokens → person feature
        person_feats = tokens_out.mean(dim=1)  # [people,1024]

        # ==============================================================
        # (3) Global context from c5 (SAFE version)
        # ==============================================================
        # c5: [B,2048,16,7,7]
        # temporal + spatial pooling reduces to [B,2048]
        g = c5.mean(dim=[2, 3, 4])  # [B,2048]

        global_ctx = self.context_proj(g)  # [B,1024]

        # match each person to its image's global context
        batch_indices = rois[:, 0].long()
        g_expanded = global_ctx[batch_indices]  # [people,1024]


        # ==============================================================
        # (4) Cross‑attention: person_feats query, global ctx key/value
        # ==============================================================
        # q = person_feats.unsqueeze(1)    # [people,1,1024]
        # k = g_expanded.unsqueeze(1)      # [people,1,1024]
        # v = g_expanded.unsqueeze(1)
        #
        # updated, _ = self.cross_attn(q, k, v)   # [people,1,1024]
        # updated = self.cross_norm(person_feats + updated.squeeze(1))

        # ==============================================================
        # (5) Output fused person features
        # ==============================================================
        updated = g_expanded
        return updated
