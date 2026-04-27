import torch
import torch.nn as nn
from torchvision.ops import roi_align

class PersonFeatureExtractor(nn.Module):
    def __init__(self, roi_size=5, feat4_dim=1024, feat5_dim=2048, heads=8):
        super().__init__()

        self.roi_size = roi_size
        self.feat4_dim = feat4_dim
        self.feat5_dim = feat5_dim

        # === Self-Attention for ROI (4f) ===
        self.attn = nn.MultiheadAttention(
            embed_dim=feat4_dim,
            num_heads=heads,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(feat4_dim)
        self.norm2 = nn.LayerNorm(feat4_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat4_dim, feat4_dim * 2),
            nn.GELU(),
            nn.Linear(feat4_dim * 2, feat4_dim),
        )

        # === Reduce 5c (2048) to match 4f dim (1024) ===
        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim * 16 * 7 * 7, feat4_dim * 2),
            nn.GELU(),
            nn.Linear(feat4_dim * 2, feat4_dim)
        )

        # === Cross-attention: person queries, 5c context as key/value ===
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
        boxes: list of length B,
               each item: (N_i,4)
        """

        B = f4.size(0)

        # --------------------------------------------------------------
        # 0. Build batched ROI tensor
        # --------------------------------------------------------------
        spatial_scale = 14 / 224.0
        roi_list = []

        for b_idx, per_image_boxes in enumerate(boxes):
            if per_image_boxes.numel() == 0:
                continue

            scaled = per_image_boxes * spatial_scale

            batch_col = torch.full((scaled.size(0), 1), b_idx, device=scaled.device)
            roi_list.append(torch.cat([batch_col, scaled], dim=1))

        if len(roi_list) == 0:
            return torch.empty(0, self.feat4_dim, device=f4.device)

        rois = torch.cat(roi_list, dim=0)  # [total_people, 5]
        total_people = rois.size(0)

        # --------------------------------------------------------------
        # 1. ROI Align on 4f
        # --------------------------------------------------------------
        roi_feats = roi_align(
            f4,  # [B,1024,14,14]
            rois,  # [total_people,5]
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0,
            aligned=True,
        )  # → [total_people, 1024, 5, 5]

        # Flatten → tokens (per person ROI)
        tokens = roi_feats.flatten(2).permute(0, 2, 1)  # [total_people, 25, 1024]

        # --------------------------------------------------------------
        # 2. Self-attention within each ROI
        # --------------------------------------------------------------
        attn_out, _ = self.attn(tokens, tokens, tokens)
        x = self.norm1(tokens + attn_out)

        mlp_out = self.mlp(x)
        tokens_out = self.norm2(x + mlp_out)

        # Pool spatial tokens → person feature vector
        person_feats = tokens_out.mean(dim=1)  # [total_people,1024]

        # --------------------------------------------------------------
        # 3. Global context from c5
        # --------------------------------------------------------------
        # c5: [B,2048,16,7,7]
        c5_flat = c5.flatten(1)  # [B,2048*16*7*7]
        global_ctx = self.context_proj(c5_flat)  # [B,1024]

        # Map each person to the global context of its own image
        batch_indices = rois[:, 0].long()  # [total_people]
        global_expanded = global_ctx[batch_indices]  # [total_people,1024]

        # --------------------------------------------------------------
        # 4. Cross‑attention: person queries attend to global 5c context
        # --------------------------------------------------------------
        # # Q = person feature
        # # K,V = global context
        # q = person_feats.unsqueeze(1)  # [total_people,1,1024]
        # k = global_expanded.unsqueeze(1)  # [total_people,1,1024]
        # v = global_expanded.unsqueeze(1)  # [total_people,1,1024]
        #
        # updated, _ = self.cross_attn(q, k, v)  # [total_people,1,1024]
        #
        # # Residual + norm
        # updated = self.cross_norm(
        #     person_feats + updated.squeeze(1)
        # )  # [total_people,1024]
        updated = global_expanded
        # --------------------------------------------------------------
        # 5. Output fused person features
        # --------------------------------------------------------------
        return updated

