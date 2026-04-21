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
        f4: [1024,14,14]
        c5: [2048,16,7,7]
        boxes: [N_persons,4]
        """
        # --------------------------------------------------------------
        # 1. ROI Align on 4f  →  tokens
        # --------------------------------------------------------------
        f4 = f4.unsqueeze(0)  # [1,1024,14,14]

        spatial_scale = 14 / 224.0
        scaled_boxes = boxes * spatial_scale
        indices = torch.zeros((scaled_boxes.size(0),1), device=scaled_boxes.device)
        rois = torch.cat((indices, scaled_boxes), dim=1)

        roi_feats = roi_align(f4, rois,
                              output_size=(self.roi_size,self.roi_size),
                              spatial_scale=1.0,
                              aligned=True)

        # Flatten ROI → tokens
        tokens = roi_feats.flatten(2).permute(0,2,1)    # [N,25,1024]

        # --------------------------------------------------------------
        # 2. Intra‑ROI self‑attention (spatial reasoning)
        # --------------------------------------------------------------
        attn_out,_ = self.attn(tokens, tokens, tokens)
        x = self.norm1(tokens + attn_out)

        mlp_out = self.mlp(x)
        tokens_out = self.norm2(x + mlp_out)            # [N,25,1024]

        # pool → person vector
        person_feats = tokens_out.mean(dim=1)           # [N,1024]

        # --------------------------------------------------------------
        # 3. Prepare global 5c temporal context vector
        # --------------------------------------------------------------
        # c5: [2048,16,7,7] → flatten
        g = c5.flatten().unsqueeze(0)                   # [1, 2048*16*7*7]
        g = self.context_proj(g)                        # [1,1024]

        # Repeat for each person
        global_context = g.repeat(person_feats.size(0), 1)     # [N,1024]

        # --------------------------------------------------------------
        # 4. Cross‑attention: person queries attend to global 5c
        # --------------------------------------------------------------
        # Make them sequence length=1 tokens: [N,1,1024]
        # q = person_feats.unsqueeze(1)
        # k = global_context.unsqueeze(1)
        # v = global_context.unsqueeze(1)
        #
        # updated,_ = self.cross_attn(q, k, v)            # [N,1,1024]
        #
        # updated = self.cross_norm(person_feats + updated.squeeze(1))  # [N,1024]
        updated = global_context
        # --------------------------------------------------------------
        # 5. Output fused person features
        # --------------------------------------------------------------
        return updated
