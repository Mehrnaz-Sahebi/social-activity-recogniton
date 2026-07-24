import torch
import torch.nn as nn
from torchvision.ops import roi_align

import conf


class PersonFeatureExtractor(nn.Module):
    def __init__(
        self,
        use_self_attention,
        roi_size=5,
        feat4_dim=1024,
        dropout=conf.DROPOUT,
        alpha=1.0,
        num_heads = 4
    ):
        super().__init__()

        self.use_self_attention = use_self_attention
        self.roi_size = roi_size
        self.feat4_dim = feat4_dim
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)
        self.num_heads = num_heads

        # Self-Attention Components
        if self.use_self_attention:
            self.head_dim = feat4_dim // num_heads  # 1024 / 4 = 256 per head
            proj_qk_dim = feat4_dim // 8
            self.qk_head_dim = proj_qk_dim // num_heads

            self.q_proj = nn.Linear(feat4_dim, proj_qk_dim)
            self.k_proj = nn.Linear(feat4_dim, proj_qk_dim)
            self.v_proj = nn.Linear(feat4_dim, feat4_dim)
            self.attn_softmax = nn.Softmax(dim=-1)

            self.norm1 = nn.LayerNorm(feat4_dim)

        # feed-forward mlp block
        self.mlp = nn.Sequential(
            nn.Linear(feat4_dim, feat4_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim * 2, feat4_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(feat4_dim)

        # token aggregation
        self.token_attn = nn.Linear(feat4_dim, 1)


    def forward(self, res4, boxes):
        """
        Args:
            res4: [B, 1024, 14, 14]  feature map from res4 (I3D)
            res5: [B, 2048, 8, 7, 7]  global 3D features
            boxes: list of [Ni, 4] tensors, one per image (xyxy coords)
        Returns:
            [TotalPersons, 1024] tensor of per-person fused features
        """
        B, _, Hf, Wf = res4.shape
        img_h, img_w = 100, 100
        spatial_scale = Wf / img_w

        # Prepare RoIs: Add batch index to each box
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
            return torch.empty(0, self.feat4_dim, device=res4.device)

        rois = torch.cat(roi_list, dim=0) # [N_total, 5]

        # ROI Align
        roi_feats = roi_align(
            res4,
            rois,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=spatial_scale,
            aligned=True,
        )  # [N_total, 1024, 5, 5]

        # [N, 1024, 5, 5] → [N, 1024, 25] → [N, 25, 1024]
        tokens = roi_feats.flatten(2).permute(0, 2, 1)


        # Self-Attention block
        if self.use_self_attention:
            N, num_tokens, _ = tokens.shape  # [N, 25, 1024]

            # Project to Q, K, V
            Q = self.q_proj(tokens)
            K = self.k_proj(tokens)
            V = self.v_proj(tokens)

            # Reshape for multi-head: [N, num_tokens, feat] → [N, num_heads, num_tokens, head_dim]
            Q = Q.view(N, num_tokens, self.num_heads, self.qk_head_dim).transpose(1, 2)  # [N, 4, 25, 32]
            K = K.view(N, num_tokens, self.num_heads, self.qk_head_dim).transpose(1, 2)  # [N, 4, 25, 32]
            V = V.view(N, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # [N, 4, 25, 256]

            # Compute attention scores per head
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.qk_head_dim ** 0.5)  # [N, 4, 25, 25]
            attn_weights = self.attn_softmax(attn_scores)
            attn_weights = self.dropout(attn_weights)

            # Apply attention to values
            attn_out = torch.matmul(attn_weights, V)  # [N, 4, 25, 256]

            # Concatenate heads: [N, 4, 25, 256] → [N, 25, 4, 256] → [N, 25, 1024]
            attn_out = attn_out.transpose(1, 2).contiguous().view(N, num_tokens, self.feat4_dim)

            # α-scaled residual connection
            x = self.norm1(tokens + self.alpha * attn_out)
        else:
            x = tokens

        # Feed-forward
        mlp_out = self.mlp(x)
        tokens_out = self.norm2(x + self.alpha * mlp_out)
        tokens_out = self.dropout(tokens_out)

        # Compute attention scores for each token
        attn_scores = self.token_attn(tokens_out)  # [N, 25, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)  # Normalize over tokens

        # Weighted sum to produce final per-person feature
        person_feats = (tokens_out * attn_weights).sum(dim=1)  # [N, 1024]

        batch_indices = rois[:, 0].long()  # [N_total]

        return batch_indices, person_feats
