# individual_activity_recognition/group_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupGATLayer(nn.Module):
    """
    Graph Attention over persons, restricted to same-group members.
    Uses dot-product attention instead of concat-MLP to avoid [N,N,2D] tensor.
    Input/output: [N_total, feat_dim]
    """
    def __init__(self, feat_dim=1024, num_heads=4, dropout=0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads

        self.q_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.k_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.v_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.out_proj = nn.Linear(feat_dim, feat_dim, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(feat_dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, batch_indices, group_ids):
        """
        Args:
            x:             [N_total, feat_dim]
            batch_indices: [N_total]
            group_ids:     [N_total]
        Returns:
            [N_total, feat_dim]
        """
        N = x.size(0)
        H, D = self.num_heads, self.head_dim

        # Project
        Q = self.q_proj(x).view(N, H, D).transpose(0, 1)  # [H, N, D]
        K = self.k_proj(x).view(N, H, D).transpose(0, 1)  # [H, N, D]
        V = self.v_proj(x).view(N, H, D).transpose(0, 1)  # [H, N, D]

        # Dot-product scores: [H, N, N]
        scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale  # [H, N, N]

        # Group mask: same (batch, group) => allowed
        group_keys = batch_indices * 100000 + group_ids   # [N]
        mask = (group_keys.unsqueeze(0) != group_keys.unsqueeze(1))  # [N, N] True=blocked
        scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))  # broadcast over H

        attn = F.softmax(scores, dim=-1)                  # [H, N, N]
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropout(attn)

        # Aggregate: [H, N, D]
        out = torch.bmm(attn, V)
        out = out.transpose(0, 1).contiguous().view(N, -1)  # [N, feat_dim]
        out = self.out_proj(out)

        return self.norm(x + out)
