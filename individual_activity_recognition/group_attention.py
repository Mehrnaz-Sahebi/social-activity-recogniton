# individual_activity_recognition/group_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupGATLayer(nn.Module):
    """
    Graph Attention over persons, restricted to same-group members.
    Input/output: [N_total, feat_dim]
    """
    def __init__(self, feat_dim=1024, dropout=0.1):
        super().__init__()
        self.feat_dim = feat_dim

        self.W = nn.Linear(feat_dim, feat_dim, bias=False)
        # attention vector: operates on concatenation of two node features
        self.a = nn.Linear(feat_dim * 2, 1, bias=False)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, x, batch_indices, group_ids):
        """
        Args:
            x:             [N_total, feat_dim]
            batch_indices: [N_total]  — which batch item each person belongs to
            group_ids:     [N_total]  — group_id for each person
        Returns:
            [N_total, feat_dim]  updated features
        """
        N = x.size(0)
        Wx = self.W(x)  # [N, feat_dim]

        # Build group key: (batch_idx, group_id) pair per person
        group_keys = batch_indices * 100000 + group_ids  # unique per (batch, group)

        # Build adjacency mask: same group key = connected
        # [N, N] boolean mask
        mask = (group_keys.unsqueeze(0) == group_keys.unsqueeze(1))  # [N, N]

        # Compute attention scores for all pairs
        # [N, N, feat_dim]
        Wx_i = Wx.unsqueeze(1).expand(N, N, self.feat_dim)  # [N, N, D]
        Wx_j = Wx.unsqueeze(0).expand(N, N, self.feat_dim)  # [N, N, D]

        concat = torch.cat([Wx_i, Wx_j], dim=-1)           # [N, N, 2D]
        e = self.leaky_relu(self.a(concat).squeeze(-1))     # [N, N]

        # Mask out non-group pairs with -inf before softmax
        e = e.masked_fill(~mask, float('-inf'))

        attn = F.softmax(e, dim=-1)                         # [N, N]
        attn = torch.nan_to_num(attn, nan=0.0)             # handle isolated nodes
        attn = self.dropout(attn)

        # Aggregate
        out = torch.bmm(attn.unsqueeze(1), Wx.unsqueeze(0).expand(N, N, self.feat_dim))
        # simpler: matmul
        out = attn @ Wx                                     # [N, feat_dim]

        # Residual + norm
        return self.norm(x + out)
