import torch
import torch.nn as nn
import torch.nn.functional as F

import conf


class SocialGATLayer(nn.Module):
    """
    GAT layer over persons, with edges only between persons
    in the same social group inside the same batch sample.
    """
    def __init__(
        self,
        feat_dim=1024,
        num_heads=conf.NUM_GAT_HEADS,
        dropout=conf.DROPOUT,
        negative_slope=0.2,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads

        self.W = nn.Linear(feat_dim, feat_dim, bias=False)

        self.a_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.norm = nn.LayerNorm(feat_dim)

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
        if N == 0:
            return x

        H, D = self.num_heads, self.head_dim

        batch_indices = batch_indices.to(x.device).long()
        group_ids = group_ids.to(x.device).long()

        Wh = self.W(x).view(N, H, D)  # [N, H, D]

        scores_src = torch.einsum("nhd,hd->nh", Wh, self.a_src)  # [N, H]
        scores_dst = torch.einsum("nhd,hd->nh", Wh, self.a_dst)  # [N, H]

        e = scores_src.transpose(0, 1).unsqueeze(2) + scores_dst.transpose(0, 1).unsqueeze(1)
        e = self.leaky_relu(e)  # [H, N, N]

        same_batch = batch_indices.unsqueeze(0) == batch_indices.unsqueeze(1)  # [N, N]
        same_group = group_ids.unsqueeze(0) == group_ids.unsqueeze(1)          # [N, N]
        allowed = same_batch & same_group

        # Keep self-loops so every row has at least one valid edge.
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        allowed = allowed | eye

        e = e.masked_fill(~allowed.unsqueeze(0), float("-inf"))

        attn = F.softmax(e, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropout(attn)

        Wh_t = Wh.transpose(0, 1)  # [H, N, D]
        out = torch.bmm(attn, Wh_t)  # [H, N, D]
        out = out.transpose(0, 1).contiguous().view(N, -1)  # [N, feat_dim]
        out = self.out_proj(out)

        return self.norm(x + out)
