import torch
import torch.nn as nn
import torch.nn.functional as F

import conf


class GroupGATLayer(nn.Module):
    """
    Real Graph Attention Network (GAT) layer, complete graph over all persons.
    Uses the original GAT formulation: e_ij = LeakyReLU(a^T [W h_i || W h_j])
    Input/output: [N_total, feat_dim]
    """
    def __init__(self, feat_dim=1024, num_heads=conf.NUM_GAT_HEADS, dropout=conf.DROPOUT, negative_slope=0.2):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads

        # W: shared linear transform per head
        self.W = nn.Linear(feat_dim, feat_dim, bias=False)

        # a: attention vector per head, split into a_src and a_dst
        # so that a^T [Wh_i || Wh_j] = a_src^T Wh_i + a_dst^T Wh_j
        self.a_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, x, batch_indices):
        """
        Args:
            x:             [N_total, feat_dim]
            batch_indices: [N_total]  (used only to mask cross-batch edges)
        Returns:
            [N_total, feat_dim]
        """
        N = x.size(0)
        H, D = self.num_heads, self.head_dim

        # Wh: [N, H, D]
        Wh = self.W(x).view(N, H, D)

        # e_ij = LeakyReLU(a_src^T Wh_i + a_dst^T Wh_j)
        # scores_src: [N, H], scores_dst: [N, H]
        scores_src = torch.einsum('nhd,hd->nh', Wh, self.a_src)  # [N, H]
        scores_dst = torch.einsum('nhd,hd->nh', Wh, self.a_dst)  # [N, H]

        # e: [H, N, N]  e[h,i,j] = scores_src[i,h] + scores_dst[j,h]
        e = scores_src.transpose(0, 1).unsqueeze(2) + scores_dst.transpose(0, 1).unsqueeze(1)
        e = self.leaky_relu(e)

        # Only mask cross-batch (different samples in the batch), graph is complete within a sample
        mask = (batch_indices.unsqueeze(0) != batch_indices.unsqueeze(1))  # [N, N] True=blocked
        e = e.masked_fill(mask.unsqueeze(0), float('-inf'))

        attn = F.softmax(e, dim=-1)          # [H, N, N]
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropout(attn)

        # Aggregate: [H, N, D]
        Wh_t = Wh.transpose(0, 1)            # [H, N, D]
        out = torch.bmm(attn, Wh_t)          # [H, N, D]
        out = out.transpose(0, 1).contiguous().view(N, -1)  # [N, feat_dim]
        out = self.out_proj(out)

        return self.norm(x + out)
