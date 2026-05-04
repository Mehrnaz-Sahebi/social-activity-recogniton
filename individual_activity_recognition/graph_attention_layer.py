import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.5):
        super().__init__()

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)

        self.leakyrelu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        """
        h: [N_nodes, feat_dim]
        """

        Wh = self.W(h)  # [N, out_dim]
        N = Wh.size(0)

        # compute pairwise combinations
        Wh_i = Wh.unsqueeze(1).repeat(1, N, 1)
        Wh_j = Wh.unsqueeze(0).repeat(N, 1, 1)

        e = self.leakyrelu(
            self.a(torch.cat([Wh_i, Wh_j], dim=-1))
        ).squeeze(-1)   # [N,N]

        attention = F.softmax(e, dim=1)
        attention = self.dropout(attention)

        h_prime = torch.matmul(attention, Wh)

        return h_prime
