"""Wind-dynamic GAT-GRU and its matched comparison variants.

Architecture (shared by all variants):

    x (B, 24, N, 22)
      -> input projection Linear(22 -> d)
      -> spatial block per hour (shared weights across hours):
             h <- LayerNorm(h + Dropout(ELU(GATv2(h, edges_t, w_t))))
      -> GRU(d -> hidden) per node over the 24 hours (shared weights)
      -> Linear(hidden -> 4): scaled residuals for h = 1, 6, 12, 24

graph_mode:
  wind_dynamic     edge attribute w_ij(t) from stage 05 (primary model)
  static_distance  edge attribute exp(-d_ij / lambda), constant
  no_graph         spatial GATv2 branch removed (residual branch = 0);
                   everything else identical (matched-backbone GRU)

GATv2 (Brody et al., 2022) with an edge-attribute term, implemented
densely in PyTorch (N = 41 nodes, E = 204 + 41 self-loops), so no
compiled graph library is needed. Messages flow source -> target along
directed candidate edges; an edge is used at hour t only if both
endpoints have valid inputs at t. Self-loops (attribute 1.0) are always
present so every node can attend to itself.
"""

import torch
from torch import nn
from torch.nn import functional as F


class EdgeGATv2(nn.Module):

    def __init__(self, dim, heads, edge_src, edge_dst, num_nodes,
                 dropout=0.0, negative_slope=0.2):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.num_nodes = num_nodes
        loops = torch.arange(num_nodes)
        src = torch.cat([torch.as_tensor(edge_src), loops])
        dst = torch.cat([torch.as_tensor(edge_dst), loops])
        self.register_buffer("src", src.long(), persistent=False)
        self.register_buffer("dst", dst.long(), persistent=False)
        self.num_real_edges = len(edge_src)
        self.lin_src = nn.Linear(dim, dim, bias=False)
        self.lin_dst = nn.Linear(dim, dim, bias=False)
        self.lin_edge = nn.Linear(1, dim, bias=False)
        self.att = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.out = nn.Linear(dim, dim)
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.att)

    def forward(self, h, edge_attr, edge_ok, return_attention=False):
        """h: (G, N, d); edge_attr, edge_ok: (G, E) for real edges."""
        G, N, d = h.shape
        loops_attr = torch.ones(G, N, device=h.device, dtype=h.dtype)
        loops_ok = torch.ones(G, N, device=h.device, dtype=torch.bool)
        attr = torch.cat([edge_attr, loops_attr], dim=1)        # (G, E')
        ok = torch.cat([edge_ok, loops_ok], dim=1)              # (G, E')

        xs = self.lin_src(h).view(G, N, self.heads, self.head_dim)
        xd = self.lin_dst(h).view(G, N, self.heads, self.head_dim)
        xe = self.lin_edge(attr.unsqueeze(-1)).view(
            G, -1, self.heads, self.head_dim)
        z = F.leaky_relu(xs[:, self.src] + xd[:, self.dst] + xe,
                         self.negative_slope)
        score = (z * self.att).sum(-1)                         # (G,E',H)
        score = score.masked_fill(~ok.unsqueeze(-1), float("-inf"))

        # softmax over incoming edges of each target node, done densely
        # (N = 41) with batched matmuls; equivalent to a scatter softmax.
        dense = torch.full((G, self.heads, N, N), float("-inf"),
                           device=h.device, dtype=h.dtype)
        dense[:, :, self.dst, self.src] = score.permute(0, 2, 1)
        alpha_dense = torch.softmax(dense, dim=-1)       # (G,H,Ndst,Nsrc)
        alpha = alpha_dense[:, :, self.dst, self.src].permute(0, 2, 1)
        agg = torch.matmul(alpha_dense, xs.permute(0, 2, 1, 3))  # (G,H,N,D)
        agg = agg.permute(0, 2, 1, 3)
        out = self.out(agg.reshape(G, N, d) + self.bias)
        if return_attention:
            return out, alpha
        return out


class GATGRU(nn.Module):

    def __init__(self, num_nodes, edge_src, edge_dst, in_features=22,
                 dim=64, heads=4, hidden=64, gru_layers=1, horizons=4,
                 dropout=0.1, graph_mode="wind_dynamic"):
        super().__init__()
        self.graph_mode = graph_mode
        self.input_proj = nn.Linear(in_features, dim)
        self.use_graph = graph_mode != "no_graph"
        if self.use_graph:
            # attention dropout disabled (CPU cost; regularisation is
            # applied by feature dropout after the block and before
            # the heads, identically in every variant)
            self.gat = EdgeGATv2(dim, heads, edge_src, edge_dst,
                                 num_nodes, dropout=0.0)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(dim, hidden, num_layers=gru_layers,
                          batch_first=True,
                          dropout=dropout if gru_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizons)

    def spatial(self, h, edge_attr, edge_ok, return_attention=False):
        B, L, N, d = h.shape
        if not self.use_graph:
            return self.norm(h), None
        flat = h.reshape(B * L, N, d)
        out = self.gat(flat, edge_attr.reshape(B * L, -1),
                       edge_ok.reshape(B * L, -1),
                       return_attention=return_attention)
        alpha = None
        if return_attention:
            out, alpha = out
        out = self.dropout(F.elu(out)).reshape(B, L, N, d)
        return self.norm(h + out), alpha

    def forward(self, x, edge_attr, edge_ok, return_attention=False):
        """x: (B, 24, N, F) -> (B, N, horizons) scaled residuals."""
        B, L, N, _ = x.shape
        h = self.input_proj(x)
        h, alpha = self.spatial(h, edge_attr, edge_ok, return_attention)
        seq = h.permute(0, 2, 1, 3).reshape(B * N, L, -1)
        _, last = self.gru(seq)
        out = self.head(self.dropout(last[-1])).reshape(B, N, -1)
        if return_attention:
            return out, alpha
        return out
