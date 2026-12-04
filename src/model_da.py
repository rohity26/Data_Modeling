"""Decoupled attention dimension d_a (Table 8 experiment).

Identical to TopoAR / CalibratedTopoAR except the attention inner dimension d_a is
set separately from the entity-embedding dimension:
  - token encoders, LSTM, LayerNorms and decoders keep width `embed_dim` (32);
  - Q, K_CU, K_DU, V_CU, V_DU project embed_dim -> attn_dim (d_a);
  - attention scale is 1/sqrt(d_a);
  - the context vector s (size d_a) is mapped back to embed_dim by W_O before the LSTM.
With attn_dim == embed_dim and use_out_proj=False this reproduces TopoAR exactly.
"""
import math
import torch
import torch.nn as nn

from model_calibrated import CalibratedTopoAR


class DecoupledAttnTopoAR(CalibratedTopoAR):
    def __init__(self, cu_dim: int, du_dim: int, embed_dim: int = 32,
                 attn_dim: int = 8, use_out_proj: bool = True):
        super().__init__(cu_dim, du_dim, embed_dim)
        self.da = attn_dim
        self.Q = nn.Linear(embed_dim, attn_dim, bias=False)
        self.K_CU = nn.Linear(embed_dim, attn_dim, bias=False)
        self.K_DU = nn.Linear(embed_dim, attn_dim, bias=False)
        self.V_CU = nn.Linear(embed_dim, attn_dim, bias=False)
        self.V_DU = nn.Linear(embed_dim, attn_dim, bias=False)
        self.W_O = nn.Linear(attn_dim, embed_dim, bias=False) if use_out_proj else nn.Identity()

    def step(self, cu_tok, du_tok, h, c):
        B, N, _ = du_tok.shape
        scale = 1.0 / math.sqrt(self.da)

        q = self.Q(h)                                               # (B, d_a)
        K_cu = self.K_CU(cu_tok)                                    # (B, d_a)
        K_du = self.K_DU(du_tok)                                    # (B, N, d_a)
        V_cu = self.V_CU(cu_tok)
        V_du = self.V_DU(du_tok)

        score_cu = (q * K_cu).sum(dim=-1, keepdim=True) * scale
        score_du = torch.einsum("bd,bnd->bn", q, K_du) * scale
        alpha = torch.softmax(torch.cat([score_cu, score_du], dim=1), dim=-1)

        s = alpha[:, 0:1] * V_cu + (alpha[:, 1:].unsqueeze(-1) * V_du).sum(dim=1)   # (B, d_a)
        s = self.W_O(s)                                             # (B, embed_dim)

        h_new, c_new = self.lstm(s, (h, c))
        h_norm = self.LN_h(h_new)

        cu_hat = self.D_CU(torch.cat([h_norm, cu_tok], dim=-1))
        h_norm_b = h_norm.unsqueeze(1).expand(-1, N, -1)
        du_hat = self.D_DU(torch.cat([h_norm_b, du_tok], dim=-1))
        return cu_hat, du_hat, h_new, c_new, alpha
