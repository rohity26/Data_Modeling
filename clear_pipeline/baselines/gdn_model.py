"""Faithful reimplementation of GDN (Graph Deviation Network, d-ailin/GDN,
arXiv:2106.06947). Ported from models/GDN.py + models/graph_layer.py of the
official repo. Key points confirmed directly from the repo source:

  - Each FEATURE CHANNEL is a graph node (not each timestep). A node's input
    is its own raw window of the last `input_dim` (=slide_win) values.
  - A learned per-node embedding (nn.Embedding(node_num, dim)) builds a
    top-k cosine-similarity graph, RECOMPUTED every forward pass from
    DETACHED embeddings (no gradient flows into the embedding table via the
    graph structure itself -- only via the elementwise gating step later).
  - The GNN layer (GraphLayer, a custom single-head additive-attention
    message-passing layer, no LayerNorm) computes
    alpha_ij = LeakyReLU(a_i.[Wx_i; E_i] + a_j.[Wx_j; E_j]), softmax over
    incoming edges of i, message = alpha_ij * (W x_j), summed (aggr='add').
    Self-loops are removed then re-added, so every node also attends to
    itself.
  - After the GNN layer: BatchNorm1d + ReLU, then an elementwise gate
    `out = gnn_out * embedding(node_id)`, then another BatchNorm1d + ReLU +
    Dropout(0.2), then a single Linear head (out_layer_num=1 default)
    predicting each node's next raw value (next-step forecasting, not
    window reconstruction -- different from TranAD).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax, remove_self_loops, add_self_loops
from torch_geometric.nn.inits import glorot, zeros


class GraphLayer(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=1, concat=False,
                 negative_slope=0.2, dropout=0, bias=True, inter_dim=-1, **kwargs):
        super().__init__(aggr='add', node_dim=0, **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.__alpha__ = None

        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_i = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_j = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_i = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_j = nn.Parameter(torch.Tensor(1, heads, out_channels))
        if bias and concat:
            self.bias = nn.Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.lin.weight)
        glorot(self.att_i); glorot(self.att_j)
        zeros(self.att_em_i); zeros(self.att_em_j)
        zeros(self.bias)

    def forward(self, x, edge_index, embedding, return_attention_weights=False):
        x = self.lin(x)
        x = (x, x)
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x[1].size(self.node_dim))
        out = self.propagate(edge_index, x=x, embedding=embedding, edges=edge_index,
                              return_attention_weights=return_attention_weights)
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        if return_attention_weights:
            alpha, self.__alpha__ = self.__alpha__, None
            return out, (edge_index, alpha)
        return out

    def message(self, x_i, x_j, edge_index_i, size_i, embedding, edges, return_attention_weights):
        x_i = x_i.view(-1, self.heads, self.out_channels)
        x_j = x_j.view(-1, self.heads, self.out_channels)
        embedding_i = embedding[edge_index_i].unsqueeze(1).repeat(1, self.heads, 1)
        embedding_j = embedding[edges[0]].unsqueeze(1).repeat(1, self.heads, 1)
        key_i = torch.cat((x_i, embedding_i), dim=-1)
        key_j = torch.cat((x_j, embedding_j), dim=-1)
        cat_att_i = torch.cat((self.att_i, self.att_em_i), dim=-1)
        cat_att_j = torch.cat((self.att_j, self.att_em_j), dim=-1)
        alpha = (key_i * cat_att_i).sum(-1) + (key_j * cat_att_j).sum(-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, edge_index_i, num_nodes=size_i)
        if return_attention_weights:
            self.__alpha__ = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return x_j * alpha.view(-1, self.heads, 1)


class GNNLayer(nn.Module):
    def __init__(self, in_channel, out_channel, inter_dim=0, heads=1):
        super().__init__()
        self.gnn = GraphLayer(in_channel, out_channel, inter_dim=inter_dim, heads=heads, concat=False)
        self.bn = nn.BatchNorm1d(out_channel)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index, embedding=None):
        out, (new_edge_index, att_weight) = self.gnn(x, edge_index, embedding, return_attention_weights=True)
        out = self.bn(out)
        return self.relu(out)


class OutLayer(nn.Module):
    def __init__(self, in_num, node_num, layer_num, inter_num=512):
        super().__init__()
        modules = []
        for i in range(layer_num):
            if i == layer_num - 1:
                modules.append(nn.Linear(in_num if i == 0 else inter_num, 1))
            else:
                layer_in_num = in_num if i == 0 else inter_num
                modules.append(nn.Linear(layer_in_num, inter_num))
                modules.append(nn.BatchNorm1d(inter_num))
                modules.append(nn.ReLU())
        self.mlp = nn.ModuleList(modules)

    def forward(self, x):
        out = x
        for mod in self.mlp:
            if isinstance(mod, nn.BatchNorm1d):
                out = out.permute(0, 2, 1)
                out = mod(out)
                out = out.permute(0, 2, 1)
            else:
                out = mod(out)
        return out


def get_batch_edge_index(org_edge_index, batch_num, node_num):
    edge_index = org_edge_index.clone().detach()
    edge_num = org_edge_index.shape[1]
    batch_edge_index = edge_index.repeat(1, batch_num).contiguous()
    for i in range(batch_num):
        batch_edge_index[:, i * edge_num:(i + 1) * edge_num] += i * node_num
    return batch_edge_index.long()


class GDN(nn.Module):
    def __init__(self, node_num, dim=64, out_layer_inter_dim=256, input_dim=15,
                 out_layer_num=1, topk=20):
        super().__init__()
        self.node_num = node_num
        self.topk = topk
        self.embedding = nn.Embedding(node_num, dim)
        self.bn_outlayer_in = nn.BatchNorm1d(dim)
        self.gnn_layer = GNNLayer(input_dim, dim, inter_dim=dim + dim, heads=1)
        self.out_layer = OutLayer(dim, node_num, out_layer_num, inter_num=out_layer_inter_dim)
        self.dp = nn.Dropout(0.2)
        self.init_params()

    def init_params(self):
        nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))

    def forward(self, data):
        """data: (B, N, input_dim) float tensor. Returns (B, N) next-value prediction."""
        device = data.device
        batch_num, node_num, _ = data.shape
        x = data.reshape(-1, data.shape[-1]).contiguous()

        all_embeddings = self.embedding(torch.arange(node_num).to(device))
        weights = all_embeddings.detach().clone()
        cos_ji_mat = torch.matmul(weights, weights.T)
        normed_mat = torch.matmul(weights.norm(dim=-1).view(-1, 1), weights.norm(dim=-1).view(1, -1))
        cos_ji_mat = cos_ji_mat / (normed_mat + 1e-10)
        topk_num = min(self.topk, node_num)
        topk_indices_ji = torch.topk(cos_ji_mat, topk_num, dim=-1)[1]

        gated_i = torch.arange(node_num).unsqueeze(1).repeat(1, topk_num).flatten().to(device).unsqueeze(0)
        gated_j = topk_indices_ji.flatten().unsqueeze(0)
        gated_edge_index = torch.cat((gated_j, gated_i), dim=0)
        batch_gated_edge_index = get_batch_edge_index(gated_edge_index, batch_num, node_num).to(device)

        batched_embeddings = all_embeddings.repeat(batch_num, 1)
        gcn_out = self.gnn_layer(x, batch_gated_edge_index, embedding=batched_embeddings)

        x = gcn_out.view(batch_num, node_num, -1)
        out = torch.mul(x, all_embeddings)
        out = out.permute(0, 2, 1)
        out = F.relu(self.bn_outlayer_in(out))
        out = out.permute(0, 2, 1)
        out = self.dp(out)
        out = self.out_layer(out)
        return out.view(-1, node_num)
