import torch
import torch.nn as nn
import dgl.function as fn
from dgl.nn.pytorch import edge_softmax, GATConv
from modules.utils import stack_batch_graph


class GAT(nn.Module):
    def __init__(self,
                 g,
                 num_layers,
                 in_dim,
                 num_hidden,
                 num_classes,
                 heads,
                 activation,
                 feat_drop,
                 attn_drop,
                 negative_slope,
                 residual):
        super(GAT, self).__init__()
        self.g = g
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = activation
        # input projection (no residual)
        self.gat_layers.append(GATConv(
            in_dim, num_hidden, heads,
            feat_drop, attn_drop, negative_slope, False, self.activation))
        # hidden layers
        for l in range(1, num_layers):
            # due to multi-head, the in_dim = num_hidden * num_heads
            self.gat_layers.append(GATConv(
                num_hidden * heads, num_hidden, heads,
                feat_drop, attn_drop, negative_slope, residual, self.activation))
        # output projection
        self.gat_layers.append(GATConv(
            num_hidden * heads, num_classes, heads,
            feat_drop, attn_drop, negative_slope, residual, None))

    def forward(self, inputs, keep=-1):
        h = inputs
        if h.shape[0] != self.g.number_of_nodes():
            g = stack_batch_graph(inputs, self.g)
        else:
            g = self.g
        for l in range(self.num_layers):
            h = self.gat_layers[l](g, h).flatten(1)
            if l == keep:
                keep_layer_res = h
        # output projection
        logits = self.gat_layers[-1](g, h).mean(1)

        if keep == -1:
            return logits
        else: 
            return logits, keep_layer_res

    def reset_parameters(self):
        for layer in self.gat_layers:
            layer.reset_parameters()
