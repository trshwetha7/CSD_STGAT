import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import stack_batch_graph
from dgl.nn.pytorch import GATConv

class GAT_class(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 heads,
                 dropout,
                 negative_slope,
                 residual):
        super(GAT_class, self).__init__()
        self.g = g
        self.GAT = GAT(
                 n_layers,
                 in_feats,
                 n_hidden,
                 n_classes,
                 [heads]*n_layers,
                 dropout,
                 dropout,
                 negative_slope,
                 residual)

    def forward(self, features):
        g = stack_batch_graph( features ,self.g )
        return F.log_softmax(self.GAT(g,features),dim=1)
    
    def reset_parameters(self):
        self.GAT.reset_parameters()

class GAT_reg(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 heads,
                 dropout,
                 negative_slope,
                 residual):
        super(GAT_reg, self).__init__()
        self.g = g
        self.GAT = GAT(
                 n_layers,
                 in_feats,
                 n_hidden,
                 n_classes,
                 [heads]*n_layers,
                 dropout,
                 dropout,
                 negative_slope,
                 residual)

    def forward(self, features):
        g = stack_batch_graph( features ,self.g )
        return self.GAT(g,features)
    
    def reset_parameters(self):
        self.GAT.reset_parameters()

class GAT(nn.Module):
    def __init__(self,
                 num_layers,
                 in_dim,
                 num_hidden,
                 out_dim,
                 heads,
                 feat_drop,
                 attn_drop,
                 negative_slope,
                 residual):
        super(GAT, self).__init__()
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = torch.nn.LeakyReLU(negative_slope)
        # input projection (no residual)
        self.gat_layers.append(GATConv(
            in_dim, num_hidden, heads[0],
            feat_drop, attn_drop, negative_slope, False, self.activation))
        # hidden layers
        for l in range(1, num_layers):
            # due to multi-head, the in_dim = num_hidden * num_heads
            self.gat_layers.append(GATConv(
                num_hidden * heads[l-1], num_hidden, heads[l],
                feat_drop, attn_drop, negative_slope, residual, self.activation))
        # output projection
        self.gat_layers.append(GATConv(
            num_hidden * heads[-2], out_dim, heads[-1],
            feat_drop, attn_drop, negative_slope, residual, None))

    def forward(self,g, inputs):
        h = inputs.squeeze(2)
        for l in range(self.num_layers):
            h = self.gat_layers[l](g, h).flatten(1)
        # output projection
        logits = self.gat_layers[-1](g, h).mean(1)
        return logits
    
    def reset_parameters(self):
        for l in self.gat_layers:
            l.reset_parameters()
