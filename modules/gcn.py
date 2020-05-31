import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import stack_batch_graph
from dgl.nn.pytorch import GraphConv

class GCN_class(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 dropout):
        super(GCN_class, self).__init__()
        self.g = g
        self.GCN = GCN(
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 dropout=dropout )

    def forward(self, features):
        g = stack_batch_graph( features ,self.g )
        return F.log_softmax(self.GCN(g,features),dim=1)
    
    def reset_parameters(self):
        self.GCN.reset_parameters()

class GCN_reg(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 dropout):
        super(GCN_reg, self).__init__()
        self.g = g
        self.GCN = GCN(
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 dropout=dropout )

    def forward(self, features):
        g = stack_batch_graph( features ,self.g )
        return self.GCN(g,features)
    
    def reset_parameters(self):
        self.GCN.reset_parameters()

class GCN(nn.Module):
    def __init__(self,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 dropout=0.5):
        super(GCN, self).__init__()
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        # input layer
        self.layers.append(GraphConv(in_feats, n_hidden, activation=nn.ReLU()))
        self.bns.append( nn.BatchNorm1d(n_hidden) )
        # hidden layers
        for _ in range(n_layers - 1):
            self.layers.append(GraphConv(n_hidden, n_hidden, activation=nn.ReLU()))
            self.bns.append( nn.BatchNorm1d(n_hidden) )
        # output layer
        self.layers.append(GraphConv(n_hidden, n_classes))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, g, features):
        h = features
        h = h.squeeze(2)
        for i, layer in enumerate(self.layers):
            h = layer(g, h)
            if i < len(self.layers)-1:
                h = self.dropout(h)
                h = self.bns[i](h)
        return h
    
    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
