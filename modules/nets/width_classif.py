import torch
import torch.nn as nn 
import torch.nn.functional as F


# class WidthClassif(nn.Module):
#     """
#         MLP module for CSD width estimation
#     """
#     def __init__(self, in_feats, hidden_size, layers, dropout=0.4):
#         super(WidthClassif, self).__init__()

#         self.lin1 = nn.Linear(in_feats, hidden_size)
#         self.bn1 = nn.BatchNorm1d(hidden_size)

#         self.lins = nn.ModuleList()
#         self.bs = nn.ModuleList()

#         self.num_layers = layers
#         self.dropout = dropout

#         for i in range(self.num_layers - 1):
#             self.lins.append(nn.Linear(hidden_size, hidden_size))
#             self.bs.append(nn.BatchNorm1d(hidden_size))

#         self.lin_fin = nn.Linear(hidden_size, 13)


#     def forward(self, h, *args, **kwargs):
#         """
#         h: input tensor
#         """

#         x = h
#         if len(x.shape) > 2:
#             x = torch.reshape(x, (x.shape[0], -1)) if x.shape[2] != 1 else x.squeeze(2)

        
#         x = F.dropout(F.relu(self.bn1(self.lin1(x))), p=self.dropout, training=self.training)
#         for i in range(self.num_layers - 1):
#             residual = x
#             x = F.dropout(F.relu(self.bs[i](self.lins[i](x))), p=self.dropout, training=self.training)
#             x += residual

#         return self.lin_fin(x) # cross_entropy

#     def reset_parameters(self):
#         self.lin1.reset_parameters()
#         self.bn1.reset_parameters()
#         self.lin_fin.reset_parameters()
#         for i in range(self.num_layers-1):
#             self.bns[i].reset_parameters()
#             self.lins[i].reset_parameters()      


class WidthClassif(nn.Module):
    def __init__(self, in_feats, hidden_size, layers, dropout=0.4):
        super(WidthClassif, self).__init__()

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.num_layers = layers

        self.layers.append(nn.Linear(in_feats, hidden_size))
        self.norms.append(nn.LayerNorm(hidden_size))
        self.dropouts.append(nn.Dropout(dropout))

        for i in range(self.num_layers - 1):
            out_feats = max(hidden_size // (2 ** i), 32)
            self.layers.append(nn.Linear(hidden_size, out_feats))
            self.norms.append(nn.LayerNorm(out_feats))
            self.dropouts.append(nn.Dropout(dropout))
            hidden_size = out_feats
        
        self.lin_fin = nn.Linear(hidden_size, 100)
        self.activation = nn.GELU()


    
    def forward(self, h, *args, **kwargs):
        x = h
        if len(x.shape) > 2:
            x = torch.reshape(x, (x.shape[0], -1)) if x.shape[2] != 1 else x.squeeze(2)

        residuals = []
        for i in range(self.num_layers):
            residuals.append(x)
            x = self.layers[i](x)
            x = self.norms[i](x)
            x = self.activation(x)
            x = self.dropouts[i](x)
            if i > 0:
                x += residuals[i - 2]

        return self.lin_fin(x)
