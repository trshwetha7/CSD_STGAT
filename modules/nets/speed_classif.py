import torch
import torch.nn as nn 
import torch.nn.functional as F


class SpeedClassif(nn.Module):

    def __init__(self, in_feature, hidden_size, num_layers, dropout=0.5):
        super(SpeedClassif, self).__init__()

        self.dropout = dropout
        self.lin1 = nn.Linear( in_feature, hidden_size )
        self.bn1 = nn.BatchNorm1d( hidden_size )
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.num_layers = num_layers

        for i in range(num_layers - 1):
            self.lins.append(nn.Linear(hidden_size, hidden_size))
            self.bns.append(nn.BatchNorm1d(hidden_size))

        self.lin_fin = nn.Linear(hidden_size, 25)

    def forward(self, h, *args, **kwargs):
        """
        h: input tensor
        """
        x = h
        if len(x.shape) > 2:
            if x.shape[2] == 1:
                x = x.squeeze(2)
            else:
                x = torch.reshape(x, (x.shape[0], -1))
        x = F.dropout(F.relu(self.bn1(self.lin1(x))), p=self.dropout, training=self.training)
        for i in range(self.num_layers - 1):
            residual = x
            x = F.dropout(F.relu(self.bns[i](self.lins[i](x))), p=self.dropout, training=self.training)
            x += residual

        return self.lin_fin(x) # cross_entropy
        # return F.log_softmax(self.lin_fin(x), dim=1) # nll_loss

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.bn1.reset_parameters()
        self.lin_fin.reset_parameters()
        for i in range(self.num_layers-1):
            self.bns[i].reset_parameters()
            self.lins[i].reset_parameters()