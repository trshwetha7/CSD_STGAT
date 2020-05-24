import torch
import torch.nn as nn 
import torch.nn.functional as F

class MLP_class(nn.Module):
    def __init__(self, in_feature, hidden_size, num_layers, output_size, dropout=0.5):
        super(MLP_class, self).__init__()
        #MLP treats the sequence as independent features.
        self.MLP = MLP(in_feature, hidden_size, num_layers, output_size, dropout)
    
    def forward(self, x):
        x = self.MLP(x)
        return F.log_softmax(x,dim=1)

    def reset_parameters(self):
        self.MLP.reset_parameters()

class MLP_reg(nn.Module):
    def __init__(self, in_feature, hidden_size, num_layers, output_size, dropout=0.5):
        super(MLP_reg, self).__init__()
        #MLP treats the sequence as independent features.
        self.MLP = MLP(in_feature, hidden_size, num_layers, output_size, dropout)
    
    def forward(self, x):
        return self.MLP(x)

    def reset_parameters(self):
        self.MLP.reset_parameters()

class MLP_pred(nn.Module):
    def __init__(self, in_feature, hidden_size, num_layers, output_size, dropout=0.5):
        super(MLP_pred, self).__init__()
        #MLP treats the sequence as independent features.
        self.MLP = MLP(in_feature, hidden_size, num_layers, output_size, dropout)
    
    def forward(self, x):
        return self.MLP(x)

    def reset_parameters(self):
        self.MLP.reset_parameters()

class MLP(nn.Module):
    def __init__(self, in_feature, hidden_size, num_layers, output_size, dropout=0.5):
        super(MLP, self).__init__()
        #MLP treats the sequence as independent features.
        self.dropout = dropout
        self.lin1 = nn.Linear( in_feature, hidden_size )
        self.bn1 = nn.BatchNorm1d( hidden_size )
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.num_layers = num_layers
        for i in range(num_layers-1):
            self.lins.append( nn.Linear(hidden_size, hidden_size) )
            self.bns.append( nn.BatchNorm1d(hidden_size) )
        self.lin_fin = nn.Linear( hidden_size, output_size )
    
    def forward(self, x):
        x = x.squeeze(2)
        x = F.dropout(F.relu(self.bn1(self.lin1(x))),p=self.dropout,training=self.training)
        for i in range(self.num_layers-1):
            x = F.dropout(F.relu(self.bns[i](self.lins[i](x))),p=self.dropout,training=self.training)
        return self.lin_fin(x)

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.bn1.reset_parameters()
        self.lin_fin.reset_parameters()
        for i in range(self.num_layers-1):
            self.bns[i].reset_parameters()
            self.lins[i].reset_parameters()

class MLP_class(nn.Module):
    def __init__(self, in_feature, hidden_size, num_layers, output_size, dropout=0.5):
        super(MLP_class, self).__init__()
        #MLP treats the sequence as a feature.
        self.dropout = dropout
        self.lin1 = nn.Linear( in_feature, hidden_size )
        self.bn1 = nn.BatchNorm1d( hidden_size )
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.num_layers = num_layers
        for i in range(num_layers-1):
            self.lins.append( nn.Linear(hidden_size, hidden_size) )
            self.bns.append( nn.BatchNorm1d(hidden_size) )
        self.lin_fin = nn.Linear( hidden_size, output_size )
    
    def forward(self, x):
        x = x.squeeze(2)
        x = F.dropout(F.relu(self.bn1(self.lin1(x))),p=self.dropout,training=self.training)
        for i in range(self.num_layers-1):
            x = F.dropout(F.relu(self.bns[i](self.lins[i](x))),p=self.dropout,training=self.training)
        x = self.lin_fin(x)
        return F.log_softmax(x,dim=1)

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.bn1.reset_parameters()
        self.lin_fin.reset_parameters()
        for i in range(self.num_layers-1):
            self.bns[i].reset_parameters()
            self.lins[i].reset_parameters()

class MLP_reg(nn.Module):
    def __init__(self, in_feature, hidden_size, num_layers, output_size, dropout=0.5):
        super(MLP_reg, self).__init__()
        #MLP treats the sequence as a feature.
        self.dropout = dropout
        self.lin1 = nn.Linear( in_feature, hidden_size )
        self.bn1 = nn.BatchNorm1d( hidden_size )
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.num_layers = num_layers
        for i in range(num_layers-1):
            self.lins.append( nn.Linear(hidden_size, hidden_size) )
            self.bns.append( nn.BatchNorm1d(hidden_size) )
        self.lin_fin = nn.Linear( hidden_size, output_size )
    
    def forward(self, x):
        x = x.squeeze(2)
        x = F.dropout(F.relu(self.bn1(self.lin1(x))),p=self.dropout,training=self.training)
        for i in range(self.num_layers-1):
            x = F.dropout(F.relu(self.bns[i](self.lins[i](x))),p=self.dropout,training=self.training)
        return self.lin_fin(x)

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.bn1.reset_parameters()
        self.lin_fin.reset_parameters()
        for i in range(self.num_layers-1):
            self.bns[i].reset_parameters()
            self.lins[i].reset_parameters()