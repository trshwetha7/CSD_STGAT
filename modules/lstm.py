import torch 
import torch.nn as nn
import torch.nn.functional as F

#Taken from https://github.com/bhpfelix/PyTorch-Time-Series-Classification-Benchmarks/blob/master/MaterialRecognitionModels.ipynb
class LSTM_class(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, dropout, bidirectional, num_classes):
        super(LSTM_class, self).__init__()
        self.arch = 'lstm'
        self.hidden_dim = hidden_dim
        self.num_dir = 2 if bidirectional else 1
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
                input_size=in_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=bidirectional
            )

        self.hidden2label = nn.Sequential(
            nn.Linear(hidden_dim*self.num_dir, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        x = x.transpose(0,1)
        lstm_out, _ = self.lstm(x)
        y  = self.hidden2label(lstm_out[-1])
        return F.log_softmax(y,dim=-1)

    def reset_parameters(self):
        self.lstm.reset_parameters()
        self.hidden2label[0].reset_parameters()
        self.hidden2label[3].reset_parameters()
        self.hidden2label[6].reset_parameters()