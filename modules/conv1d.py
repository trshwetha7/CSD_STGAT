import torch
import torch.nn as nn 
import torch.nn.functional as F

class conv1d_class(nn.Module):
    def __init__(self,kernel_num1, kernel_num2, window_size,dropout):
        super(conv1d_class,self).__init__()
        assert window_size == 300
        self.conv = conv1d_nn( kernel_num1,kernel_num2, 2, dropout )
    
    def forward(self, x):
        return F.log_softmax(self.conv(x), dim=1)

    def reset_parameters(self):
        self.conv.reset_parameters()

class conv1d_reg(nn.Module):
    def __init__(self,kernel_num1, kernel_num2, window_size,dropout):
        super(conv1d_reg,self).__init__()
        assert window_size == 300
        self.conv = conv1d_nn( kernel_num1,kernel_num2, 1, dropout )
    
    def forward(self, x):
        return self.conv(x)

    def reset_parameters(self):
        self.conv.reset_parameters()

class conv1d_nn(nn.Module):
    def __init__(self,kernel_num1,kernel_num2,out_features,dropout=0.5):
        super(conv1d_nn, self).__init__()
        assert kernel_num1 < kernel_num2
        #Add batch norm and activation
        self.dropout = dropout
        self.conv1 = nn.Conv1d( 1, kernel_num1//2, 50 )
        self.conv2 = nn.Conv1d( kernel_num1//2, kernel_num1, 50 )
        self.pool1 = nn.MaxPool1d( 3, stride=3 )

        self.conv3 = nn.Conv1d( kernel_num1, kernel_num1+(kernel_num2-kernel_num1)//2 , 50 )
        self.conv4 = nn.Conv1d(kernel_num1+(kernel_num2-kernel_num1)//2, kernel_num2, 16)
        self.pool2 = nn.AvgPool1d( 3 )

        self.lin_final_1 = nn.Linear( kernel_num2, kernel_num2 )
        self.lin_final_2 = nn.Linear( kernel_num2, out_features )

    def forward(self,x):
        x = x.transpose(1,2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool1(x)

        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool2(x)
        
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = x.squeeze(2)
        x = self.lin_final_1(x)
        x = F.dropout(F.relu(x),p=self.dropout, training=self.training)
        x = self.lin_final_2(x)
        return x

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.conv3.reset_parameters()
        self.conv4.reset_parameters()
        self.lin_final_1.reset_parameters()
        self.lin_final_2.reset_parameters()





