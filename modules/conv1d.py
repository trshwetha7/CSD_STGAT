# 1D convolution
# author: Chris Liu

import torch
import torch.nn as nn 
import torch.nn.functional as F


class conv1d_class(nn.Module):
    def __init__(self,kernel_num1, kernel_num2, window_size,num_classes, dropout):
        super(conv1d_class,self).__init__()
        assert window_size == 200
        self.conv = conv1d_nn( kernel_num1,kernel_num2,num_classes, dropout )
    
    def forward(self, x):
        return F.log_softmax(self.conv(x), dim=1)

    def reset_parameters(self):
        self.conv.reset_parameters()


class conv1d_nn(nn.Module):
    def __init__(self,kernel_num1,kernel_num2,out_features,dropout=0.5):
        super(conv1d_nn, self).__init__()
        assert kernel_num1 < kernel_num2
        self.dropout = dropout
        self.conv1 = nn.Conv1d( 1, kernel_num1//2, 10 )
        self.conv2 = nn.Conv1d( kernel_num1//2, kernel_num1, 10 )
        self.pool1 = nn.MaxPool1d( 4, stride=4 )

        self.conv3 = nn.Conv1d( kernel_num1, kernel_num1+(kernel_num2-kernel_num1)//2 , 10 )
        self.conv4 = nn.Conv1d(kernel_num1+(kernel_num2-kernel_num1)//2, kernel_num2, 10 )
        self.pool2 = nn.AvgPool1d( 2, stride=2 )

        self.conv5 = nn.Conv1d( kernel_num2, kernel_num2 , 12 )
        self.pool3 = nn.AvgPool1d( 2, stride=2 )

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
        
        x = F.relu(self.conv5(x))
        x = self.pool3(x)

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
        self.conv5.reset_parameters()
        self.lin_final_1.reset_parameters()
        self.lin_final_2.reset_parameters()
