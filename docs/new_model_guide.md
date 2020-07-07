# How to add new networks to the classification task:
## Networks that don't require graph structure
```
class MyNetwork(nn.Module):
    
    def __init__(self, num_eatures, num_classes, ...):

        # write your code here
        
    def forward(self, x):
        # Shape of x: [340 x U, T, F, I]
        
        # U is the number of episodes in this batch;
        # T is the length of the window the network is producing the result for;
        # F is the number of features;
        # I is 1 when not using DFT or GFT neighbor sampling, and 2 when using them. 
        # The input will have both imaginary and real parts if using these methods,
        # and are stored in [real, imaginary] order.
        
        # write your code here
        
        # The shape of out: [340 x U, C]
        # U is the number of episodes in this batch;
        # C is the number of classes.
        return out

    def reset_parameters(self):
        
        # reset the parameters of your model
```
## Networks that do require graph structure
```
class MyNetwork(nn.Module):
    
    def __init__(self, num_eatures, num_classes, graph ...):

        # write your code here
        
    def forward(self, x):
        # Shape of x: [340 x U, T, F, I]
        
        # U is the number of episodes in this batch;
        # T is the length of the window the network is producing the result for;
        # F is the number of features;
        # I is 1 when not using DFT or GFT neighbor sampling, and 2 when using them. 
        # The input will have both imaginary and real parts if using these methods,
        # and are stored in [real, imaginary] order.
        
        # write your code here
        
        # The shape of out: [340 x U, C]
        # U is the number of episodes in this batch;
        # C is the number of classes.
        return out

    def reset_parameters(self):
        
        # reset the parameters of your model
```
Note that currently the graph is not provided at foward calls.  


