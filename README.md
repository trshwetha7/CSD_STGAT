# CSD_graph_detection
This is a project where we try to use simulated EEG signals to detect and predict the symptom called cortical spreading depolarization, or CSD for short. The project is trying to solve two problems in particular:
1. Predicting the existence and location of CSD.
2. Predicting CSD's movement in future.

The classification problem is: Given the sensor readings, can we predict whether there is a CSD under the scalp? 

## Files the project:
- main.py contains the main loop of the classification problem. It loads, trains and evaluates specified models' performance.
- main_pred.py contains the main loop of the prediction problem. It loads, trains and evaluates specified models' performance.

## How to run main.py and main_pred.py:
0. Install the virtual environment using "env.yml" with ```conda env create -f env.yml```
1. Run ```python main.py``` or ```python main_pred.py``` with any additional arguments.\
The script will automatically download and unpack all of the episodes by default. This takes about 20G of disk space. If you want to only unpack a few, you can specify "max_episodes" variable in the init call to dataset object to reduce the number of data unpacked. 

## How to visualize the training/validation/testing loss and metrics:
When you run the main file, specify the directory to store the logs by using ```--log_path PATH```, and the default path will be "runs/default". Then you can use ```tensorboard --logdir=PATH``` to create the tensorboard session. Rememeber to ssh to where you run tensorboard to access the page locally.

## How to add new networks to the classification task:
### Networks that don't require graph structure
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
### Networks that do require graph structure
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


