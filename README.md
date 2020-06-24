# CSD_graph_detection
This is a project where we try to use simulated EEG signals to detect and predict the symptom called cortical spreading depolarization, or CSD for short. The project is trying to solve two problems in particular:
1. Predicting the existence and location of CSD.
2. Predicting CSD's movement in future.

The classification problem is: Given the sensor readings, can we predict whether there is a CSD under the scalp? 

## Files the project:
- train_eval.py: Includes the utility functions for sliding windows, cross validation and wrappers for training, testing and evaluating loss.
- get_dataset.py: Reads the .pt files of different episodes and preprocesses the data. All data are being normalized by: 
```
(x-min)/(max-min)
```
- modules: The modules that we tested on are included in this folder. Currently we are offering these modules:
  - MLP classification model (Baseline)
- main.py: Contains the tests and parameters to tune. Includes which episodes of CSD to use, doing either classification problem or regression problem, etc. 
- Data: This folder contains the data, and two scripts for processing EEG data into the format our experiment is based on.

## How to run
First, go to main.py and change the string 'path' to include a directory to store data.
The dataset will be automatically downloaded and will occupy about 3GB of space. Then you can run:
```
python main.py
```

## Requirements
* PyTorch 
* sklearn 
* numpy 
* dgl 
* scipy 
* tarfile  
* urllib 
* matplotlib
* tensorboard
* tensorboardX