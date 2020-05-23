# CSD_graph_detection
This is a project where we try to use simulated EEG signals to detect and predict the symptom called cortical spreading depolarization, or CSD for short. The project is trying to solve two problems in particular:
1. Predicting the existence and location of CSD.
2. Predicting CSD's movement in future.

The first problem can be done in two different ways: either as a classification problem, or as a regression problem. In the classification problem, the classifier is trying to 

## Files the project:
- train_eval.py: Includes the utility functions for sliding windows, cross validation and wrappers for training, testing and evaluating loss.
- get_dataset.py: Reads a .txt file and preprocesses the data. All data are being normalized by: 
```
(x-min)/(max-min)
```
- modules: The modules that we tested on are included in this folder. Currently we are offering these modules:
  - MLP regression model (Baseline)
  - MLP classification model (Baseline)
- main.py: Contains the tests and parameters to tune. Includes which episodes of CSD to use, doing either classification problem or regression problem, etc. 

## TL;DR
1. How do I run an experiment?
```
python main.py
```
2. Prediction functions are not implemented yet!
