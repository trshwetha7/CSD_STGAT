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
1. Open the main file, and find a string variable "path". This variable tells the program where to look for data. Replace an empty folder of your choice.
2. The script will automatically download and unpack all of the episodes by default. This takes about 20G of disk space. If you want to only unpack a few, you can specify "max_episodes" variable in the init call to dataset object to reduce the number of data unpacked. 
