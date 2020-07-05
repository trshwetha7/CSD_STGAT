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
The templates are provided in the modules folder. Write a pytorch style neural network in a separate file and place it in the modules folder. Depending on whether the neural network needs to use the graph structure, there are slight differences in some steps. Since we want to create a time varying label of the EEG readings, we slide a window of fixed length and feed every window into the neural network and get one prediction from the model.
1. Initialization: (Identical for both types of neural networks)
The initialization should take all the necessary hyperparameters and arguments from main file. These include the length of the sliding window, the number of features (1st difference, 2nd difference, PCA coefficients, etc.),the graph being used if using graph structure, and others.
2. Reset_parameters method: (Identical for both types of neural networks)
The model needs to define a 'reset_parameters()' method, with which it can initialize all of its hyperparameters.
3. How is batching achieved
The input to your model will be the sliding windows' output. If your model doesn't need graph structure, every sensor's result will be seen as an individual datapoint. Since an episode of CSD contains 340 EEG sensors' readings, passing the entire [340xbatch_num, window_length, features] tensor as input will simply be seen as batching by stacking 340xbatch_num datapoints on the 0th axis.
If you model does require graph structures, each [340, window_length, features] will be seen as one datapoint. Batching is achieved by stacking each datapoint's graph diagonally. If you assume each datapoints use an identical graph, in 'modules/utils.py' a function called 'stack_batch_graph' is provided. This function will automatically stack the adjacency matrix for you. 
4. Foward() 
The forward call of both neural networks take input of pytorch tensor type and of size [340xbatch_num, window_length, features]. It should return tensors of size [340xbatch_num, class 1 probability, class 2 probability, ...]. 
5. Other notices
If you are running any neural networks that require graph structure, you must have the argument v_shuffle equal to False, since this will disrupt the order of nodes.

