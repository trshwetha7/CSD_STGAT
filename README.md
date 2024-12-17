# CSD_graph_detection Description
This is a project where we try to use simulated EEG signals to detect and predict cortical spreading depolarization, or CSD for short. CSDs propagate across the brain's cortical surface, suppress the neuronal activities, and can cause secondary brain damages after traumatic brain injuries (TBIs) and stroke [1]. We've formulated and tried to solve the following tasks: 

0. Predicting the existence and location of CSD.
1. Predicting CSD's movement in future.
2. Predicting CSD's origin.
3. Predicting CSD's speed.
4. Predicting CSD's width.

## Reproducibility and packages used
All of the datasets we used are available for download. We used pytorch-lightning to keep the code clean, reproducible and compliant to rules and guidelines commonly acknowledged among Deep Learning practitioners. We also use Optuna, a Bayesian optimization package, to do hyperpameter search and obtain rough estimates of the loss landscape wrt certain sets of hyperparameters.

# General descriptions of code, and starter tips

## 0. Create un-tracked folders
Since github doesn't track empty folders, a few important folders will have to be manually created. 
* Create a folder called 'ready_data' in the 'Data' folder. If you are in the root, run:
    ```mkdir Data/ready_data```
* Create a folder called 'runs' in the root. If you are in the root, run:
    ```mkdir runs```
* Create a folder called 'studies' in the root. If you are in the root, run:
    ```mkdir studies```
## 1. Download dataset
Run the 'download_dataset.py' file to download:
```cd Data && python download_dataset.py```
It will download all dataset files to the 'Data/ready_data' directory. Make sure you have 20GB space. Update: This only includes the old datasets.
## 2. Install the environment provided by us.
Refer to the part 'Guide to GPU setup'.
## 3. Now you can run things.
Refer to training, testing, hyperparameter search sections for more info.

# Guide to GPU Setup
## 1. Connect to Server
```ssh username@73.154.130.114```

## 2. Install Anaconda
Download installer with
```wget https://repo.anaconda.com/archive/Anaconda3-2020.02-Linux-x86_64.sh```

Run installer with ```bash Anaconda3-2020.02-Linux-x86_64.sh```

Press ```Enter``` to read the license, 
type ```yes``` to agree to the license and install Anaconda,
type ```yes``` to initialize

```source ~/.bashrc```  to activate Anaconda

## 3. Create Virtual Environment
For the CSD project, first clone the repo with 
```git clone https://github.com/Aceticia/CSD_graph_detection.git```

Go to the directory with
```cd CSD_graph_detection```

Recreate the environment with 
```conda env create -f env_gpu.yml```

Wait until the installation is finished, and 
activate the new environment with
```conda activate CSD```


## 5. Other Tips
* Check GPU usage with ```nvidia-smi```
* Check CPU usage (and who's running what) with ```htop```
* Make sure to schedule on [CSD_GPU Google Calendar](https://calendar.google.com/calendar?cid=cHRobHFjY2ZjMTE1N2liM243dXRpZXF1bDBAZ3JvdXAuY2FsZW5kYXIuZ29vZ2xlLmNvbQ)
* I recommend using PyCharm Professional (free for students) 
for development. 
See this [tutorial](https://www.jetbrains.com/help/pycharm/deployment-in-pycharm.html#automatic-upload)
for setting up deployment server

# How to train models
This projeect uses pytorch-lightning to improve the reproducibility. Training logic, validation logic, and testing logic are mostly abstracted away. Only a test_step, train_step and val_sttep type of function is accessible. They are defined in the 'modules/nets/sep_net.py'. 

To train, run:
```
python main_lightning --dataset_dir_name xxx    \
                      --test_dataset xxx    \
                      --val_dataset xxx     \
                      --EEG_elec xxx    \
                      --log_path xxx    \
                      --checkpoint_path_save xxx     \
                      --layers xxx\
                      ...
```
The flags to use are documented in detail in 'modules/parse_args.py'. 

# How to run tests on checkpoints
If you have a checkpoint stored at some path='PATH', you can call these to test it:
```
python main_lightning.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_20  \
        --EEG_elec 20   \
        --test_only  \
        --checkpoint_path_load PATH 
        
```
You need to specify the correct task, number of EEG sensors,and train, test datasets. Train dataset is not used to train it but to calculate pre-processing, to prevent data leakage from test dataset. It is therefore preferably the training set that you used to train the original model. If you are testing a model using pna network that is trained on a different density than being tested on, you need to add a flag '--update_avg_d'.

# How to finetune checkpoints on real dataset
If you have a checkpoint trained on simulated dataset and a real dataset that has only tepmoral label, 
```
python main_lightning.py  --dataset_dir_name PATH_REAL_DATASET_train \
                        --test_dataset PATH_REAL_DATASET_test  \
                        --val_dataset PATH_REAL_DATASET_val \
                        --EEG_elec 20    \
                        --log_path runs/default    \
                        --resume_training \
                        --checkpoint_path_load PATH_OF_CHECKPOINT \
                        --checkpoint_path_save PATH_TO_STORE_CHECKPOINT     \
                        --temporal_label_only   \
                        --task 0    \
                        --batch_size 20
                        ...
```
Validation set is optional here.

# How to format the matlab arrays in custom dataset
If you are using your own dataset, you need to make sure that the matlab files are formated this way. Each episode is in a file N.mat in a folder, where N is the number of episode. N must not be continuous integers and start from 0, for example ```0.mat, 1.mat, ...```. The fields required in each file are:
* readings: A matrix of size [number_of_electrodes, number_of_time_steps]
* labels: A matrix either of size [number_of_electrodes, number_of_time_steps] or [1, number_of_time_steps].
* alphax, alphay, speed_CSD, width: Floats. These four are optional, only needed for speed estimation and width estimation tasks. If not doing these tasks, still need to put a dummy variable in the .mat file.

# How to do hyperparameter search
This project uses optuna to do Bayesian optimization on the hyperparameters. Hyperparameters are suggested by optuna, the model is trained using said hyperparameters, and the validationn loss is sent to optuna to optimize, it then gives amother set of hyperparameters. 
To run hyperparameter search, you only need to specify a few things: 
* A training set, a validation set, 
* Specify which task to do, and the number of electrode,
* A function that tells optuna which hyperparameters to tweak and in what range,
* How many epochs to train for,
* How many trials to do.
These functions are implemented in the file 'modules/exp_utils.py'. Our hyperparameter search used the three functions deinfed in the file, one for task 0,1, one for task 2, and one for task 3,4. 
To start a hyperparameter search, run:
```
python search_hparams.py --task 0 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
        --test_dataset generic_perf_mixed_dataset_EEG_elec_20  \
        --val_dataset generic_val_mixed_dataset_EEG_elec_20  \
        --EEG_elec 20   \
        --epochs 10 \
        --trials 50
```
# References

[1] A. Chamanzar, et al. "An algorithm for automated, noninvasive detection of cortical spreading depolarizations based on EEG simulations." IEEE Transactions on Biomedical Engineering 66.4 (2018): 1115-1126.
"# CSD_STGAT_copy" 
