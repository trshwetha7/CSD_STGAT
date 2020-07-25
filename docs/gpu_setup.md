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

## 4. Running the code
```python main.py```


## 5. Other Tips
* Check GPU usage with ```nvidia-smi```
* Check CPU usage (and who's running what) with ```htop```
* Make sure to schedule on [CSD_GPU Google Calendar](https://calendar.google.com/calendar?cid=cHRobHFjY2ZjMTE1N2liM243dXRpZXF1bDBAZ3JvdXAuY2FsZW5kYXIuZ29vZ2xlLmNvbQ)
* I recommend using PyCharm Professional (free for students) 
for development. 
See this [tutorial](https://www.jetbrains.com/help/pycharm/deployment-in-pycharm.html#automatic-upload)
for setting up deployment server
