delta = 1e-6;
N = 340;
T = 749;
load('processed_data/Subject_1_Artificial_CSD_ECoG_speed_9.22_width_0.87_Alphax_-10.7_Alphay_12.6.mat')
x1 = EEG;
y1_reg = EEG_GT;
y1_class = EEG_GT > delta;

load('processed_data/Subject_1_Artificial_CSD_ECoG_speed_9.22_width_0.87_Alphax_-11.3_Alphay_24.1.mat')
x2 = EEG;
y2_reg = EEG_GT;
y2_class = EEG_GT > delta;

load('processed_data/Subject_1_Artificial_CSD_ECoG_speed_9.22_width_0.87_Alphax_-10.7_Alphay_12.6.mat')
x3 = EEG;
y3_reg = EEG_GT;
y3_class = EEG_GT > delta;

Data = [x1,y1_reg,y1_class];
csvwrite('ready_data/Data1.txt',Data)
Data = [x2,y2_reg,y2_class];
csvwrite('ready_data/Data2.txt',Data)
Data = [x3,y3_reg,y3_class];
csvwrite('ready_data/Data3.txt',Data)
