width_lst = [1, 2, 3];
speed_lst = [1, 2 ,3];
seed = 555;
subject_id_lst = [1, 2, 4, 5];
EEG_elec_lst = [20, 256];
noise_perc_lst = [0.3];
num_episodes = 50;

for width in width_lst
for speed in speed_lst
for subject_id in subject_id_lst
for EEG_elec in EEG_elec_lst
for noise_perc in noise_perc_lst
EEG_preprocessed, EEG_labels = dataset_generation(subject_id, EEG_elec, speed, width, num_episodes, seed, noise_perc, False)
dist_mtx = dist_mtx_generation(subject, EEG_elec)

end
end
end
end
end