width_lst = [1, 2, 3];
speed_lst = [1, 2 ,3];
seed = 555;
subject_id_lst = [1, 2, 4, 5];
EEG_elec_lst = [20, 256];
noise_perc_lst = [0.3];
num_episodes = 50;

for width = width_lst
    for speed = speed_lst
        for subject_id = subject_id_lst
            for EEG_elec = EEG_elec_lst
                for noise_perc = noise_perc_lst
                    EEG_preprocessed, EEG_labels = dataset_generation(subject_id, EEG_elec, speed, width, num_episodes, seed, noise_perc, False);
                    dist_mtx = dist_mtx_generation(subject, EEG_elec);
                    folder_name = sprintf('Subject_%d_elec_%d_speed_%.2f_width_%.2f_noise_perc_%.2f/',subject, EEG_elec, speed, width, noise_perc);
                    save(strcat(folder_name, 'dist_mtx'), dist_mtx);
                    for ep = 1:num_episodes
                        save(strcat(folder_name, string(ep), '-readings'), EEG_preprocessed(:,:,ep));
                        save(strcat(folder_name, string(ep), '-labels'), EEG_labels(:,:,ep));
                    end
                end
            end
        end
    end
end