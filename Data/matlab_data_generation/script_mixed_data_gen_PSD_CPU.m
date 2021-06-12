prefixes =  {'new_dataset_PSD_'};
tic;
for EEG_elec = [32]
    disp("EEG electrod")
    for prefix_ind = 1:length(prefixes)
	disp("prefix")
        prefix = prefixes{prefix_ind};
        if  strcmpi(prefix, 'new_dataset_PSD_')
            width_lst = [0.5]; 
            speed_lst = [2]; 
            seed = 1;
            subject_id_lst = [5]; 
            CSD_depth_lst = [0.3];
            Noise_pow_lst = [5e-8];
            num_episodes_per_type = 2; 
        end
        folder_name = char(strcat('../ready_data/',prefix,'mixed_dataset_EEG_elec_',string(EEG_elec),'/'));

        tot_ep = 0;
        dist_mtx = dist_mtx_generation(1, EEG_elec);
        mkdir(folder_name) 
        save([folder_name, 'dist_mtx.mat'], 'dist_mtx');

        rng(seed);
        for width = width_lst
	    disp("width");
            for speed = speed_lst
		disp("speed")
                for subject_id = subject_id_lst
		    disp("subject id")
                    for Noise_pow = Noise_pow_lst
                        for CSD_depth = CSD_depth_lst
                            [EEG_preprocessed, EEG_labels, alphaxs, alphays, speed_CSD] = dataset_generation_PSD(subject_id, EEG_elec, speed, width, num_episodes_per_type, CSD_depth, Noise_pow, false);
			    disp("episode done!")
			    disp(size(EEG_preprocessed));
			    disp(size(EEG_labels));
                            for ep = 1:num_episodes_per_type
                                tot_ep = tot_ep + 1;
                                readings = EEG_preprocessed(:,:, ep);
                                labels = EEG_labels(:,:,ep);
                                alphax = alphaxs(ep);
                                alphay = alphays(ep);
				disp("indexing done! saving");
                                save('fuck.mat', 'readings', 'labels', 'alphax', 'alphay', 'speed_CSD', 'width', 'CSD_depth', 'subject_id');
				disp('saved!');
                            end
                        end
                    end
                end
            end
        end
    end
end
disp("done!")
toc;
quit(0);
