
function distance_mtx = dist_mtx_generation(subject, EEG_elec)
filename = sprintf('Data/headmodel_leadfield/leadfield_%d-%d.mat', subject, EEG_elec)
load(file_name);

distance_mtx = zeros(EEG_elec, EEG_elec);
for from_node = 1:EEG_elec
    for to_node = 1:EEG_elec
        distance_mtx(from_node,to_node) = norm(sensor_locs(from_node,:)-sensor_locs(to_node,:));
    end
end
end
