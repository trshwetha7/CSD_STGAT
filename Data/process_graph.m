load('leadfield_1-340.mat')
num_sensors = 340;

distance_mtx = zeros(num_sensors, num_sensors);
for from_node = 1:num_sensors
    for to_node = 1:num_sensors
        distance_mtx(from_node,to_node) = norm(sensor_locs(from_node,:)-sensor_locs(to_node,:));
    end
end

%Export the graph
csvwrite('ready_data/dist_mtx.txt',distance_mtx);