load('leadfield_1-340.mat')
num_sensors = 340;

%Parameter for thresholded Gaussian kernel  
threshold = 30;

distance_mtx = zeros(num_sensors, num_sensors);
for from_node = 1:num_sensors
    for to_node = 1:num_sensors
        distance_mtx(from_node,to_node) = norm(sensor_locs(from_node,:)-sensor_locs(to_node,:));
    end
end

%thresholded gaussian kernel
sigma = std(distance_mtx(:));
TGK_adj = exp( -1 * distance_mtx.^2 / sigma );
TGK_adj( distance_mtx > threshold ) = 0;
non_z = (TGK_adj~=0);
TGK_adj = TGK_adj - eye(length(TGK_adj));
TGK_adj = TGK_adj / max(eig(TGK_adj));
TGK_adj = TGK_adj + eye(length(TGK_adj));
disp( sum(non_z(:)) / num_sensors^2 );

%Export the graph
csvwrite('ready_data/adj.txt',TGK_adj);