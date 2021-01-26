function [EEG_preprocessed_all, EEG_labels_all, alphaxs, alphays, actual_speed] = dataset_generation_PSD(subject_index, num_electrodes, speed_mm_per_min, width_CSD_cm, num_episodes, CSD_depth, Noise_pow, visualize)
%CSD_depth between 0 and 1 (100 to 50% suppresison depth) 
%Noise_pow = 5e-8 results in SNR of ~13dB 
brain_radius = 7.8; % unit: cm
elevation_threshold = 150;
uniform_width_degree = round((180 * width_CSD_cm)/(pi * brain_radius));
sphere_space_over_steps = zeros(180,359,3000); % old I
num_sphere_sectors = 7;
sector_elevations = zeros(1,num_sphere_sectors);
sector_widths = uniform_width_degree * ones(1,num_sphere_sectors); % old W. degree of elevation
sphere_space_over_steps(1:2, :, 100) = 1;
width_CSD = brain_radius * sector_widths/180 * pi;
max_theta = size(sphere_space_over_steps,1);
max_phi = size(sphere_space_over_steps,2);

delta_t = 2; %seconds, it is an informed assumption based on general speed of real CSD
min_per_sec = 1/60;
mm_per_cm = 10;
distance_travelled = brain_radius * mm_per_cm * deg2rad(elevation_threshold);
total_duration = distance_travelled / speed_mm_per_min;
max_step_float = total_duration / (delta_t * min_per_sec);
num_steps_per_inc = ceil(max_step_float / elevation_threshold); 

% calculate actual speed
actual_total_duration = num_steps_per_inc * elevation_threshold * delta_t * min_per_sec;
actual_speed = distance_travelled / actual_total_duration;

alphaxs = zeros(num_episodes,1);
alphays = zeros(num_episodes,1);

%% Generating CSD waves on the sphere:
% Each time sample = 1.2 sec. -> speed: speed_CSD
step = 0;
phi_per_sec = floor(max_phi/num_sphere_sectors);
while(max(sector_elevations)+uniform_width_degree< elevation_threshold)
    step = step + 1;
    %disp(step);
    elevation_inc = double(mod(step, num_steps_per_inc)==0);% CSD speed = elevation degree per time point
    for sec= 1 : num_sphere_sectors 
        sector_elevations(sec) = sector_elevations(sec) + elevation_inc;
        cur_elevation = sector_elevations(sec);
        if(cur_elevation < elevation_threshold && cur_elevation > 0)
            thetas = cur_elevation : cur_elevation + sector_widths(sec);
            phis = (sec-1) * phi_per_sec + 1 : sec * phi_per_sec;
            sphere_space_over_steps(thetas, phis, step)=1;
        end
    end
end

max_step = step-1;
step_range = 1:max_step;
sphere_space_over_steps = sphere_space_over_steps(:, :, step_range);
sphere_space_over_steps = cat(3,sphere_space_over_steps,zeros(180,359,1800));


%[thetas, ~] = find(sphere_space_over_steps(:, :, max_step));
[final_elevation,~] = find(sphere_space_over_steps(:,:,max_step));
real_distance = brain_radius * mm_per_cm * deg2rad(max(final_elevation));
real_duration = max_step * delta_t * min_per_sec;
speed_CSD = real_distance / real_duration;
disp('speed is'); disp(speed_CSD);


max_step = max_step+1800;
max_time_steps = max_step;


% first visualization: CSD wave over flatten sphere
if visualize
    brain_diam = 2 * brain_radius;
    brain_circum = pi * brain_diam;
    mesh_x = linspace(0, brain_circum, max_phi);
    mesh_y = linspace(0, brain_diam, max_theta);
    mesh_z = sphere_space_over_steps(:,:,max_step);
    mesh(mesh_x, mesh_y, mesh_z);
end

%% Orientation:

EEG_preprocessed_all = zeros(num_electrodes, max_step, num_episodes);
EEG_labels_all = zeros(num_electrodes, max_step, num_episodes);
for rep=1:num_episodes
    
    Phi = 1:359;
    Theta = 1:180;
    
    xs = 1 * sind(Theta)' * cosd(Phi);
    ys = 1 * sind(Theta)' * sind(Phi);
    zs = repmat(1 * cosd(Theta)', 1, 359);
    
    step=1;
    Alphax = 80*(rand(1)-0.5)+step*0;
    Alphay = 80*(rand(1)-0.5)+step*0;
    Alphaz = 0+step*0;
    alphaxs(rep) = Alphax;
    alphays(rep) = Alphay;

    Rx = [1 0 0; 
          0 cosd(Alphax) -sind(Alphax);
          0 sind(Alphax) cosd(Alphax)];
    Ry = [cosd(Alphay) 0 sind(Alphay);
          0 1 0; 
          -sind(Alphay) 0 cosd(Alphay)];
    Rz = [cosd(Alphaz) -sind(Alphaz) 0;
          sind(Alphaz) cosd(Alphaz) 0;
          0 0 1];
    rotation_matrix = Rz * Ry * Rx;
    
    rotated_xs = zeros(size(xs));
    rotated_ys = zeros(size(ys));
    rotated_zs = zeros(size(zs));
    rotated_sphere_space_over_steps = zeros(size(sphere_space_over_steps));
    
    for i=1:size(xs,1)
        for j=1:size(xs,2)
            temp = rotation_matrix * cat(1,xs(i,j),ys(i,j),zs(i,j));
            rotated_xs(i,j) = temp(1);
            rotated_ys(i,j) = temp(2);
            rotated_zs(i,j) = temp(3);
        end
    end

    % cartesian coord to spherical coord
    [phi,theta,~]=cart2sph(rotated_xs,rotated_ys,rotated_zs);
    for i=1:size(phi,1)
        phi(i,(phi(i,:)<0))=phi(i,(phi(i,:)<0))+2*pi;
    end
    
    for i=1:size(theta,1)
        theta(i,(theta(i,:)>=0))=((pi/2)-theta(i,(theta(i,:)>=0)));
        theta(i,(theta(i,:)<0))=(-1)*(theta(i,(theta(i,:)<0))-(pi/2));
    end
    
    theta=round(rad2deg(theta));
    phi=round(rad2deg(phi));
    
    for i=1:max_theta
        for j=1:max_phi
            if(phi(i,j)>0 && theta(i,j)>0 && phi(i,j)<360 && theta(i,j)<180)
                rotated_sphere_space_over_steps(i,j,:)= sphere_space_over_steps(theta(i,j),phi(i,j),:);
            end
        end
    end
    
    % second visualization: 
    % CSD waves after rotation and transformation onto the sphere
    if visualize
        mesh_z = rotated_sphere_space_over_steps(:,:,max_step);
        mesh(mesh_x, mesh_y, mesh_z);
    end
    
    %% CSDs based on EEGs:
    
    % Headmodel subsampling:
    disp(subject_index)
    headmodel_name = sprintf('headmodel_leadfield/headmodel_%d-%d.mat', subject_index, num_electrodes);
    location_model_name = sprintf('headmodel_leadfield/leadfield_%d-%d.mat', subject_index, num_electrodes);
    load(location_model_name, 'L', 'sensor_locs')
    load(headmodel_name, 'headmodel', 'Cortex')
    assert(size(L,1)==num_electrodes)
    assert(size(sensor_locs,1)==num_electrodes)
    cortex = Cortex.Pial;
    reduced_cortex = reducepatch(cortex,(1/25));
    %Create an index of the preserved vertex.
    [ind,~] = ismember(cortex.vertices, reduced_cortex.vertices, 'rows');
    ind = find(ind);
    sulc = Cortex.Sulc;
    duplicated_faces = [];
    %Remove repeated faces after subsampling:
    faces_temp = sort(reduced_cortex.faces,2);
    for i=1:size(faces_temp,1)
        dface = faces_temp(i,:)-faces_temp;
        dface = sum(abs(dface),2);
        face_ind = find(dface==0);
        face_ind(face_ind<=i) = [];
        duplicated_faces = [duplicated_faces;face_ind];
    end
    reduced_cortex.faces(duplicated_faces,:) = [];
    Cortex.Sulc = sulc(ind);
    Cortex.Pial.faces = reduced_cortex.faces;
    Cortex.Pial.vertices = reduced_cortex.vertices;
    Leadfield = L(:,ind);
    source_loc = Cortex.Pial.vertices;
    
    subsampled_file_name = sprintf('%d_headmodel_subsampled.mat',subject_index);
    save(subsampled_file_name, 'Cortex', 'headmodel', '-v7.3');

    Cortex.Pial.vertices = Cortex.Pial.vertices/100;
    xs = Cortex.Pial.vertices(:, 1);
    ys = Cortex.Pial.vertices(:, 2);
    zs = Cortex.Pial.vertices(:, 3);
    [phi, theta, ~] = cart2sph(xs, ys, zs);
    % wrap around spherical angle after conversion
    neg_phis = phi < 0;
    pos_theta = theta >= 0;
    neg_theta = theta < 0;
    phi(neg_phis)= phi(neg_phis) + 2 * pi;
    theta(pos_theta)= (pi/2) - theta(pos_theta);
    theta(neg_theta)= (-1) * (theta(neg_theta) - (pi/2));
    theta = floor(rad2deg(theta));
    phi = floor(rad2deg(phi));

    num_sulc = size(Cortex.Sulc, 1);
    ECoG = zeros(num_sulc, max_step);
    for i=1:num_sulc
        if(theta(i)>0 && theta(i)<=180 && phi(i)>0 && phi(i)<360)
            ECoG(i,1:max_time_steps) = squeeze(rotated_sphere_space_over_steps(theta(i),phi(i),:))';
        end
    end
    
    
    %% Generate background activity and simulation of EEG signals based on average ECoG PSD:
    
    Fs = 20;%Hz
    temporal_res_ratio = delta_t * Fs;                 
    load Filter_ECoG_avg_PSD_denoised_zt_verbs_20Hz.mat
 
    p = size(Leadfield,2);
    n = size(Leadfield,1);
    t = size(ECoG,2)*temporal_res_ratio;
    
    gamma = 0.12;% Exp decay coeff of the source cov matrix (Cs)
    C_Exp = zeros(p);
    for i=1:p
        for j=i:p
            C_Exp(i,j) = gamma*(-norm(source_loc(i,:)-source_loc(j,:),2));
        end
    end
    C_Exp = C_Exp + permute(C_Exp,[2,1]);
    Sigma_S = exp(C_Exp);%Source cov matrix (Cs^{full}) without silence
    
%     Noise_pow = 5e-8;% maximum noise power which controls the SNR of the simulated scalp signals
    Sigma_n = diag(Noise_pow*rand(n,1));%Noise cov matrix (Cz)
    mu = zeros(p,1);
    mu_n = zeros(n,1);
    
    S = gather(mvnrnd(gpuArray(mu),gpuArray(Sigma_S),t))';
    E = mvnrnd((mu_n),(Sigma_n),t)';
    
    %Plot PSDs:
    w_length = min(floor(0.5*size(S,2)),10);
    w_over = floor(0.5*w_length);
    [pxx,f] = pwelch(S',w_length,w_over,10,Fs);
    figure;plot(f,10*log10(pxx))
    xlabel('Frequency (Hz)')
    ylabel('PSD (dB/Hz)')
    
%     E = gather(mvnrnd(gpuArray(mu_n),gpuArray(Sigma_n),t))';
    fvtool(Hd)
    S = gather(filter(gpuArray(Hd.Numerator),gpuArray(1),gpuArray(S)'))'; 
    ECoG_BA = S;
    
    %Plot PSDs:
    w_length = min(floor(0.5*size(S,2)),10);
    w_over = floor(0.5*w_length);
    [pxx,f] = pwelch(S',w_length,w_over,10,Fs);
    figure;plot(f,10*log10(pxx))
    xlabel('Frequency (Hz)')
    ylabel('PSD (dB/Hz)')
    
%   ECoG_BA = normrnd(0,1,size(ECoG));
    
    threshold = 0;
    for i=1:num_sulc
        pos_ind=(find(ECoG(i,:) > threshold));
        if (~isempty(pos_ind))
            pos_ind(1) = 1+(pos_ind(1)-1)*temporal_res_ratio;
            pos_ind(end) = 1+(pos_ind(end)-1)*temporal_res_ratio;
            pos_ind = pos_ind(1):pos_ind(end);
            ECoG_BA(i, pos_ind) = gather(gpuArray(ECoG_BA(i, pos_ind)) .* gpuArray((1/(1+CSD_depth)) * ((1+CSD_depth)-sin(linspace(0,pi,size(pos_ind,2))))));
        end
    end
        
    %Apply forward model:
    EEG = gather(gpuArray(Leadfield) * gpuArray(ECoG_BA));%the simulated scalp eeg signals without sensor noise
    
    Laplacian_normalized =  Leadfield./(vecnorm(Leadfield')');%%%%%%%%%%Normalize rows in FW model%%%%%%%
    % source to sensor, threshold for 70 percent contribution
    Laplacian_normalized = double(0.7*max(Laplacian_normalized,[],2) < Laplacian_normalized);
    EEG_labels = Laplacian_normalized*(ECoG);
    EEG_labels = double(EEG_labels>0);
    EEG_labels_all(:,:,rep) = EEG_labels;
    

    EEG = EEG + E;%the simulated scalp eeg signals with sensor noise
    
    %Plot PSDs:
    w_length = min(floor(0.5*size(EEG,2)),10);
    w_over = floor(0.5*w_length);
    [pxx,f] = pwelch(EEG',w_length,w_over,10,Fs);
    figure;plot(f,10*log10(pxx))
    xlabel('Frequency (Hz)')
    ylabel('PSD (dB/Hz)')
    
    %Calculation of the SNR:
    eeg_wo_silence = Leadfield*S;
    
    w_length = min(floor(0.5*size(eeg_wo_silence,2)),10);
    w_over = floor(0.5*w_length);
    [pxx,f] = pwelch(eeg_wo_silence',w_length,w_over,10,Fs);
    df = f(2)-f(1);
    sigma_eeg_sqrd = sum(pxx,1)*df-mean(eeg_wo_silence,2)'.^2;%integration over psd to obtain sigma^2 = R_{mu,mu}(0)-mu^2
    sigma_eeg_sqrd = double(sigma_eeg_sqrd');
%     sigma_eeg_sqrd_check = var(eeg_wo_silence,[],2);
%     figure;
%     plot(sigma_eeg_sqrd)
%     hold on
%     plot(sigma_eeg_sqrd_check)
    
    SNR_M = mean(10*log10(sigma_eeg_sqrd./Noise_pow));%the avreage SNR of the simulated scalp signals
    
    clear ECoG_BA S 

    %% LSF Weighted & normal (NOT GOOD for spatially low freq comp.):
    % LSF: line spectrum frequency
    EEG_LSF = zeros(size(EEG));
    if(num_electrodes>=128)
        for k=1:num_electrodes
            temp=0;
            indx=0;
            denom_lsf=0;
            for u=1:num_electrodes
                kx = sensor_locs(k,1);
                ux = sensor_locs(u,1);
                ky = sensor_locs(k,2);
                uy = sensor_locs(u,2);
                kz = sensor_locs(k,3);
                uz = sensor_locs(u,3);
                dists=((ux - kx)^2 + (uy - ky)^2 + (uz - kz)^2);
                if(dists < 30^2 && dists ~= 0)
                    temp = temp + (dists^-1) * EEG(u,:);
                    denom_lsf = denom_lsf + (dists^-1);
                    indx = indx+1;
                end
            end
            if(indx~=0)
                %weighted LSF:
                EEG_LSF(k,:) = EEG(k,:)-temp/denom_lsf;
            end
        end
    end
    
    %% Avg power:
    % for high resolution, apply LSF; for low resolution, use EEG
    % >= 128
    
    EEG_preprocessed = zeros(size(EEG,1),size(EEG,2));
    WL = 20*temporal_res_ratio;
    for i=WL:size(EEG,2)
        if(num_electrodes>=128) %&& width_CSD(1)<2)
            EEG_preprocessed(:,i-WL+1:i) = (repmat(mean((EEG_LSF(:,i-WL+1:i)).^2,2),1,WL));
        else
            EEG_preprocessed(:,i-WL+1:i) = (repmat(mean((EEG(:,i-WL+1:i)).^2,2),1,WL));
        end
    end
    
    
    % Third visualization: ECoG signals:
    if visualize
        figure;
        plot(linspace(0,60,size(ECoG,2)),ECoG(3,:));
        xlabel('time (min)');
        ylabel('extracellular potassium concentration (Mm)');


        figure;
        plot_source_space_signal_vII(ECoG(:, 150), Cortex.Pial, Cortex.Sulc);
        axis equal;
        axis(gca,'off')
        az = 0;
        el = 90;
        view(az, el);
    end
    
    %% Envelope Det.
    WL = 20*temporal_res_ratio;
    [u,~] = envelope((EEG_preprocessed)',WL,'peak');    
    EEG_preprocessed = u';
    
    
    %% Make the mean zero:
    mean_power = mean(EEG_preprocessed,2);
    EEG_preprocessed = (EEG_preprocessed - mean_power);
    
    %% Cross Correlation:
    Ptrn = repmat(-1*ones(1,60*temporal_res_ratio),size(EEG,1),1);%30=1min
    Ptrn_L = size(Ptrn,2);
    Temp_zero = cat(2,EEG_preprocessed,zeros(size(EEG,1),Ptrn_L));
    for i=1:size(Temp_zero,2)-Ptrn_L
        EEG_preprocessed(:,i) = (sum((Ptrn).*(Temp_zero(:,i:i+Ptrn_L-1)),2));
    end
    
    EEG_preprocessed = (downsample(EEG_preprocessed',temporal_res_ratio))';
    
    EEG_preprocessed_all(:, :, rep) = EEG_preprocessed;
    
end

disp("generation done!")
end
    
    

