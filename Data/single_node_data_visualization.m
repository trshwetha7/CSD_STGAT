
%% 
load('processed_data/Subject_1_Artificial_CSD_ECoG_speed_9.22_width_0.87_Alphax_29.9_Alphay_-35.0.mat')
ind = randi([1,340]);
EEG_PW = EEG_PW(:,1:end-100);
EEG_GT = EEG_GT(:,1:end-100);
hold on 
plot( EEG_GT(ind, :) )
plot( EEG_PW(ind, :)/std(EEG_PW(ind, :)) )
for i=1:3
    D = [diff(EEG_PW(ind, :),i),zeros(1,i)];
    plot( D/std(D) )
end
hold off
legend('ground truth','readings','1st order difference','2nd order difference','3rd order difference')
