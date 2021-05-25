% Apply Real EEG PSD filter on the source signal wo silence:
load ECoG_avg_PSD_denoised_zt_verbs_NEW.mat
N=100;
for Fs=8:2:400
F = f(1:(0.5*Fs+1));
A = pxx_denoised_avg/max(pxx_denoised_avg);
A = sqrt(A(1:(0.5*Fs+1)));
% Fs = 64;
d = fdesign.arbmag('N,F,A',N,F,A,Fs);
Hd = design(d);
save(sprintf('Filter_ECoG_avg_PSD_denoised_zt_verbs_%dHz.mat',Fs),'Hd')
fvtool(Hd)
fvtool(Hd.Numerator,1)
S = filter(Hd.Numerator,1,(S)')';
%Plot PSDs:
w_length = min(floor(0.5*size(S,2)),256);
w_over = floor(0.5*w_length);
[pxx,f] = pwelch(S',w_length,w_over,256,Fs);
figure;plot(f,10*log10(pxx))
xlabel('Frequency (Hz)')
ylabel('PSD (dB/Hz)')
end