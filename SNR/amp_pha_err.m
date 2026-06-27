function [error] = amp_pha_err(N,amp,pha)
% N = length(A_sita1);
amp_err = 1 + amp * (2*rand(N,1) - 1);
phase_err = pha * pi * (2*rand(N,1) - 1);%deg2rad(pha) * (2*rand(N,1) - 1);
error = amp_err .* exp(1j * phase_err);
% A_sita1 = error .* A_sita1;
% tau_amp_pha=[0.2,deg2rad(20)];
% error=(1+2*tau_amp_pha(1)*rand(N,length(1))-tau_amp_pha(1)).*exp(1j*(2*tau_amp_pha(2)*rand(N,length(1))-tau_amp_pha(2)));
end