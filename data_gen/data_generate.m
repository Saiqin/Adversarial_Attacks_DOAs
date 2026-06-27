clear all;clc;close all;
N  = 24;
SNR = 0;
% SNR_range = [-10,-10,SNR_range];
Snap = 50;
d = 1.1;
lamda = 2;
serch_range = -55:1:55;
doa_dict = [-45:1:45]';
ran_dict = 0.4*(  2*rand(length(doa_dict),1) -1 );
doa_dict = doa_dict + ran_dict;
% AP_err = amp_pha_err(N,0.2,0.2);
if exist("AP_err.mat") load AP_err.mat  
else save AP_err.mat AP_err 
end
times = 20000; theta=-55:1:55;
L=length(theta);C=N*(N-1);
Train_Labels=zeros(times,L);
Train_R=zeros(times,C,length(SNR));

for jj = 1:times
    jj
    DOAs_Train(jj,1)= doa_dict(  mod(jj,length(doa_dict))+1  ) ;% + 0.05*(  2*rand(1)-1 );
    A_sita0=exp(1j*pi*[0:N-1]'*sind(DOAs_Train(jj,1)));
    A_sita1 = A_sita0.*AP_err;
    % A_sita1 = amp_pha_err(A_sita1,0.2,0.2);
    st = (randn(1,Snap)+1j*randn(1,Snap))*0.707;

    noise1 = (randn(N,Snap)+1j*randn(N,Snap))*0.707;
    X=10^(SNR/20)*A_sita1* st + noise1;

    Xt_Train(jj,:,:) = X;  R = X*X'/Snap;
    Rx_Train(jj,:,:) =  R / (norm(R, 'fro') + 1e-8); %FFT_Train = Rx_Train(jj,ii,:,:);%fft(Rx_Train(jj,ii,:,:));
    Rx_Train_c(jj,:,:) = A_sita0*A_sita0';
    Train_Labels(jj, round( DOAs_Train(jj,1))+ max(theta)+1)=1;
    % AA(jj,ii,:) = ones(1,5)*ii;

end


%% Test
times = 2000;
Test_Labels=zeros(times,L);
Test_R=zeros(times,C);%Test_R_clean=zeros(times,C,length(SNR_range));
for jj = 1:times
    jj
    DOAs_Test(jj,1)= doa_dict(   mod(jj,length(doa_dict))+1   ) + 0.01*(  2*rand(1)-1 );  %ran_dict(  mod(jj,length(ran_dict))+1  ) ;
    A_sita0=exp(1j*pi*[0:N-1]'*sind(DOAs_Test(jj,1)));
    A_sita1 = A_sita0.*AP_err;
    % A_sita1 = amp_pha_err(A_sita1,0.2,0.2);
    st = (randn(1,Snap)+1j*randn(1,Snap))*0.707;
    noise1 = (randn(N,Snap)+1j*randn(N,Snap))*0.707;
    X=10^(SNR/20)*A_sita1* st + noise1;

    Xt_Test(jj,:,:) = X;   R = X*X'/Snap;
    Rx_Test(jj,:,:) = R / (norm(R, 'fro') + 1e-8);  %FFT_Train = Rx_Test(jj,ii,:,:);%fft(Rx_Train(jj,ii,:,:));
    Rx_Test_c(jj,:,:) = A_sita0*A_sita0';
    Test_Labels(jj, round(DOAs_Test(jj,1)    )+ max(theta)+1)=1;

    % AA(jj,ii,:) = ones(1,5)*ii;

end



save Samples/data_train.mat Xt_Train Rx_Train Rx_Train_c Train_Labels DOAs_Train
save Samples/data_test.mat Xt_Test Rx_Test Rx_Test_c DOAs_Test Test_Labels doa_dict
% save data_net.mat Xt_Train Rx_Train Rx_Train_c Train_labels DOAs_Train Xt_Test Rx_Test Rx_Test_c DOAs_Test Test_labels
 
 
