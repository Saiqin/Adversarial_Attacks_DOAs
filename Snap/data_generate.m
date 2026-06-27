clear all;clc;close all;
N  = 24;
Snap_range =[10:40:210];
% Snap_range = [-10,-10,Snap_range];
num_snr = length(Snap_range);
SNR = 5;
d = 1.1;
lamda = 2;
serch_range = -5:0.1:5;
doa_dict = [-10:1:10] /10 ;
ran_dict = 0.05*(  2*rand(length(doa_dict),1) -1 );
% AP_err = amp_pha_err(N,0.2,0.2);
if exist("AP_err.mat") load AP_err.mat  
else save AP_err.mat AP_err 
end
times = 5000; theta=-55:1:55;
L=length(theta);C=N*(N-1);
Train_labels=zeros(times,length(Snap_range),L);
Train_R=zeros(times,C,length(Snap_range));

for jj = 1:times
    jj
    st_all = (randn(1,Snap_range(end))+1j*randn(1,Snap_range(end)))*0.707;
    noise_all=(randn(N,Snap_range(end))+1j*randn(N,Snap_range(end)))*0.707;

    DOA_train(jj,1)= doa_dict(  mod(jj,length(doa_dict))+1  ) ;% + 0.05*(  2*rand(1)-1 ); 
    A_sita0=exp(1j*pi*[0:N-1]'*sind(DOA_train(jj,1)));
    A_sita1 = A_sita0.*AP_err;
    % A_sita1 = amp_pha_err(A_sita1,0.2,0.2);
    
    for ii =  1:length(Snap_range)

        Snap = Snap_range(ii);
        st = st_all(1:Snap); 
        noise1 = (randn(N,Snap)+1j*randn(N,Snap))*0.707;
        X=10^(SNR/20)*A_sita1* st + noise1;

        Xt_Train{jj,ii} = X;  R = X*X'/Snap;
        Rx_Train(jj,ii,:,:) =  R / (norm(R, 'fro') + 1e-8); %FFT_Train = Rx_Train(jj,ii,:,:);%fft(Rx_Train(jj,ii,:,:));
        Rx_Train_c(jj,ii,:,:) = A_sita0*A_sita0';
        Train_labels(jj, ii, round( DOA_train(jj,1) *10 )+ max(theta)+1)=1;
         % AA(jj,ii,:) = ones(1,5)*ii;
    end
end
% Xt_Train = reshape( Xt_Train,  times*num_snr,N,Snap);
Rx_Train = reshape( Rx_Train,  times*num_snr,N,N);
Rx_Train_c = reshape( Rx_Train_c,  times*num_snr,N,N);
Train_Labels = reshape( Train_labels,  times*num_snr,L);
DOAs_Train = repmat(DOA_train,num_snr,1);

%% Test
times = 500;
Snap_range = [10:40:210];;num_snr = length(Snap_range);
Test_labels=zeros(times,length(Snap_range),L);
Test_R=zeros(times,C,length(Snap_range));%Test_R_clean=zeros(times,C,length(Snap_range));
for jj = 1:times
    jj
    st_all = (randn(1,Snap_range(end))+1j*randn(1,Snap_range(end)))*0.707;
    noise_all=(randn(N,Snap_range(end))+1j*randn(N,Snap_range(end)))*0.707;
    DOA_test(jj,1)= doa_dict(   mod(jj,length(doa_dict))+1   ) + 0.01*(  2*rand(1)-1 );  %ran_dict(  mod(jj,length(ran_dict))+1  ) ;
    A_sita0=exp(1j*pi*[0:N-1]'*sind(DOA_test(jj,1)));
    A_sita1 = A_sita0.*AP_err;
    % A_sita1 = amp_pha_err(A_sita1,0.2,0.2);
    % st = (randn(1,Snap)+1j*randn(1,Snap))*0.707;
    for ii =  1:length(Snap_range)
        Snap = Snap_range(ii);
        st = st_all(1:Snap); 
        noise1 = (randn(N,Snap)+1j*randn(N,Snap))*0.707;
        X=10^(SNR/20)*A_sita1* st + noise1; 

        Xt_Test{jj,ii}= X;   R = X*X'/Snap;
        Rx_Test(jj,ii,:,:) = R / (norm(R, 'fro') + 1e-8);  %FFT_Train = Rx_Test(jj,ii,:,:);%fft(Rx_Train(jj,ii,:,:));
        Rx_Test_c(jj,ii,:,:) = A_sita0*A_sita0';
        Test_labels(jj, ii, round(DOA_test(jj,1)   *10   )+ max(theta)+1)=1;
        [fai_music(jj,ii),~]=MUSIC_DOA(serch_range,R,N,1);
        % AA(jj,ii,:) = ones(1,5)*ii;
    end
end
music_err = (fai_music-DOA_test).^2;
RMSE_music = squeeze(sqrt(mean(  music_err  )));
figure;plot(Snap_range,RMSE_music,'-o');

% Xt_Test = reshape( Xt_Test,  times*num_snr,N,Snap);
Rx_Test = reshape( Rx_Test,  times*num_snr,N,N);
Rx_Test_c = reshape( Rx_Test_c,  times*num_snr,N,N);
Test_Labels = reshape( Test_labels,  times*num_snr,L);
DOAs_Test= repmat(DOA_test,num_snr,1);

% [Rx_Train, Rx_Test, norm_param] = normalize_complex_Rx(Rx_Train, Rx_Test);

save Samples/data_train.mat Xt_Train Rx_Train Rx_Train_c Train_Labels DOAs_Train
save Samples/data_test.mat Xt_Test Rx_Test Rx_Test_c DOAs_Test Test_Labels
% save data_net.mat Xt_Train Rx_Train Rx_Train_c Train_labels DOAs_Train Xt_Test Rx_Test Rx_Test_c DOAs_Test Test_labels
 
 
