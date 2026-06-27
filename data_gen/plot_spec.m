clear all;clc;close all;
N  = 24;
Snap = 50;
d = 1.1;
lamda = 2;
serch_range = -55:0.1:55;

times = 2000; theta = [-55:1:55];
L=length(theta);C=N*(N-1);
load Samples/data_test.mat DOAs_Test Rx_Test Rx_Test_c Test_Labels doa_dict Xt_Test
doa_dict_all = [zeros(10,1);doa_dict;zeros(10,1);];
load outputs/epoch100_batchsize200_blocksize10_Test/Results.mat outputs_label_test 
outputs_label_test = squeeze(outputs_label_test(end,:,:));

load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results2.mat 
PGD_result2 = outputs_attack;Xt_attack2=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results4.mat 
PGD_result4 = outputs_attack;Xt_attack4=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results6.mat 
PGD_result6 = outputs_attack;Xt_attack6=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results8.mat 
PGD_result8 = outputs_attack;Xt_attack8=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results10.mat 
PGD_result10 = outputs_attack;Xt_attack10=Xt_attack;

load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results2.mat
MIM_result2 = outputs_attack;Xt_attack2_M=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results4.mat 
MIM_result4 = outputs_attack;Xt_attack4_M=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results6.mat 
MIM_result6 = outputs_attack;Xt_attack6_M=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results8.mat 
MIM_result8 = outputs_attack;Xt_attack8_M=Xt_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results10.mat 
MIM_result10 = outputs_attack;Xt_attack10_M=Xt_attack;

se = 21;
figure;hold on;
plot(1:50,real(squeeze(Xt_Test(se,5,:))));
plot(1:50,real(squeeze(Xt_attack10(se,5,:))));
plot(1:50,real(squeeze(Xt_attack2_M(se,5,:))));

legend('1','2','3')
figure;hold on;
plot(1:50,real(squeeze(Xt_Test(se,1,:))));
plot(1:50,real(squeeze(Xt_attack2(se,1,:))));
plot(1:50,real(squeeze(Xt_attack2_M(se,1,:))));

legend('1','2','3')

figure;hold on;
plot(phase(squeeze(Xt_Test(se,:,1))));
plot(phase(squeeze(Xt_attack2(se,:,1))));
plot(phase(squeeze(Xt_attack2_M(se,:,1))));
legend('1','2','3')

A = squeeze(Sig_attack(se,1,:,:));

parfor ii = 1:size(Rx_Test,1)
    X = squeeze(Xt_Test(ii,:,:));R_sig = X*X'/size(X,2);%a = exp(1j*2*pi*d/lamda.*[0:N-1]'.*sind(serch_range));
    [U,~] = eig(R_sig);    u = U(:,end);
    DOAs(ii,1) = theta(  max(Test_Labels(ii, :)) ==  Test_Labels(ii, :) ) ;
    [fai_dbf(ii,1),spe]=DBF(serch_range,X,N,1);
    [fai_music1(ii,1),spe]=MUSIC_DOA(serch_range,X,N,1);
    % [fai_music1(ii,1),spe]=MUSIC_DOA(serch_range,squeeze(Xt_attack(ii,:,:)),N,1);
    [fai_omp(ii,1),spe]=OMP_DOA(serch_range,X,N,d,lamda,1);%DOA_OMP(u, a, 1e-4);%
    [fai_rmusic(ii,1)]=RootMUSIC_DOA(serch_range,X,N,d,lamda,1);
    [fai_anm(ii,1)]=ANM_DOA(serch_range,X,N,1);
    pre_doa(ii,1) = theta(  max(outputs_label_test(ii, :)) ==  outputs_label_test(ii, :) ) ;

    PGD_doa2(ii,1) = theta(  max(PGD_result2(ii, :)) ==  PGD_result2(ii, :) ) ;
    PGD_doa4(ii,1) = theta(  max(PGD_result4(ii, :)) ==  PGD_result4(ii, :) ) ;
    PGD_doa6(ii,1) = theta(  max(PGD_result6(ii, :)) ==  PGD_result6(ii, :) ) ;
    PGD_doa8(ii,1) = theta(  max(PGD_result8(ii, :)) ==  PGD_result8(ii, :) ) ;
    PGD_doa10(ii,1) = theta(  max(PGD_result10(ii, :)) ==  PGD_result10(ii, :) ) ;

    MIM_doa2(ii,1) = theta(  max(MIM_result2(ii, :)) ==  MIM_result2(ii, :) ) ;
    MIM_doa4(ii,1) = theta(  max(MIM_result4(ii, :)) ==  MIM_result4(ii, :) ) ;
    MIM_doa6(ii,1) = theta(  max(MIM_result6(ii, :)) ==  MIM_result6(ii, :) ) ;
    MIM_doa8(ii,1) = theta(  max(MIM_result8(ii, :)) ==  MIM_result8(ii, :) ) ;
    MIM_doa10(ii,1) = theta(  max(MIM_result10(ii, :)) ==  MIM_result10(ii, :) ) ;





end