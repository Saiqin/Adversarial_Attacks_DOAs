clear all;clc;close all;
N  = 24;
SNR_range = [-10:5:20];
num_snr = length(SNR_range);
Snap = 50;
d = 1.1;
lamda = 2;
serch_range = -5.5:0.1:5.5;

times = 500; theta = [-55:1:55]/10;
L=length(theta);C=N*(N-1);
load Samples/data_test.mat DOAs_Test Rx_Test Rx_Test_c Test_Labels Xt_Test
load outputs/epoch100_batchsize200_blocksize10_Test/Results.mat outputs_label_test
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results.mat 
PGD_result = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results.mat outputs_attack
MIM_result = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_CW_attack_results.mat outputs_attack
CW_result = outputs_attack;
% load Transformer_Rxd.mat pred_real pred_imag;
% load Targeted_Attack_Result.mat Rx_model_out_adv
% load Transformer_Hg_label.mat pred_onehot
% Rx_pre = pred_real + j * pred_imag;

for ii = 1:size(Rx_Test,1)
    pre_doa(ii,1) = theta(  max(outputs_label_test(ii, :)) ==  outputs_label_test(ii, :) ) ;
    DOAs(ii,1) = theta(  max(Test_Labels(ii, :)) ==  Test_Labels(ii, :) ) ;
    [fai_dbf(ii,1),spe]=DBF(serch_range,squeeze(Xt_Test(ii,:,:)),N,1);
    [fai_music1(ii,1),spe]=MUSIC_DOA(serch_range,squeeze(Xt_Test(ii,:,:)),N,1);
    % [fai_music1(ii,1),spe]=MUSIC_DOA(serch_range,squeeze(Xt_attack(ii,:,:)),N,1);

    PGD_doa(ii,1) = theta(  max(PGD_result(ii, :)) ==  PGD_result(ii, :) ) ;
    MIM_doa(ii,1) = theta(  max(MIM_result(ii, :)) ==  MIM_result(ii, :) ) ;
    cw_doa(ii,1) = theta(  max(CW_result(ii, :)) ==  CW_result(ii, :) ) ;
end
pre_doa = reshape(pre_doa, [times, length(SNR_range)]); 
DOAs_Test = reshape(DOAs_Test, [times, length(SNR_range)]); 
fai_dbf = reshape(fai_dbf, [times, length(SNR_range)]); 
fai_music1 = reshape(fai_music1, [times, length(SNR_range)]);
DOAs = reshape(DOAs, [times, length(SNR_range)]); 
PGD_doa = reshape(PGD_doa, [times, length(SNR_range)]);
MIM_doa = reshape(MIM_doa, [times, length(SNR_range)]);
cw_doa = reshape(cw_doa, [times, length(SNR_range)]);

dbf_err = (fai_dbf-DOAs_Test).^2;
music_err = (fai_music1-DOAs_Test).^2;
Ours = (pre_doa-DOAs_Test).^2;
PGD_err = (PGD_doa-DOAs_Test).^2;
MIM_err = (MIM_doa-DOAs_Test).^2;
cw_err = (cw_doa-DOAs_Test).^2;


RMSE_dbf = squeeze(sqrt(mean(  dbf_err  ,[1 3]  )));
RMSE_music = squeeze(sqrt(mean(  music_err  ,[1 3]  )));
RMSE_ours = squeeze(sqrt(mean(  Ours  ,[1 3]  )));
RMSE_PGD = squeeze(sqrt(mean(  PGD_err  ,[1 3]  )));
RMSE_MIM = squeeze(sqrt(mean(  MIM_err  ,[1 3]  )));
RMSE_cw = squeeze(sqrt(mean(  cw_err  ,[1 3]  )));
RMSE_DOA = [RMSE_dbf; RMSE_music;RMSE_ours;RMSE_PGD;RMSE_MIM;RMSE_cw];
figure;hold on;box on; grid on;
str = {'-d','-o','-s','-x','-v','-^','-p','-p'};
for ii=1:size(RMSE_DOA,1)
    h{ii} = plot(SNR_range,RMSE_DOA(ii,:),str{ii},'linewidth',1.8);
end
ax = gca;
ax.YScale = 'log';
set(ax, 'YScale', 'log');
%xticks(SNR_range);xticklabels(round(SNR_range,0));
xlabel('SNR (dB)','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
ylabel('RMSE ( ° )','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
legend({ 'DBF','MUSIC', 'VIT','PGD',  'MIM','CW'},   ...
    'Location','northeastoutside', 'Orientation','vertical', 'FontWeight','bold',  'FontSize',12,  'Box','on','NumColumns',2);
grid on; 
set(gca,'FontSize',13,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
set(gca,'Color',[0.98 0.98 0.98]);
ylim([0.001,10]);
savename = 'SNR';%%%%%%%%%%
savefig([savename,'.fig']);saveas(ax,[savename,'.eps'],'epsc');


dbf_abs   = abs(fai_dbf   - DOAs_Test);
music_abs = abs(fai_music1 - DOAs_Test);
vit_abs   = abs(pre_doa   - DOAs_Test);
PGD_abs  = abs(PGD_doa  - DOAs_Test);
MIM_abs   = abs(MIM_doa   - DOAs_Test);
cw_abs    = abs(cw_doa    - DOAs_Test);

data_box = [
    dbf_abs(:), ...
    music_abs(:), ...
    vit_abs(:), ...
    PGD_abs(:), ...
    MIM_abs(:), ...
    cw_abs(:)
];

figure;
boxplot(data_box, 'Labels', {'DBF','MUSIC','VIT','PGD','MIM','CW'});
ylabel('Absolute DOA Error (°)');
title('DOA Error Distribution of Different Methods');
grid on;
