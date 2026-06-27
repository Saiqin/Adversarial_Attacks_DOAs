clear all;clc;close all;
N  = 24;
Snap_range =[10:40:210];
num_snr = length(Snap_range);
Snap = 50;
d = 1.1;
lamda = 2;
serch_range = -5.5:0.1:5.5;

times = 500; theta = [-55:1:55]/10;
L=length(theta);C=N*(N-1);
load Samples/data_test.mat DOAs_Test Rx_Test Rx_Test_c Test_Labels Xt_Test
load outputs/epoch100_batchsize200_blocksize10_Test/Results.mat outputs_label_test

load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results2.mat 
PGD_result2 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results4.mat 
PGD_result4 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results6.mat outputs_attack
PGD_result6 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results8.mat outputs_attack
PGD_result8 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results10.mat outputs_attack
PGD_result10 = outputs_attack;

load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results2.mat 
MIM_result2 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results4.mat 
MIM_result4 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results6.mat outputs_attack
MIM_result6 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results8.mat outputs_attack
MIM_result8 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results10.mat outputs_attack
MIM_result10 = outputs_attack;

parfor ii = 1:size(Rx_Test,1)
    % 计算Rxx的主特征矢量
    X = Xt_Test{ii};R_sig = X*X'/size(X,2);%a = exp(1j*2*pi*d/lamda.*[0:N-1]'.*sind(serch_range));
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
DOAs_Test = reshape(DOAs_Test, [times, length(Snap_range)]);
fai_dbf = reshape(fai_dbf, [times, length(Snap_range)]); 
fai_music1 = reshape(fai_music1, [times, length(Snap_range)]);
fai_omp = reshape(fai_omp, [times, length(Snap_range)]); 
fai_rmusic = reshape(fai_rmusic, [times, length(Snap_range)]);
fai_anm = reshape(fai_anm, [times, length(Snap_range)]);
pre_doa = reshape(pre_doa, [times, length(Snap_range)]);

PGD_doa2 = reshape(PGD_doa2, [times, length(Snap_range)]);
PGD_doa4 = reshape(PGD_doa4, [times, length(Snap_range)]);
PGD_doa6 = reshape(PGD_doa6, [times, length(Snap_range)]);
PGD_doa8 = reshape(PGD_doa8, [times, length(Snap_range)]);
PGD_doa10 = reshape(PGD_doa10, [times, length(Snap_range)]);
MIM_doa2 = reshape(MIM_doa2, [times, length(Snap_range)]);
MIM_doa4 = reshape(MIM_doa4, [times, length(Snap_range)]);
MIM_doa6 = reshape(MIM_doa6, [times, length(Snap_range)]);
MIM_doa8 = reshape(MIM_doa8, [times, length(Snap_range)]);
MIM_doa10 = reshape(MIM_doa10, [times, length(Snap_range)]);

dbf_err = (fai_dbf-DOAs_Test).^2;
music_err = (fai_music1-DOAs_Test).^2;
omp_err = (fai_omp-DOAs_Test).^2;
rmusic_err = (fai_rmusic-DOAs_Test).^2;
anm_err = (fai_anm-DOAs_Test).^2;
Ours = (pre_doa-DOAs_Test).^2;
PGD_err2 = (PGD_doa2-DOAs_Test).^2;
PGD_err4 = (PGD_doa4-DOAs_Test).^2;
PGD_err6 = (PGD_doa6-DOAs_Test).^2;
PGD_err8 = (PGD_doa8-DOAs_Test).^2;
PGD_err10 = (PGD_doa10-DOAs_Test).^2;
MIM_err2 = (MIM_doa2-DOAs_Test).^2;
MIM_err4 = (MIM_doa4-DOAs_Test).^2;
MIM_err6 = (MIM_doa6-DOAs_Test).^2;
MIM_err8 = (MIM_doa8-DOAs_Test).^2;
MIM_err10 = (MIM_doa10-DOAs_Test).^2;

RMSE_dbf = squeeze(sqrt(mean(  dbf_err  ,[1 3]  )));
RMSE_music = squeeze(sqrt(mean(  music_err  ,[1 3]  )));
RMSE_omp = squeeze(sqrt(mean(  omp_err  ,[1 3]  )));
RMSE_rmusic = squeeze(sqrt(mean( rmusic_err  ,[1 3]  )));
RMSE_anm = squeeze(sqrt(mean(  anm_err  ,[1 3]  )));
RMSE_ours = squeeze(sqrt(mean(  Ours  ,[1 3]  )));
RMSE_PGD2 = squeeze(sqrt(mean(  PGD_err2  ,[1 3]  )));
RMSE_PGD4 = squeeze(sqrt(mean(  PGD_err4  ,[1 3]  )));
RMSE_PGD6 = squeeze(sqrt(mean(  PGD_err6  ,[1 3]  )));
RMSE_PGD8 = squeeze(sqrt(mean(  PGD_err8  ,[1 3]  )));
RMSE_PGD10 = squeeze(sqrt(mean(  PGD_err10  ,[1 3]  )));
RMSE_MIM2 = squeeze(sqrt(mean(  MIM_err2  ,[1 3]  )));
RMSE_MIM4 = squeeze(sqrt(mean(  MIM_err4  ,[1 3]  )));
RMSE_MIM6 = squeeze(sqrt(mean(  MIM_err6  ,[1 3]  )));
RMSE_MIM8 = squeeze(sqrt(mean(  MIM_err8  ,[1 3]  )));
RMSE_MIM10 = squeeze(sqrt(mean(  MIM_err10  ,[1 3]  )));


figure;hold on;
plot(RMSE_PGD2,'-o');
plot(RMSE_PGD4,'-o');
plot(RMSE_PGD6,'-o');
plot(RMSE_PGD8,'-o');
plot(RMSE_PGD10,'-o');
ax = gca;
ax.YScale = 'log';
legend('1','2','3');

figure;hold on;
plot(RMSE_MIM2,'-o');
plot(RMSE_MIM4,'-o');
plot(RMSE_MIM6,'-o');
plot(RMSE_MIM8,'-o');
plot(RMSE_MIM10,'-o');
ax = gca;
ax.YScale = 'log';
legend('1','2','3');



%% Sucess rate
dbf_err = abs(fai_dbf-DOAs_Test);
music_err = abs(fai_music1-DOAs_Test);
omp_err = abs(fai_omp-DOAs_Test);
rmusic_err = abs(fai_rmusic-DOAs_Test);
anm_err = abs(fai_anm-DOAs_Test);
Ours = abs(pre_doa-DOAs_Test);
PGD_err2 = abs(PGD_doa2-DOAs_Test);
PGD_err4 = abs(PGD_doa4-DOAs_Test);
PGD_err6 = abs(PGD_doa6-DOAs_Test);
PGD_err8 = abs(PGD_doa8-DOAs_Test);
PGD_err10 = abs(PGD_doa10-DOAs_Test);
MIM_err2 = abs(MIM_doa2-DOAs_Test);
MIM_err4 = abs(MIM_doa4-DOAs_Test);
MIM_err6 = abs(MIM_doa6-DOAs_Test);
MIM_err8 = abs(MIM_doa8-DOAs_Test);
MIM_err10 = abs(MIM_doa10-DOAs_Test);

thre=0.5;
abs_dbf = sum(  dbf_err >=thre )/times;
abs_omp = sum(  music_err >=thre )/times;
abs_rmusic = sum(  omp_err >=thre )/times;
abs_anm = sum(  rmusic_err >=thre )/times;
abs_music = sum(  anm_err >=thre )/times;
abs_ours = sum(  Ours >=thre )/times;
abs_PGD2 = sum(  PGD_err2 >=thre )/times;
abs_PGD4 = sum(  PGD_err4 >=thre )/times;
abs_PGD6 = sum(  PGD_err6 >=thre )/times;
abs_PGD8 = sum(  PGD_err8 >=thre )/times;
abs_PGD10 = sum(  PGD_err10 >=thre )/times;
abs_MIM2 = sum(  MIM_err2 >=thre )/times;
abs_MIM4 = sum(  MIM_err4 >=thre )/times;
abs_MIM6 = sum(  MIM_err6 >=thre )/times;
abs_MIM8 = sum(  MIM_err8 >=thre )/times;
abs_MIM10 = sum(  MIM_err10 >=thre )/times;


PGD_box = [abs_PGD2;abs_PGD4;abs_PGD6;abs_PGD8;abs_PGD10];
MIM_box = [abs_MIM2;abs_MIM4;abs_MIM6;abs_MIM8;abs_MIM10];

colors = [
    0.0000  0.4470  0.7410;   % 1 蓝色
    0.8500  0.3250  0.0980;   % 2 橙红
    0.9290  0.6940  0.1250;   % 3 黄色
    0.4940  0.1840  0.5560;   % 4 紫色
    0.4660  0.6740  0.1880;   % 5 绿色
    0.3010  0.7450  0.9330;   % 6 青蓝色
    0.6350  0.0780  0.1840;   % 7 深红色
    0.2500  0.2500  0.2500;   % 8 深灰色
    0.0000  0.6000  0.4460;   % 9 蓝绿色
    0.6000  0.4000  0.0000;   % 10 棕色
];
str = {'-d','-o','-s','-x','-v','-^','-p','-p'};

RMSE_DOA = [RMSE_music;RMSE_ours;RMSE_PGD2;RMSE_MIM2;RMSE_PGD6;RMSE_MIM6;RMSE_PGD10;RMSE_MIM10;];
figure;hold on;box on; grid on;
plot(Snap_range,RMSE_dbf,'-x','Color',colors(1,:),'linewidth',1.8);
plot(Snap_range,RMSE_music,'-d','Color',colors(2,:),'linewidth',1.8);
plot(Snap_range,RMSE_omp,'-+','Color',colors(3,:),'linewidth',1.8);
plot(Snap_range,RMSE_rmusic,'-o','Color',colors(4,:),'linewidth',1.8);
plot(Snap_range,RMSE_anm,'--','Color',colors(5,:),'linewidth',1.8);
plot(Snap_range,RMSE_ours,'-*','Color',colors(6,:),'linewidth',1.8);
plot(Snap_range,RMSE_PGD2,'-s','Color',colors(7,:),'linewidth',1.8);
plot(Snap_range,RMSE_MIM2,'-.','Color',colors(8,:),'linewidth',1.8);
% plot(Snap_range,RMSE_PGD4,'-x','Color',colors(7,:),'linewidth',1.8);
% plot(Snap_range,RMSE_MIM4,':','Color',colors(8,:),'linewidth',1.8);
plot(Snap_range,RMSE_PGD10,'-^','Color',colors(9,:),'linewidth',1.8);
plot(Snap_range,RMSE_MIM10,'--','Color',colors(10,:),'linewidth',1.8);
ax = gca;ax.YScale = 'log';
xlabel('Snapshot ','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
ylabel('RMSE ( ° )','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
legend({ 'DBF','MUSIC', 'OMP','RMUSIC','ANM','DL','PGD I = 2',  'MIM I = 2','PGD I = 10','MIM I = 10'},   ...
    'Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',2);%'PGD I = 4','MIM I = 4',
grid on; ylim([0.0076,2]);
grid minor;
xlim([10,210]);xticks(Snap_range);xticklabels(string(Snap_range));
set(gca,'FontSize',13,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');

figure;t = tiledlayout(2,1);
t.TileSpacing = 'compact';
t.Padding = 'compact';
nexttile;
plot(Snap_range,RMSE_dbf,'-x','Color',colors(1,:),'linewidth',1.8);hold on;box on; grid on;
plot(Snap_range,RMSE_music,'-d','Color',colors(2,:),'linewidth',1.8);
plot(Snap_range,RMSE_omp,'-+','Color',colors(3,:),'linewidth',1.8);
plot(Snap_range,RMSE_rmusic,'-o','Color',colors(4,:),'linewidth',1.8);
plot(Snap_range,RMSE_anm,'--','Color',colors(5,:),'linewidth',1.8);
plot(Snap_range,RMSE_ours,'-*','Color',colors(6,:),'linewidth',1.8);
% xlabel('Snapshot ','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
% ylabel('RMSE ( ° )','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
title('DOA Estimators','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
legend({ 'DBF','MUSIC', 'OMP','RMUSIC','ANM','DL'}, 'Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',2);
xlim([10,210]);xticks(Snap_range);xticklabels(string(Snap_range));
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
grid minor;

nexttile;
plot(Snap_range,RMSE_PGD2,'-s','Color',colors(7,:),'linewidth',1.8);hold on;box on; grid on;
plot(Snap_range,RMSE_MIM2,'-.','Color',colors(8,:),'linewidth',1.8);
% plot(Snap_range,RMSE_PGD4,'-x','Color',colors(7,:),'linewidth',1.8);
% plot(Snap_range,RMSE_MIM4,':','Color',colors(8,:),'linewidth',1.8);
plot(Snap_range,RMSE_PGD10,'-^','Color',colors(9,:),'linewidth',1.8);
plot(Snap_range,RMSE_MIM10,'--','Color',colors(10,:),'linewidth',1.8);
% xlabel('Snapshot ','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
% ylabel('RMSE ( ° )','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
title('Adversarial Attacks','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
legend({ 'PGD I = 2',  'MIM I = 2','PGD I = 10','MIM I = 10'},   ...
    'Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',2);
xlim([10,210]);xticks(Snap_range);xticklabels(string(Snap_range));
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
grid minor;

xlabel(t, 'Snapshot', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
ylabel(t, 'RMSE (°)', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
fig = gcf;
savename = 'Snap';savefig(fig,[savename,'.fig']);saveas(fig,[savename,'.eps'],'epsc');

figure;hold on;box on; grid on;
plot(Snap_range,abs_music*100,'-d','linewidth',1.8);
plot(Snap_range,abs_ours*100,'-o','linewidth',1.8);

plot(Snap_range,abs_PGD2*100,'-s','Color',colors(3,:),'linewidth',1.8);
plot(Snap_range,abs_MIM2*100,'-s','Color',colors(4,:),'linewidth',1.8);
plot(Snap_range,abs_PGD6*100,'-x','Color',colors(5,:),'linewidth',1.8);
plot(Snap_range,abs_MIM6*100,'-x','Color',colors(6,:),'linewidth',1.8);
plot(Snap_range,abs_PGD10*100,'-v','Color',colors(7,:),'linewidth',1.8);
plot(Snap_range,abs_MIM10*100,'-v','Color',colors(8,:),'linewidth',1.8);
ax = gca;
ax.YScale = 'log';
xlabel('Snapshot','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
ylabel('RMSE ( ° )','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
legend({ 'MUSIC', 'VIT Learning','PGD I = 2',  'MIM I = 2','PGD I = 6','MIM I = 6','PGD I = 10','MIM I = 10'},   ...
    'Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',2);
grid on; 
ylim([0.005,2]);





