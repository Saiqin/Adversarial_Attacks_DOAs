clc;close all;%clear all;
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
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results2.mat outputs_attack
PGD_result2 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results4.mat outputs_attack
PGD_result4 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results6.mat outputs_attack
PGD_result6 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results8.mat outputs_attack
PGD_result8 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_PGD_attack_results10.mat outputs_attack
PGD_result10 = outputs_attack;

load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results2.mat outputs_attack
MIM_result2 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results4.mat outputs_attack
MIM_result4 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results6.mat outputs_attack
MIM_result6 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results8.mat outputs_attack
MIM_result8 = outputs_attack;
load outputs/epoch100_batchsize200_blocksize10_Test/XT_MIM_attack_results10.mat outputs_attack
MIM_result10 = outputs_attack;


for ii = 1:size(Rx_Test,1)
    % X = squeeze(Xt_Test(ii,:,:));R_sig = X*X'/size(X,2);%a = exp(1j*2*pi*d/lamda.*[0:N-1]'.*sind(serch_range));
    % [U,~] = eig(R_sig);    u = U(:,end);
    % DOAs(ii,1) = theta(  max(Test_Labels(ii, :)) ==  Test_Labels(ii, :) ) ;
    % [fai_dbf(ii,1),spe]=DBF(serch_range,X,N,1);
    % [fai_music1(ii,1),spe]=MUSIC_DOA(serch_range,X,N,1);
    % % [fai_music1(ii,1),spe]=MUSIC_DOA(serch_range,squeeze(Xt_attack(ii,:,:)),N,1);
    % [fai_omp(ii,1),spe]=OMP_DOA(serch_range,X,N,d,lamda,1);%DOA_OMP(u, a, 1e-4);%
    % [fai_rmusic(ii,1)]=RootMUSIC_DOA(serch_range,X,N,d,lamda,1);
    % [fai_anm(ii,1)]=ANM_DOA(serch_range,X,N,1);
    % pre_doa(ii,1) = theta(  max(outputs_label_test(ii, :)) ==  outputs_label_test(ii, :) ) ;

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

save DOAS.mat DOAs fai_dbf fai_music1 fai_omp fai_rmusic fai_anm pre_doa...
    PGD_doa2 PGD_doa4 PGD_doa6 PGD_doa8 PGD_doa10 MIM_doa2 MIM_doa4 MIM_doa6 MIM_doa8 MIM_doa10

se = 1:180;
figure;hold on;grid on; box on;
plot(se,DOAs_Test(se),'-');
plot(se,fai_dbf(se),'.');

plot(se,DOAs_Test(se),'-');
plot(se,fai_music1(se),'.');

plot(se,DOAs_Test(se),'-');
plot(se,pre_doa(se),'.');

plot(se,DOAs_Test(se),'-');
plot(se,PGD_doa2(se),'.');

dbf_err = (fai_dbf-DOAs_Test).^2;
music_err = (fai_music1-DOAs_Test).^2;
omp_err = (fai_omp-DOAs_Test).^2;
rmusic_err = (fai_rmusic-DOAs_Test).^2;
anm_err = (fai_anm-DOAs_Test).^2;
Ours = (pre_doa-DOAs).^2;
PGD_err2 = (PGD_doa2-DOAs).^2;
PGD_err4 = (PGD_doa4-DOAs).^2;
PGD_err6 = (PGD_doa6-DOAs).^2;
PGD_err8 = (PGD_doa8-DOAs).^2;
PGD_err10 = (PGD_doa10-DOAs).^2;
MIM_err2 = (MIM_doa2-DOAs).^2;
MIM_err4 = (MIM_doa4-DOAs).^2;
MIM_err6 = (MIM_doa6-DOAs).^2;
MIM_err8 = (MIM_doa8-DOAs).^2;
MIM_err10 = (MIM_doa10-DOAs).^2;

RMSE_dbf = squeeze(sqrt(mean(  dbf_err  )));
RMSE_music = squeeze(sqrt(mean(  music_err  )));
RMSE_omp = squeeze(sqrt(mean(  omp_err  )));
RMSE_rmusic = squeeze(sqrt(mean( rmusic_err  )));
RMSE_anm = squeeze(sqrt(mean(  anm_err  )));
RMSE_ours = squeeze(sqrt(mean(  Ours  )));
RMSE_PGD2 = squeeze(sqrt(mean(  PGD_err2  )));
RMSE_PGD4 = squeeze(sqrt(mean(  PGD_err4  )));
RMSE_PGD6 = squeeze(sqrt(mean(  PGD_err6  )));
RMSE_PGD8 = squeeze(sqrt(mean(  PGD_err8  )));
RMSE_PGD10 = squeeze(sqrt(mean(  PGD_err10  )));
RMSE_MIM2 = squeeze(sqrt(mean(  MIM_err2  )));
RMSE_MIM4 = squeeze(sqrt(mean(  MIM_err4  )));
RMSE_MIM6 = squeeze(sqrt(mean(  MIM_err6  )));
RMSE_MIM8 = squeeze(sqrt(mean(  MIM_err8  )));
RMSE_MIM10 = squeeze(sqrt(mean(  MIM_err10  )));

figure;hold on;grid on; box on;
plot(se,DOAs_Test(se),'-');
plot(se,MIM_doa2(se),'.');


se = 1:270;
figure('Color','w','Position',[100 150 580 300]);t = tiledlayout(2,2);
t.TileSpacing = 'compact';
t.Padding = 'compact';
nexttile;
plot(se,DOAs_Test(se),'-');hold on;
plot(se,fai_dbf(se),'.');
title('DBF','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
grid minor;xlim([1,270]);
nexttile;
plot(se,DOAs_Test(se),'-');hold on;
plot(se,pre_doa(se),'.');
title('DL','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
grid minor;xlim([1,270]);
nexttile;
plot(se,DOAs_Test(se),'-');hold on;
plot(se,PGD_doa2(se),'.');
title('PGD','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
grid minor;xlim([1,270]);
nexttile;
plot(se,DOAs_Test(se),'-');hold on;
plot(se,MIM_doa2(se),'.');
title('MIM','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
grid minor;xlim([1,270]);
legend('True','Estimates','Orientation','horizontal', 'FontWeight','bold', ...
    'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',2);

xlabel(t, 'Sample Index', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
ylabel(t, 'DOA (°)', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
fig = gcf;
savename = 'Samples';savefig(fig,[savename,'.fig']);saveas(fig,[savename,'.eps'],'epsc');

se = 1:270;
figure('Color','w','Position',[100 150 580 300]);t = tiledlayout(2,2);
t.TileSpacing = 'compact';
t.Padding = 'compact';
nexttile;
plot(se,fai_dbf(se)-DOAs_Test(se),'.');
title('DBF','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
ylim([-5,5]);grid minor;xlim([1,270]);
nexttile;
plot(se,pre_doa(se)-DOAs(se),'.');
title('DL','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
ylim([-5,5]);grid minor;xlim([1,270]);
nexttile;
plot(se,PGD_doa2(se)-DOAs(se),'.');
title('PGD','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
ylim([-5,5]);grid minor;xlim([1,270]);
nexttile;
plot(se,MIM_doa2(se)-DOAs(se),'.');
title('MIM','FontSize',14,'FontWeight','bold','FontName','Times New Roman');
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
ylim([-5,5]);grid minor;xlim([1,270]);
% legend('True','Estimates','Orientation','horizontal', 'FontWeight','bold', 'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',2);

xlabel(t, 'Sample Index', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
ylabel(t, 'DOA Error ( ° )', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
fig = gcf;
savename = 'Samples_error';savefig(fig,[savename,'.fig']);saveas(fig,[savename,'.eps'],'epsc');

%% Sucess rate
dbf_err = abs(fai_dbf-DOAs_Test);
music_err = abs(fai_music1-DOAs_Test);
omp_err = abs(fai_omp-DOAs_Test);
rmusic_err = abs(fai_rmusic-DOAs_Test);
anm_err = abs(fai_anm-DOAs_Test);
Ours = abs(pre_doa-DOAs);
PGD_err2 = abs(PGD_doa2-DOAs);
PGD_err4 = abs(PGD_doa4-DOAs);
PGD_err6 = abs(PGD_doa6-DOAs);
PGD_err8 = abs(PGD_doa8-DOAs);
PGD_err10 = abs(PGD_doa10-DOAs);
MIM_err2 = abs(MIM_doa2-DOAs);
MIM_err4 = abs(MIM_doa4-DOAs);
MIM_err6 = abs(MIM_doa6-DOAs);
MIM_err8 = abs(MIM_doa8-DOAs);
MIM_err10 = abs(MIM_doa10-DOAs);

PGD_err_all = [PGD_err2 PGD_err4 PGD_err6 PGD_err8 PGD_err10];
PGD_success = (PGD_err_all >= 1) & (PGD_err_all <= 4);
PGD_success = sum(PGD_success)/size(Rx_Test,1)
MIM_err_all = [MIM_err2 MIM_err4 MIM_err6 MIM_err8 MIM_err10];
MIM_success = (MIM_err_all >= 1) & (MIM_err_all <= 4);
MIM_success = sum(MIM_success)/size(Rx_Test,1)



% =========================
% Prepare error data
% =========================
err_all = {
    dbf_err(:), ...
    music_err(:), ... % omp_err(:), ...% rmusic_err(:), ...
    anm_err(:), ...
    Ours(:), ...
    PGD_err2(:), ...
    PGD_err4(:), ...
    PGD_err6(:), ...
    PGD_err8(:), ...
    PGD_err10(:), ...
    MIM_err2(:), ...
    MIM_err4(:), ...
    MIM_err6(:), ...
    MIM_err8(:), ...
    MIM_err10(:)
};

labels_all = {
    'DBF', ...
    'MUSIC', ...    % 'OMP', ...    % 'RMUSIC', ...
    'ANM', ...
    'DL', ...
    'PGD {\it I}=2', ...
    'PGD {\it I}=4', ...
    'PGD {\it I}=6', ...
    'PGD {\it I}=8', ...
    'PGD {\it I}=10', ...
    'MIM {\it I}=2', ...
    'MIM {\it I}=4', ...
    'MIM {\it I}=6', ...
    'MIM {\it I}=8', ...
    'MIM {\it I}=10'
};

% =========================
% Paper-style colors
% =========================
colors_all = [
    0.0000  0.4470  0.7410;   % DBF
    0.8500  0.3250  0.0980;   % MUSIC
    % 0.9290  0.6940  0.1250;   % OMP
    % 0.4940  0.1840  0.5560;   % RMUSIC
    0.3600  0.5600  0.2200;   % ANM
    0.3010  0.7450  0.9330;   % DL

    0.6350  0.0780  0.1840;   % PGD I=2
    0.7000  0.1800  0.2600;   % PGD I=4
    0.7600  0.3000  0.3400;   % PGD I=6
    0.8200  0.4200  0.4200;   % PGD I=8
    0.8800  0.5400  0.5000;   % PGD I=10

    0.2500  0.2500  0.2500;   % MIM I=2
    0.3500  0.3500  0.3500;   % MIM I=4
    0.4500  0.4500  0.4500;   % MIM I=6
    0.5500  0.5500  0.5500;   % MIM I=8
    0.6500  0.6500  0.6500;   % MIM I=10
];

% =========================
% Convert cell data to boxplot format
% =========================
all_err = [];
group = [];

for k = 1:length(err_all)
    e = err_all{k};
    e = e(:);
    e = e(~isnan(e));
    e = e(~isinf(e));

    all_err = [all_err; e];
    group = [group; k * ones(length(e),1)];
end

% =========================
% Draw boxplot
% =========================
figure('Color','w','Position',[3310,554,676,293]);

boxplot(all_err, group, ...
    'Labels', labels_all, ...
    'Symbol', '', ...
    'Whisker', 1.5, ...
    'Widths', 0.55, ...
    'Colors', [0.20 0.20 0.20]);

ax = gca;
hold on;

% =========================
% Fill box colors
% =========================
hBox = findobj(ax, 'Tag', 'Box');
numBox = length(hBox);

for j = 1:numBox
    color_id = numBox - j + 1;

    p = patch( ...
        get(hBox(j),'XData'), ...
        get(hBox(j),'YData'), ...
        colors_all(color_id,:), ...
        'FaceAlpha', 0.20, ...
        'EdgeColor', colors_all(color_id,:), ...
        'LineWidth', 1.4);

    uistack(p, 'bottom');
end

% Median line
set(findobj(ax,'Tag','Median'), ...
    'Color', [0.8000 0.1000 0.1000], ...
    'LineWidth', 1.8);

% Whiskers and caps
set(findobj(ax,'Tag','Whisker'), ...
    'Color', [0.20 0.20 0.20], ...
    'LineWidth', 1.2);

set(findobj(ax,'Tag','Upper Whisker'), ...
    'Color', [0.20 0.20 0.20], ...
    'LineWidth', 1.2);

set(findobj(ax,'Tag','Lower Whisker'), ...
    'Color', [0.20 0.20 0.20], ...
    'LineWidth', 1.2);

set(findobj(ax,'Tag','Upper Adjacent Value'), ...
    'Color', [0.20 0.20 0.20], ...
    'LineWidth', 1.2);

set(findobj(ax,'Tag','Lower Adjacent Value'), ...
    'Color', [0.20 0.20 0.20], ...
    'LineWidth', 1.2);

% =========================
% Separator between clean and attack
% =========================
yl = ylim;
plot([6.5 6.5], yl, 'k--', 'LineWidth', 1.1);
ylim(yl);

% Optional group labels
% text(3.5, yl(2)*0.96, 'Clean DOA estimation', 'HorizontalAlignment','center', 'FontName','Times New Roman',  'FontSize',12);

text(11.5, yl(2)*1.96, 'Adversarial Attack', ...
    'HorizontalAlignment','center', ...
    'FontName','Times New Roman', ...
    'FontSize',12);


ylabel(' Error (\circ)', ...
    'FontName','Times New Roman', ...
    'FontSize',15, ...
    'FontWeight','bold');

xlabel('Method', ...
    'FontName','Times New Roman', ...
    'FontSize',15, ...
    'FontWeight','bold');

set(gca, ...
    'FontName','Times New Roman', ...
    'FontSize',12, ...
    'LineWidth',1.2, ...
    'TickLabelInterpreter','tex', ...
    'Box','on');

xtickangle(35);

grid on;
ax.YGrid = 'on';
ax.XGrid = 'off';
ax.GridAlpha = 0.18;
ax.Layer = 'top';
grid minor;
% title('DOA Estimation Error Comparison', 'FontName','Times New Roman', 'FontSize',14, 'FontWeight','normal');
savename = 'plotbox_error';savefig([savename,'.fig']);saveas(ax,[savename,'.eps'],'epsc');












%% 两个子图


err_clean = {
    dbf_err(:), ...
    music_err(:), ...
    omp_err(:), ...
    rmusic_err(:), ...
    anm_err(:), ...
    Ours(:)
};

label_clean = {'DBF','MUSIC','OMP','RMUSIC','ANM','DL'};

err_attack = {
    PGD_err2(:), ...
    PGD_err4(:), ...
    PGD_err6(:), ...
    PGD_err8(:), ...
    PGD_err10(:), ...
    MIM_err2(:), ...
    MIM_err4(:), ...
    MIM_err6(:), ...
    MIM_err8(:), ...
    MIM_err10(:)
};

label_attack = {
    'PGD {\it I} = 2', ...
    'PGD {\it I} = 4', ...
    'PGD {\it I} = 6', ...
    'PGD {\it I} = 8', ...
    'PGD {\it I} = 10', ...
    'MIM {\it I} = 2', ...
    'MIM {\it I} = 4', ...
    'MIM {\it I} = 6', ...
    'MIM {\it I} = 8', ...
    'MIM {\it I} = 10'
};

% =========================
% Paper-style colors
% =========================
colors_clean = [
    0.0000  0.4470  0.7410;   % DBF
    0.8500  0.3250  0.0980;   % MUSIC
    0.9290  0.6940  0.1250;   % OMP
    0.4940  0.1840  0.5560;   % RMUSIC
    0.3600  0.5600  0.2200;   % ANM
    0.3010  0.7450  0.9330;   % DL
];

colors_attack = [
    0.6350  0.0780  0.1840;   % PGD I=2
    0.7000  0.1800  0.2600;   % PGD I=4
    0.7600  0.3000  0.3400;   % PGD I=6
    0.8200  0.4200  0.4200;   % PGD I=8
    0.8800  0.5400  0.5000;   % PGD I=10
    0.2500  0.2500  0.2500;   % MIM I=2
    0.3500  0.3500  0.3500;   % MIM I=4
    0.4500  0.4500  0.4500;   % MIM I=6
    0.5500  0.5500  0.5500;   % MIM I=8
    0.6500  0.6500  0.6500;   % MIM I=10
];


figure('Color','w','Position',[200 120 550 400]);
t = tiledlayout(2,1);
t.TileSpacing = 'compact';
t.Padding = 'compact';

ax1 = nexttile;
beauty_boxplot(err_clean, label_clean, colors_clean);
% title('(a) DOA Estimators', 'FontName','Times New Roman',  'FontSize',13, 'FontWeight','normal');
ylim([0 5.5]);
ax2 = nexttile;
beauty_boxplot(err_attack, label_attack, colors_attack);
% title('(b) Adversarial Attack', 'FontName','Times New Roman',    'FontSize',13, 'FontWeight','normal');
ylim([0 5.5]);
xtickangle(28);

ylabel(t, 'Error (\circ)',  'FontName','Times New Roman',  'FontSize',15,     'FontWeight','bold');

figure('Color','w','Position',[200 120 550 400]);

% =========================
% Local function
% =========================
function beauty_boxplot(err_cell, labels, colors)

    all_err = [];
    group = [];

    for k = 1:length(err_cell)
        e = err_cell{k};
        e = e(:);
        e = e(~isnan(e));
        e = e(~isinf(e));

        all_err = [all_err; e];
        group = [group; k * ones(length(e),1)];
    end

    boxplot(all_err, group, ...
        'Labels', labels, ...
        'Symbol', '', ...          % remove outliers
        'Whisker', 1.5, ...
        'Widths', 0.55, ...
        'Colors', [0.20 0.20 0.20]);

    ax = gca;
    hold on;

    % Fill boxes with soft colors
    hBox = findobj(ax, 'Tag', 'Box');
    numBox = length(hBox);

    for j = 1:numBox
        color_id = numBox - j + 1;  % boxplot returns boxes in reverse order

        p = patch( ...
            get(hBox(j),'XData'), ...
            get(hBox(j),'YData'), ...
            colors(color_id,:), ...
            'FaceAlpha', 0.20, ...
            'EdgeColor', colors(color_id,:), ...
            'LineWidth', 1.4);

        uistack(p, 'bottom');
    end

    % Style lines
    set(findobj(ax,'Tag','Median'), ...
        'Color', [0.8000 0.1000 0.1000], ...
        'LineWidth', 1.8);

    set(findobj(ax,'Tag','Whisker'), ...
        'Color', [0.20 0.20 0.20], ...
        'LineWidth', 1.2);

    set(findobj(ax,'Tag','Upper Whisker'), ...
        'Color', [0.20 0.20 0.20], ...
        'LineWidth', 1.2);

    set(findobj(ax,'Tag','Lower Whisker'), ...
        'Color', [0.20 0.20 0.20], ...
        'LineWidth', 1.2);

    set(findobj(ax,'Tag','Upper Adjacent Value'), ...
        'Color', [0.20 0.20 0.20], ...
        'LineWidth', 1.2);

    set(findobj(ax,'Tag','Lower Adjacent Value'), ...
        'Color', [0.20 0.20 0.20], ...
        'LineWidth', 1.2);

    % Axis style
    set(ax, ...
        'FontName','Times New Roman', ...
        'FontSize',12, ...
        'LineWidth',1.1, ...
        'TickLabelInterpreter','tex', ...
        'Box','on');

    ax.YGrid = 'on';
    ax.XGrid = 'off';
    ax.GridLineStyle = '-';
    ax.GridAlpha = 0.18;
    ax.MinorGridAlpha = 0.08;
    ax.Layer = 'top';

end
