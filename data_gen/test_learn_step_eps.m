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
for ii = 1:size(Rx_Test,1)
    DOAs(ii,1) = theta(  max(Test_Labels(ii, :)) ==  Test_Labels(ii, :) ) ;
end

result_dir = 'outputs/epoch100_batchsize200_blocksize10_Test';
steps = [2 4 6 8 10];
eps_values = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3];
theta = theta(:);       % 搜索角度，保证是列向量
DOAs = DOAs(:);         % 真实 DOA，保证是列向量
num_steps = length(steps);
num_eps = length(eps_values);
num_samples = length(DOAs);
% 结果矩阵:% 第1维: 样本% 第2维: step% 第3维: eps
PGD_doa_all = zeros(num_samples, num_steps, num_eps);
MIM_doa_all = zeros(num_samples, num_steps, num_eps);
% =========================
for s = 1:num_steps

    step = steps(s);

    for e = 1:num_eps

        eps_val = eps_values(e);

        % =========================
        % 构造 Python list 风格的 eps 文件名
        % 例如:
        % eps=0.01 -> [0.01]
        % eps=0.1  -> [0.1]
        % eps=1    -> [1.0]
        % eps=2    -> [2.0]
        % =========================
        if abs(eps_val - round(eps_val)) < 1e-12
            eps_tag = sprintf('[%.1f]', eps_val);
        else
            eps_tag = sprintf('[%g]', eps_val);
        end

        % =========================
        % PGD
        % =========================
        pgd_file = fullfile(result_dir, ...
            sprintf('XT_PGD_attack_results%d_%s.mat', step, eps_tag));

        if exist(pgd_file, 'file')
            data_pgd = load(pgd_file, 'outputs_attack');
            PGD_result = data_pgd.outputs_attack;

            [~, idx_pgd] = max(PGD_result, [], 2);
            PGD_doa_all(:, s, e) = theta(idx_pgd);
        else
            warning('PGD file not found: %s', pgd_file);
            PGD_doa_all(:, s, e) = NaN;
        end
    end
end

% =========================
steps = [2 4 6 8 10 12 14 16];num_steps = length(steps);
for s = 1:num_steps

    step = steps(s);

    for e = 1:num_eps

        eps_val = eps_values(e);

        % =========================
        % 构造 Python list 风格的 eps 文件名
        % 例如:
        % eps=0.01 -> [0.01]
        % eps=0.1  -> [0.1]
        % eps=1    -> [1.0]
        % eps=2    -> [2.0]
        % =========================
        if abs(eps_val - round(eps_val)) < 1e-12
            eps_tag = sprintf('[%.1f]', eps_val);
        else
            eps_tag = sprintf('[%g]', eps_val);
        end

        % =========================
        % MIM
        % =========================
        mim_file = fullfile(result_dir, ...
            sprintf('XT_MIM_attack_results%d_%s.mat', step, eps_tag));

        if exist(mim_file, 'file')
            data_mim = load(mim_file, 'outputs_attack');
            MIM_result = data_mim.outputs_attack;

            [~, idx_mim] = max(MIM_result, [], 2);
            MIM_doa_all(:, s, e) = theta(idx_mim);
        else
            warning('MIM file not found: %s', mim_file);
            MIM_doa_all(:, s, e) = NaN;
        end

    end
end
% =========================
% Error and RMSE
% =========================
PGD_err_all = abs(PGD_doa_all - DOAs);
MIM_err_all = abs(MIM_doa_all - DOAs);

% RMSE 结果:
% 行对应 steps
% 列对应 eps_values
PGD_RMSE = squeeze(sqrt(mean(PGD_err_all.^2, 1, 'omitnan')));
MIM_RMSE = squeeze(sqrt(mean(MIM_err_all.^2, 1, 'omitnan')));

min_error = 1;max_error = 4;

PGD_success = (PGD_err_all >= min_error) & (PGD_err_all <= max_error);
MIM_success = (MIM_err_all >= min_error) & (MIM_err_all <= max_error);

% 如果有 NaN，需要排除
PGD_valid = ~isnan(PGD_err_all);
MIM_valid = ~isnan(MIM_err_all);

PGD_success_rate = squeeze(sum(PGD_success & PGD_valid, 1) ./ sum(PGD_valid, 1));
MIM_success_rate = squeeze(sum(MIM_success & MIM_valid, 1) ./ sum(MIM_valid, 1));

% 转成百分比
PGD_success_rate_percent = PGD_success_rate * 100;
MIM_success_rate_percent = MIM_success_rate * 100;


in =4;
load(fullfile(result_dir, ['XT_PGD_attack_results',num2str(in),'_[0.01].mat']), 'Xt_attack');
Xt_attack1 = Xt_attack;
load(fullfile(result_dir, ['XT_PGD_attack_results',num2str(in),'_[0.05].mat']), 'Xt_attack');
Xt_attack2 = Xt_attack;
load(fullfile(result_dir, ['XT_PGD_attack_results',num2str(in),'_[0.1].mat']), 'Xt_attack');
Xt_attack3 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[0.2].mat']), 'Xt_attack');
Xt_attack4 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[0.3].mat']), 'Xt_attack');
Xt_attack5 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[0.4].mat']), 'Xt_attack');
Xt_attack6 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[0.5].mat']), 'Xt_attack');
Xt_attack7 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[1.0].mat']), 'Xt_attack');
Xt_attack8 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[2.0].mat']), 'Xt_attack');
Xt_attack9 = Xt_attack;
load(fullfile(result_dir,['XT_PGD_attack_results',num2str(in),'_[3.0].mat']), 'Xt_attack');
Xt_attack10 = Xt_attack;
in =16;
load(fullfile(result_dir, ['XT_MIM_attack_results',num2str(in),'_[0.01].mat']), 'Xt_attack');
Xt_attack11 = Xt_attack;
load(fullfile(result_dir, ['XT_MIM_attack_results',num2str(in),'_[0.05].mat']), 'Xt_attack');
Xt_attack22 = Xt_attack;
load(fullfile(result_dir, ['XT_MIM_attack_results',num2str(in),'_[0.1].mat']), 'Xt_attack');
Xt_attack33 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[0.2].mat']), 'Xt_attack');
Xt_attack44 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[0.3].mat']), 'Xt_attack');
Xt_attack55 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[0.4].mat']), 'Xt_attack');
Xt_attack66 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[0.5].mat']), 'Xt_attack');
Xt_attack77 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[1.0].mat']), 'Xt_attack');
Xt_attack88 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[2.0].mat']), 'Xt_attack');
Xt_attack99 = Xt_attack;
load(fullfile(result_dir,['XT_MIM_attack_results',num2str(in),'_[3.0].mat']), 'Xt_attack');
Xt_attack1010 = Xt_attack;

se = 200; n = 3;
figure('Color','w','Position',[100 150 630 300]);t = tiledlayout(1,2);
t.TileSpacing = 'compact';
t.Padding = 'compact';
nexttile;
hold on;box on;

plot(1:50,real(squeeze(Xt_attack1(se,n,:))));
plot(1:50,real(squeeze(Xt_attack2(se,n,:))));
plot(1:50,real(squeeze(Xt_attack3(se,n,:))));
plot(1:50,real(squeeze(Xt_attack4(se,n,:))));
plot(1:50,real(squeeze(Xt_attack5(se,n,:))));
plot(1:50,real(squeeze(Xt_attack6(se,n,:))));
plot(1:50,real(squeeze(Xt_attack7(se,n,:))));
plot(1:50,real(squeeze(Xt_attack8(se,n,:))));
plot(1:50,real(squeeze(Xt_attack9(se,n,:))));
plot(1:50,real(squeeze(Xt_attack10(se,n,:))));
h1 = plot(1:50,real(squeeze(Xt_Test(se,n,:))),'c-','LineWidth',1.);
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
title( 'PGD', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
legend([h1],'Signal','Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',5);

grid minor;ylim([-7,5]);xlim([1,50]);xticks([1,10,20,30,40,50]);

nexttile;
hold on;box on;

plot(1:50,real(squeeze(Xt_attack11(se,n,:))));
plot(1:50,real(squeeze(Xt_attack22(se,n,:))));
plot(1:50,real(squeeze(Xt_attack33(se,n,:))));
plot(1:50,real(squeeze(Xt_attack44(se,n,:))));
plot(1:50,real(squeeze(Xt_attack55(se,n,:))));
plot(1:50,real(squeeze(Xt_attack66(se,n,:))));
plot(1:50,real(squeeze(Xt_attack77(se,n,:))));
plot(1:50,real(squeeze(Xt_attack88(se,n,:))));
plot(1:50,real(squeeze(Xt_attack99(se,n,:))));
plot(1:50,real(squeeze(Xt_attack1010(se,n,:))));
plot(1:50,real(squeeze(Xt_Test(se,n,:))),'c-','LineWidth',1.);
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
title( 'MIM', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
legend('\epsilon = 0.01','\epsilon = 0.05','\epsilon = 0.1','\epsilon = 0.2','\epsilon = 0.3','\epsilon = 0.4','\epsilon = 0.5','\epsilon = 1',...
    '\epsilon = 2','\epsilon = 3','Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',5);
grid minor;ylim([-7,5]);xlim([1,50]);xticks([1,10,20,30,40,50]);



ylabel(t, 'Real Part', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
xlabel( t,'Snapshot', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
fig = gcf;
savename = 'Amp';savefig(fig,[savename,'.fig']);saveas(fig,[savename,'.eps'],'epsc');
%% Phase
se = 200; n = 3;
A_sita0=exp(1j*pi*[0:N-1]'*sind(DOAs_Test(se,1)));

figure('Color','w','Position',[100 150 630 300]);t = tiledlayout(1,2);
t.TileSpacing = 'compact';
t.Padding = 'compact';
nexttile;
hold on;box on;
plot(1:24,phase(squeeze(Xt_attack1(se,:,n))  /squeeze(Xt_attack1(se,1,n)) )  ,'-' );
plot(1:24,phase(squeeze(Xt_attack2(se,:,n))  /squeeze(Xt_attack2(se,1,n))  ) , '-');
plot(1:24,phase(squeeze(Xt_attack3(se,:,n))  /squeeze(Xt_attack3(se,1,n))  ) , '-');
plot(1:24,phase(squeeze(Xt_attack4(se,:,n))  /squeeze(Xt_attack4(se,1,n))   ) ,'-');
plot(1:24,phase(squeeze(Xt_attack5(se,:,n))  /squeeze(Xt_attack5(se,1,n))   ) ,'-');
plot(1:24,phase(squeeze(Xt_attack6(se,:,n))  /squeeze(Xt_attack6(se,1,n))   ), '-');
plot(1:24,phase(squeeze(Xt_attack7(se,:,n))  /squeeze(Xt_attack7(se,1,n))   ), '-');
plot(1:24,phase(squeeze(Xt_attack8(se,:,n))  /squeeze(Xt_attack8(se,1,n))   ), '-');
plot(1:24,phase(squeeze(Xt_attack9(se,:,n))  /squeeze(Xt_attack9(se,1,n))  ) , '-');
plot(1:24,phase(squeeze(Xt_attack10(se,:,n))  /squeeze(Xt_attack10(se,1,n)) ) ,'-');
h1 = plot(1:24,phase(squeeze(A_sita0)),'m-','LineWidth',1.5);
h2 = plot(1:24,phase(squeeze(Xt_Test(se,:,n))    /squeeze(Xt_Test(se,1,n))),'c-','LineWidth',1);
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
title( 'PGD', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
legend([h1,h2],'True','Signal','Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',5);
grid minor;xlim([1,24]);ylim([-33,20]);xticks([1,5,10,15,20,24]);

nexttile;
hold on;box on;
plot(1:24,phase(squeeze(Xt_attack11(se,:,n))  /squeeze(Xt_attack11(se,1,n)) )  ,'-' );
plot(1:24,phase(squeeze(Xt_attack22(se,:,n))  /squeeze(Xt_attack22(se,1,n))  ) , '-');
plot(1:24,phase(squeeze(Xt_attack33(se,:,n))  /squeeze(Xt_attack33(se,1,n))  ) , '-');
plot(1:24,phase(squeeze(Xt_attack44(se,:,n))  /squeeze(Xt_attack44(se,1,n))   ) ,'-');
plot(1:24,phase(squeeze(Xt_attack55(se,:,n))  /squeeze(Xt_attack55(se,1,n))   ) ,'-');
plot(1:24,phase(squeeze(Xt_attack66(se,:,n))  /squeeze(Xt_attack66(se,1,n))   ), '-');
plot(1:24,phase(squeeze(Xt_attack77(se,:,n))  /squeeze(Xt_attack77(se,1,n))   ), '-');
plot(1:24,phase(squeeze(Xt_attack88(se,:,n))  /squeeze(Xt_attack88(se,1,n))   ), '-');
plot(1:24,phase(squeeze(Xt_attack99(se,:,n))  /squeeze(Xt_attack99(se,1,n))  ) , '-');
plot(1:24,phase(squeeze(Xt_attack1010(se,:,n))  /squeeze(Xt_attack1010(se,1,n)) ) ,'-');
plot(1:24,phase(squeeze(A_sita0)),'m-','LineWidth',1.5);
plot(1:24,phase(squeeze(Xt_Test(se,:,n))    /squeeze(Xt_Test(se,1,n))),'c-','LineWidth',1);
set(gca,'FontSize',12,'LineWidth',1.2,   'GridAlpha',0.25,'MinorGridAlpha',0.15,    'Box','on');
title( 'MIM', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
grid minor;xlim([1,24]);
legend('\epsilon = 0.01','\epsilon = 0.05','\epsilon = 0.1','\epsilon = 0.2','\epsilon = 0.3','\epsilon = 0.4','\epsilon = 0.5','\epsilon = 1',...
    '\epsilon = 2','\epsilon = 3','Orientation','horizontal', 'FontWeight','bold',  'FontSize',12, 'FontName','Times New Roman', 'Box','on','NumColumns',5);
xlim([1,24]);ylim([-33,20]);xticks([1,5,10,15,20,24]);
grid minor;

xlabel(t, 'Array Index', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
ylabel( t,'Phase ( ° )', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');grid minor;
fig = gcf;
savename = 'Phase';savefig(fig,[savename,'.fig']);saveas(fig,[savename,'.eps'],'epsc');