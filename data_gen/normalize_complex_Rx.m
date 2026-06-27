function [Rx_Train_norm, Rx_Test_norm, norm_param] = normalize_complex_Rx(Rx_Train, Rx_Test)
% normalize_complex_Rx
% 对复数协方差矩阵 Rx 做统一归一化：
% 实部和虚部分别使用训练集整体 mean/std
%
% 输入:
%   Rx_Train: complex array, size = [B_train, N, N] 或 [times, num_snr, N, N]
%   Rx_Test : complex array, size = [B_test, N, N]  或 [times, num_snr, N, N]
%
% 输出:
%   Rx_Train_norm: 归一化后的训练集，complex
%   Rx_Test_norm : 归一化后的测试集，complex
%   norm_param   : 保存 mean/std 的结构体

    eps_val = 1e-8;

    % 记录原始尺寸，方便最后 reshape 回去
    train_size = size(Rx_Train);
    test_size  = size(Rx_Test);

    % 如果是 4D: [times, num_snr, N, N]，转成 [times*num_snr, N, N]
    if ndims(Rx_Train) == 4
        B_train = train_size(1) * train_size(2);
        N = train_size(3);
        Rx_Train_reshape = reshape(Rx_Train, B_train, N, N);
    else
        Rx_Train_reshape = Rx_Train;
    end

    if ndims(Rx_Test) == 4
        B_test = test_size(1) * test_size(2);
        N = test_size(3);
        Rx_Test_reshape = reshape(Rx_Test, B_test, N, N);
    else
        Rx_Test_reshape = Rx_Test;
    end

    % 训练集实部 / 虚部分别统计
    train_real = real(Rx_Train_reshape);
    train_imag = imag(Rx_Train_reshape);

    mean_real = mean(train_real(:));
    std_real  = std(train_real(:)) + eps_val;

    mean_imag = mean(train_imag(:));
    std_imag  = std(train_imag(:)) + eps_val;

    % 训练集归一化
    Rx_Train_real_norm = (real(Rx_Train_reshape) - mean_real) / std_real;
    Rx_Train_imag_norm = (imag(Rx_Train_reshape) - mean_imag) / std_imag;

    % 测试集用训练集 mean/std 归一化
    Rx_Test_real_norm = (real(Rx_Test_reshape) - mean_real) / std_real;
    Rx_Test_imag_norm = (imag(Rx_Test_reshape) - mean_imag) / std_imag;

    % 合成 complex
    Rx_Train_norm = Rx_Train_real_norm + 1j * Rx_Train_imag_norm;
    Rx_Test_norm  = Rx_Test_real_norm  + 1j * Rx_Test_imag_norm;

    % 如果输入原来是 4D，就 reshape 回 4D
    if ndims(Rx_Train) == 4
        Rx_Train_norm = reshape(Rx_Train_norm, train_size);
    end

    if ndims(Rx_Test) == 4
        Rx_Test_norm = reshape(Rx_Test_norm, test_size);
    end

    % 保存归一化参数
    norm_param.mean_real = mean_real;
    norm_param.std_real  = std_real;
    norm_param.mean_imag = mean_imag;
    norm_param.std_imag  = std_imag;
end