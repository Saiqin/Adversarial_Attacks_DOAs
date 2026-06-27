function [fai_est, spe] = OMP_DOA(search_range, X, N,d,lambda, K)
% OMP_DOA
% Sparse-grid OMP DOA estimation for ULA.
%
% Input:
%   search_range : angle grid, e.g. -5.5:0.1:5.5
%   X            : received signal, size N x Snap
%   N            : number of sensors
%   K            : number of sources
%
% Output:
%   fai_est      : estimated DOA angles
%   spe          : sparse spatial spectrum on search_range


    % Make sure X is N x Snap
    if size(X,1) ~= N && size(X,2) == N
        X = X.';
    end

    M = length(search_range);
    A = zeros(N, M);

    for m = 1:M
        A(:,m) = steering_ula(search_range(m), N, d, lambda);
    end

    % Normalize atoms
    for m = 1:M
        A(:,m) = A(:,m) / (norm(A(:,m)) + eps);
    end

    R = X;
    selected_idx = [];

    for k = 1:K
        corr = A' * R;
        score = sum(abs(corr).^2, 2);

        % Avoid choosing the same atom again
        score(selected_idx) = -inf;

        [~, idx] = max(score);
        selected_idx = [selected_idx, idx];

        % Least-squares update
        S = A(:, selected_idx) \ X;

        % Residual update
        R = X - A(:, selected_idx) * S;
    end

    % Build sparse spectrum
    spe = zeros(M,1);
    source_power = sum(abs(S).^2, 2);

    for k = 1:length(selected_idx)
        spe(selected_idx(k)) = source_power(k);
    end

    if max(spe) > 0
        spe = spe / max(spe);
    end

    % Estimated angles
    [~, order] = sort(source_power, 'descend');
    fai_est = search_range(selected_idx(order));

    fai_est = fai_est(:);

    if K == 1
        fai_est = fai_est(1);
    end
end