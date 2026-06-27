function [fai_est, spe] = root_music_from_cov(R, search_range, N, K, d, lambda)
% Estimate DOA using Root-MUSIC from covariance matrix R.

    R = (R + R') / 2;

    [E, D] = eig(R);
    eig_val = real(diag(D));

    [~, idx] = sort(eig_val, 'ascend');

    En = E(:, idx(1:N-K));
    Pn = En * En';

    % Scanning MUSIC spectrum, mainly for plotting
    M = length(search_range);
    spe = zeros(M,1);

    for m = 1:M
        a = steering_ula(search_range(m), N, d, lambda);
        den = real(a' * Pn * a);
        spe(m) = 1 / (den + eps);
    end

    if max(spe) > 0
        spe = spe / max(spe);
    end

    % Root-MUSIC polynomial
    coeff = zeros(2*N-1, 1);

    for k = -(N-1):(N-1)
        coeff(k+N) = sum(diag(Pn, k));
    end

    % MATLAB roots requires descending-order polynomial coefficients
    roots_all = roots(flipud(coeff));

    % Use roots inside the unit circle and close to unit circle
    roots_inside = roots_all(abs(roots_all) < 1);

    if isempty(roots_inside)
        % fallback: use scan spectrum peaks
        [~, id_sort] = sort(spe, 'descend');
        fai_est = search_range(id_sort(1:K));
        fai_est = fai_est(:);
        if K == 1
            fai_est = fai_est(1);
        end
        return;
    end

    [~, id_root] = sort(abs(abs(roots_inside) - 1), 'ascend');
    roots_inside = roots_inside(id_root);

    % Convert roots to candidate angles
    candidate_angles = [];

    max_check = min(length(roots_inside), 6*K + 20);

    for i = 1:max_check
        z = roots_inside(i);

        % Depending on steering-vector convention, sign may be opposite.
        mu_list = [angle(z), -angle(z)];

        for q = 1:length(mu_list)
            mu = mu_list(q);

            val = mu / (2*pi*d/lambda);

            if abs(val) <= 1
                theta = asind(val);

                if theta >= min(search_range) && theta <= max(search_range)
                    candidate_angles = [candidate_angles; theta];
                end
            end
        end
    end

    if isempty(candidate_angles)
        % fallback to scan peaks
        [~, id_sort] = sort(spe, 'descend');
        fai_est = search_range(id_sort(1:K));
        fai_est = fai_est(:);
        if K == 1
            fai_est = fai_est(1);
        end
        return;
    end

    % Remove duplicated candidates
    candidate_angles = unique(round(candidate_angles, 6));

    % Rank candidates using MUSIC spectrum value
    cand_score = zeros(length(candidate_angles),1);

    for i = 1:length(candidate_angles)
        a = steering_ula(candidate_angles(i), N, d, lambda);
        cand_score(i) = 1 / (real(a' * Pn * a) + eps);
    end

    [~, id_cand] = sort(cand_score, 'descend');

    fai_est = candidate_angles(id_cand(1:min(K,length(id_cand))));
    fai_est = fai_est(:);

    if K == 1
        fai_est = fai_est(1);
    end
end