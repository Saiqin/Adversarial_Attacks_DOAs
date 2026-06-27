function [fai_est ] = ANM_DOA(search_range, X, N, K, gamma)
% ANM_DOA
% Gridless ANM-like DOA estimation using Toeplitz covariance fitting.
%
% This function requires CVX.
%
% Input:
%   search_range : angle grid, used only for spectrum display
%   X            : received signal, size N x Snap
%   N            : number of sensors
%   K            : number of sources
%   gamma        : regularization parameter, optional
%
% Output:
%   fai_est      : estimated DOA angles
%   spe          : spectrum after ANM covariance reconstruction
%   T_anm        : reconstructed Toeplitz covariance matrix

    d = 1;
    lambda = 2;

    % Make sure X is N x Snap
    if size(X,1) ~= N && size(X,2) == N
        X = X.';
    end

    Snap = size(X,2);

    R = X * X' / Snap;
    R = (R + R') / 2;

    if nargin < 5 || isempty(gamma)
        gamma = 1e-3 * real(trace(R)) / N;
    end

    % CVX-based Toeplitz covariance fitting
    cvx_begin sdp quiet
        variable T_anm(N,N) hermitian toeplitz
        minimize( 0.5 * square_pos(norm(T_anm - R, 'fro')) + gamma * real(trace(T_anm)) )
        subject to
            T_anm >= 0;
    cvx_end

    T_anm = full(T_anm);
    T_anm = (T_anm + T_anm') / 2;

    [fai_est, ~] = MUSIC_DOA(search_range, T_anm, N, K);
end