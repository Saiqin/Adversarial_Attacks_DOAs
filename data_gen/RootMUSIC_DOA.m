function [fai_est, spe] = RootMUSIC_DOA(search_range, X, N,d, lambda,K)
% Root_MUSIC_DOA
% Root-MUSIC DOA estimation for ULA.
%
% Input:
%   search_range : angle grid, used for spectrum display and valid angle range
%   X            : received signal, size N x Snap
%   N            : number of sensors
%   K            : number of sources
%
% Output:
%   fai_est      : estimated DOA angles
%   spe          : MUSIC-type spectrum on search_range



% Make sure X is N x Snap
if size(X,1) ~= N && size(X,2) == N
    X = X.';
end

Snap = size(X,2);

R = X * X' / Snap;
R = (R + R') / 2;

[fai_est, spe] = root_music_from_cov(R, search_range, N, K, d, lambda);
end