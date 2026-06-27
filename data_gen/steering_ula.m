function a = steering_ula(theta, N, d, lambda)
% ULA steering vector
%
% theta is in degrees.

    n = (0:N-1).';

    a = exp(1j * 2*pi*d/lambda * n * sind(theta));

    % normalization
    a = a / sqrt(N);
end