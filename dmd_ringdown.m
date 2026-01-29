function [lambda, b, Phi, r, b_out] = dmd_ringdown(Y, r_desired)
% DMD_RINGDOWN — Get eigenvalues and amplitudes from outputs
%
% In:
%   Y           - p x (N+1) output matrix: [y0, y1, ..., yN]
%   r_desired   - desired model rank (if not specified - automatically chosen)
%
% Out:
%   lambda      - r x 1 eigenvalue vector
%   b           - r x 1 amplitude coefficient vector (y0 ≈ Phi * b)
%   Phi         - p x r DMD-mode matrix (each column is a mode phi_i)
%   r           - model rank
%   b_out	- p x r amplitude coefficient matrix (for each output)

    if nargin < 2
        r_desired = [];
    end

    % Checking data
    [p, Np1] = size(Y);
    if Np1 < 2
        error('Нужно как минимум два снимка (y0 и y1).');
    end

    % Forming X and Xp
    X  = Y(:, 1:end-1);   % [y0, ..., y_{N-1}]
    Xp = Y(:, 2:end);     % [y1, ..., y_N]

    % SVD of X
    tol = 1e-12;
    [U, S, V] = svd(X, 'econ');
    s = diag(S);

    % Automatic choise of rank
    if isempty(r_desired)
        r = sum(s > tol * max(s));
        if r == 0, r = 1; end
    else
        r = min(r_desired, length(s));
    end

    % Rank truncation
    U_r = U(:, 1:r);
    S_r = S(1:r, 1:r);
    V_r = V(:, 1:r);

    % Approximate operator A_tilde
    A_tilde = (U_r' * Xp) * V_r / S_r;

    % Eigenvalues and eigenvectors
    [W, D] = eig(A_tilde);
    lambda = diag(D);

    % DMD-modes
    Phi = (Xp * V_r / S_r) * W;  % p x r

    % Amplitude coefficients: solving y0 = Phi * b
    y0 = Y(:, 1); 
    b = Phi \ y0;  % least squares (if Phi is not square)

    % Individual amplitude coefficients for each output
    b_out = Phi .* b.';

end
