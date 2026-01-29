%% 1. Reference system
n = 3;          % order
p = 4;          % outputs
A_true = [0.9  0.1  0.0;
          0.0  0.8  0.2;
          0.1  0.0  0.75];
C_true = randn(p, n);  % observable matrix

%% 2. Generating data
N = 150;
x0 = randn(n, 1);
X = zeros(n, N+1);
Y = zeros(p, N+1);

X(:,1) = x0;
Y(:,1) = C_true * x0;
for k = 1:N
    X(:,k+1) = A_true * X(:,k);
    Y(:,k+1) = C_true * X(:,k+1);
end

%% 3. Applying DMD
[lambda_dmd, b_dmd, Phi, r, ~] = dmd_ringdown(Y, n);

%% 4. Comparing eigenvalues
lambda_true = eig(A_true);

fprintf('True eigenvalues:\n');
disp(sort(lambda_true, 'descend'));

fprintf('DMD-estimation of eigenvalues:\n');
disp(sort(lambda_dmd, 'descend'));

%% 5. Ckecking y0 reconstruction
y0_rec = Phi * b_dmd;
err_y0 = norm(Y(:,1) - y0_rec) / norm(Y(:,1));
fprintf('Reconstruction error y0: %.2e\n', err_y0);

%% 6. Prediction
Y_rec = zeros(p, N+1);
for k = 0:N
    Y_rec(:, k+1) = Phi * (b_dmd .* (lambda_dmd .^ k));
end

% Prediction error
rel_err = norm(Y - Y_rec, 'fro') / norm(Y, 'fro');
fprintf('Relative prediction error: %.2e\n', rel_err);

%% 7. Visualization
figure;
k_vec = 0:N;
plot(k_vec, Y(1,:), 'b-o', k_vec, Y_rec(1,:), 'r--x');
legend('True y_1', 'DMD-reconstruction');
xlabel('Time k'); ylabel('y_1(k)');
title('DMD-reconstruction of output y_1');
grid on;
