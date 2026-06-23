%% 基于均匀圆阵的稀疏贝叶斯学习DOA估计
% 参考文献: Off-Grid Direction of Arrival Estimation 
% Using Sparse Bayesian Inference
clc; clear; close all;

%% ==================== 1. 系统参数 ====================
C     = 3e8;
f0    = 1647e6;
lambda = C / f0;
M     = 5;
R     = 0.13;
T     = 1024;

% 圆阵阵元角度（M×1列向量）
phi_m = (2*pi*(0:M-1)/M).';   % M×1

% 导向矢量系数
coeff = -2*pi*f0*R/C;

%% ==================== 2. 真实DOA与接收数据 ====================
theta_true_deg = [ 18.5,72.3,148.7];
theta_true     = theta_true_deg * pi/180;
K              = length(theta_true);

% 源信号
S = (randn(K,T) + 1j*randn(K,T)) / sqrt(2);

% 无噪声接收数据（圆阵导向矢量）
Y_clean = zeros(M, T);
for k = 1:K
    a = exp(1j * coeff * cos(phi_m - theta_true(k)));  % M×1
    Y_clean = Y_clean + a * S(k,:);
end

% 加噪
SNR = 15;
Y = awgn(Y_clean, SNR, 'measured');
Y = Y / norm(Y,'fro');

%% ==================== 3. 过完备字典（圆阵）====================
r        = 1;                         % 网格间隔（度）
grid_deg = 0 : r : 360-r;            % 圆阵覆盖全方位 0~360°
N        = length(grid_deg);
grid_rad = grid_deg * pi/180;         % 1×N

% 导向矢量矩阵 A（M×N）
% phi_m: M×1,  grid_rad: 1×N  
A = exp(1j * coeff * cos(phi_m - grid_rad));

% 导数矩阵 B = dA/dθ_deg（M×N）
% dA/dθ_rad = A .* (j*coeff*sin(phi_m - grid_rad))
% dA/dθ_deg = dA/dθ_rad * (π/180)
B = A .* (1j * coeff * sin(phi_m - grid_rad)) * (pi/180);

%% ==================== 4. 初始化 ====================
alpha  = ones(N,1);
alpha0 = 100 / mean(var(Y));
beta   = zeros(N,1);

%10db
rho    = 0.01;
c_h    = 1e-4;
d_h    = 1e-4;
maxIter = 3000;
tol     = 1e-4;

% %5db
% rho    = 0.01;
% c_h    = 1e-4;
% d_h    = 1e-4;
% maxIter = 3000;
% tol     = 1e-4;

% %0db
% rho    = 0.01;
% c_h    = 1e-4;
% d_h    = 1e-2;
% maxIter = 4000;
% tol     = 1e-4;

% %-5db
% rho    = 0.01;
% c_h    = 1e-4;
% d_h    = 1e-2;
% maxIter = 4000;
% tol     = 1e-4;

% %-10db
% rho    = 0.01;
% c_h    = 1e-4;
% d_h    = 1e-1;
% maxIter = 4000;
% tol     = 1e-4;

% %-15db
% rho    = 0.01;
% c_h    = 1e-4;
% d_h    = 1e-0;
% maxIter = 4000;
% tol     = 1e-4;

%% ==================== 5. OGSBI主迭代 ====================
fprintf('开始OGSBI迭代（圆阵）...\n');

for iter = 1:maxIter
    alpha_old = alpha;

    % ----- E-step -----
    Phi   = A + B * diag(beta);
    Lam   = diag(alpha);
    C_mat = (1/alpha0)*eye(M) + Phi*Lam*Phi';
    Sigma = Lam - Lam*Phi'*(C_mat\(Phi*Lam));
    mu    = alpha0 * Sigma * Phi' * Y;

    % ----- M-step：更新 alpha -----
    rho_bar = rho / T;
    s       = sum(abs(mu).^2,2)/T + real(diag(Sigma));
    alpha   = (sqrt(1 + 4*rho_bar*s) - 1) / (2*rho_bar);

    % ----- M-step：更新 alpha0 -----
    gamma_n = 1 - diag(Sigma)./alpha;
    res     = norm(Y - Phi*mu,'fro')^2 + T*(1/alpha0)*sum(gamma_n);
    alpha0  = (M*T + c_h - 1) / (res + d_h);

    % ----- 更新 beta（离网偏移）-----
    [~, idx] = findpeaks(abs(alpha),'SortStr','descend','NPeaks',K);
    if isempty(idx) || length(idx) < K
        [~, idx] = sort(alpha,'descend');
        idx = idx(1:K);
    end

    B_a   = B(:,idx);
    mu_a  = mu(idx,:);
    Sig_a = Sigma(idx,idx);

    P   = real((B_a'*B_a) .* (mu_a*mu_a' + T*Sig_a));
    v1  = real(sum(conj(mu_a).*(B_a'*(Y - A*mu)),2));
    v2  = T * real(diag(B_a'*A*Sigma(:,idx)));
    v_a = v1 - v2;

    if rcond(P) > 1e-12
        beta_a = P \ v_a;
    else
        beta_a = pinv(P) * v_a;
    end

    % 约束beta越界则逐元素更新
    if any(abs(beta_a) > r/2) || any(diag(P)==0)
        beta_a_temp = beta(idx);
        for i = 1:5
            for n = 1:K
                temp    = beta_a_temp;
                temp(n) = 0;
                if P(n,n) ~= 0
                    beta_a_temp(n) = (v_a(n) - P(n,:)*temp) / P(n,n);
                    beta_a_temp(n) = max(min(beta_a_temp(n), r/2), -r/2);
                else
                    beta_a_temp(n) = 0;
                end
            end
        end
        beta_a = beta_a_temp;
    else
        beta_a = max(min(beta_a, r/2), -r/2);
    end

    beta       = zeros(N,1);
    beta(idx)  = beta_a;

    % ----- 收敛判断 -----
    if norm(alpha-alpha_old)/norm(alpha_old) < tol
        fprintf('收敛于迭代 %d\n', iter);
        break;
    end
end
iter
%% ==================== 6. DOA提取 ====================
[~, idx_final] = findpeaks(alpha,'SortStr','descend','NPeaks',K);
if isempty(idx_final)
    [~, idx_final] = sort(alpha,'descend');
    idx_final = idx_final(1:K);
end

theta_est_deg = grid_deg(idx_final).' + beta(idx_final);
theta_est_deg = sort(theta_est_deg);

fprintf('\n========== DOA估计结果 ==========\n');
fprintf('真实 DOA : %.2f°,  %.2f°\n', theta_true_deg(1), theta_true_deg(2));
fprintf('估计 DOA : %.4f°, %.4f°\n',  theta_est_deg(1),  theta_est_deg(2));
fprintf('估计误差 : %.4f°, %.4f°\n', ...
    abs(theta_est_deg(1)-theta_true_deg(1)), ...
    abs(theta_est_deg(2)-theta_true_deg(2)));

%% ==================== 7. 可视化 ====================
figure('Position',[100,100,1200,400]);

subplot(1,3,1);
plot(grid_deg, 10*log10(alpha/max(alpha)),'b-','LineWidth',1.5);
hold on;
xline(theta_true_deg,'r--','LineWidth',1.5);
xlabel('角度 (°)'); ylabel('归一化 alpha (dB)');
title('OGSBI 空间谱（圆阵）');
legend('空间谱','真实DOA'); grid on; xlim([0,360]);

subplot(1,3,2);
bar(1:K, beta(idx_final),'FaceColor',[0.2,0.6,0.8]);
xlabel('信源索引'); ylabel('离网偏移 (°)');
title('最终 β 值'); grid on;
xticks(1:K); xticklabels({'源1','源2'});

subplot(1,3,3);
axis off;
text(0.1,0.5, sprintf(['真实 DOA: %.1f°, %.1f°\n' ...
    '估计 DOA: %.2f°, %.2f°\n' ...
    '误差:     %.4f°, %.4f°'], ...
    theta_true_deg(1), theta_true_deg(2), ...
    theta_est_deg(1),  theta_est_deg(2), ...
    abs(theta_est_deg(1)-theta_true_deg(1)), ...
    abs(theta_est_deg(2)-theta_true_deg(2))), ...
    'FontSize',12,'HorizontalAlignment','left');
title('估计结果汇总');