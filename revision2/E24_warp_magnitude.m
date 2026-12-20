%% E24_warp_magnitude.m  -  success rate against the size of the synthetic warp (no new registration)
% =========================================================================
% Runs nothing new (about 1 min). For the 120 test pairs, it reads the random affine
% warp of each pair (PairList.mat) and the saved per-pair results of all ten methods of
% Table 4, and reports how SR3/SR5 depend on the rotation, scale, shear and translation of
% the warp. The warps cover only rotation +-10 deg, scale 0.9-1.1, shear +-0.05 and
% translation +-20 px (Section 3.1.2), so the result describes behaviour WITHIN this
% range; it does not measure a capture range beyond it.
%
% Analysis fixed in advance:
%  (1) The 120 pairs are split into tertiles (40 pairs each) of |rotation|, of |log2 scale|
%      and of a combined warp size (corner displacement of the linear part, px).
%      SR3 and SR5 per tertile and method, with 95% Wilson intervals.
%  (2) Trend per method: logistic regression of success within 3 px on the tertile of the
%      warp size, with dataset as a factor, for every method with at least 10 successes;
%      the odds ratio per tertile step and its p-value are reported.
%  (3) For every method, the largest |rotation| and the most extreme scale among the
%      pairs it registers within 3 px.
% Output: printout + GT_Evaluation_E24\Summary_E24.xlsx + E24_warp_magnitude.png.
% =========================================================================
clear; clc; warning('off', 'all');
base = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
outD = fullfile(base, 'GT_Evaluation_E24'); if ~exist(outD, 'dir'), mkdir(outD); end
M = {'RIFT',        fullfile(base, 'GT_Evaluation',     'main_RIFT');
     'OS-SIFT',     fullfile(base, 'GT_Evaluation',     'main_OS-SIFT');
     'MS-HLMO',     fullfile(base, 'GT_Evaluation',     'main_MS-HLMO');
     'RIFT2',       fullfile(base, 'GT_Evaluation',     'main_RIFT2');
     'HOPC',        fullfile(base, 'GT_Evaluation',     'main_HOPC');
     'ReDFeat',     fullfile(base, 'GT_Evaluation_E10', 'test120_ReDFeat');
     'LoFTR',       fullfile(base, 'GT_Evaluation_E10', 'test120_LoFTR');
     'XoFTR',       fullfile(base, 'GT_Evaluation_E10', 'test120_XoFTR');
     'MINIMA-RoMa', fullfile(base, 'GT_Evaluation_E10', 'test120_MINIMA-RoMa');
     'Proposed',    fullfile(base, 'GT_Evaluation_E10', 'test120_Proposed')};

% ---------- warp parameters of the 120 test pairs
S = load(fullfile(base, 'GT_Evaluation', 'PairList.mat'));
P = S.P(strcmp({S.P.split}, 'test')); n = numel(P);
key = strcat({P.dataset}, '/', {P.name})';
rot = zeros(n,1); scl = rot; shr = rot; trn = rot; cdisp = rot;
for k = 1:n
    A = P(k).A; L = A(1:2,1:2); t = A(1:2,3);
    [U, Sg, V] = svd(L); R = U * V';                       % polar decomposition L = R * (V*Sg*V')
    rot(k) = atan2d(R(2,1), R(1,1));
    scl(k) = sqrt(abs(det(L)));                             % geometric-mean scale
    Sym = V * Sg * V'; shr(k) = Sym(1,2) / scl(k);          % shear after removing rotation and scale
    trn(k) = norm(t);
    I = imfinfo(P(k).sar); h = I.Height; w = I.Width;       % largest displacement of an image corner by L
    C = [-w/2 -h/2; w/2 -h/2; w/2 h/2; -w/2 h/2]';
    cdisp(k) = max(vecnorm(L * C - C));
end
fprintf('Warp parameters of the %d test pairs (min / median / max):\n', n);
fprintf('  rotation (deg)      %7.2f %7.2f %7.2f\n', min(rot), median(rot), max(rot));
fprintf('  scale               %7.3f %7.3f %7.3f\n', min(scl), median(scl), max(scl));
fprintf('  shear               %7.3f %7.3f %7.3f\n', min(shr), median(shr), max(shr));
fprintf('  translation (px)    %7.1f %7.1f %7.1f\n', min(trn), median(trn), max(trn));
fprintf('  corner displacement %7.1f %7.1f %7.1f  (px, linear part only)\n', min(cdisp), median(cdisp), max(cdisp));

% ---------- results of all methods, aligned to the pair list
S3 = nan(n, size(M,1)); S5 = S3;
for j = 1:size(M,1)
    F = dir(fullfile(M{j,2}, '*.mat'));
    if isempty(F), fprintf('  [missing] %s: %s\n', M{j,1}, M{j,2}); continue; end
    for i = 1:numel(F)
        m = load(fullfile(F(i).folder, F(i).name));
        if ~isfield(m, 'name') || ~isfield(m, 'dataset'), continue; end
        ix = find(strcmp(key, [char(m.dataset) '/' char(m.name)]), 1);
        if isempty(ix), continue; end
        S3(ix, j) = double(m.success > 0); S5(ix, j) = double(m.success5 > 0);
    end
    fprintf('  %-12s %3d pairs found, SR3 %.1f%%, SR5 %.1f%%\n', M{j,1}, nnz(~isnan(S3(:,j))), 100*mean(S3(:,j),'omitnan'), 100*mean(S5(:,j),'omitnan'));
end

% ---------- (1) tertiles
vars = {'|rotation|', abs(rot); '|log2 scale|', abs(log2(scl)); 'corner displacement', cdisp};
rows = {};
for v = 1:size(vars,1)
    x = vars{v,2}; e = quantile(x, [1/3 2/3]); b = 1 + (x > e(1)) + (x > e(2));
    fprintf('\nSR3 / SR5 (%%) by tertile of %s (edges %.3g, %.3g; %d/%d/%d pairs)\n', vars{v,1}, e(1), e(2), nnz(b==1), nnz(b==2), nnz(b==3));
    fprintf('  %-12s %-26s %-26s %-26s\n', 'Method', 'small', 'medium', 'large');
    for j = 1:size(M,1)
        fprintf('  %-12s', M{j,1});
        for t = 1:3
            w = b == t & ~isnan(S3(:,j)); k3 = nnz(S3(w,j)); k5 = nnz(S5(w,j)); nn = nnz(w);
            [lo, hi] = wilson(k3, nn);
            fprintf(' %5.1f [%4.1f,%5.1f] / %5.1f', 100*k3/nn, lo, hi, 100*k5/nn);
            rows(end+1,:) = {vars{v,1}, M{j,1}, t, nn, 100*k3/nn, lo, hi, 100*k5/nn}; %#ok<AGROW>
        end
        fprintf('\n');
    end
end
writetable(cell2table(rows, 'VariableNames', {'Variable','Method','Tertile','N','SR3','SR3_lo','SR3_hi','SR5'}), fullfile(outD, 'Summary_E24.xlsx'), 'Sheet', 'tertiles');

% ---------- (2) logistic regression with dataset as a factor
fprintf('\nLogistic regression, success within 3 px ~ tertile of warp size + dataset (methods with >= 10 successes)\n');
fprintf('  %-12s %-22s %10s %10s\n', 'Method', 'variable', 'OR/step', 'p');
ds = categorical({P.dataset}');
rows = {};
for j = 1:size(M,1)
    if nnz(S3(:,j) == 1) < 10, continue; end
    for v = 1:size(vars,1)
        x = vars{v,2}; e = quantile(x, [1/3 2/3]); b = 1 + (x > e(1)) + (x > e(2));
        T = table(S3(:,j), b, ds, 'VariableNames', {'y','tert','dataset'});
        try
            g = fitglm(T, 'y ~ tert + dataset', 'Distribution', 'binomial');
            c = g.Coefficients('tert', :);
            fprintf('  %-12s %-22s %10.2f %10.4f\n', M{j,1}, vars{v,1}, exp(c.Estimate), c.pValue);
            rows(end+1,:) = {M{j,1}, vars{v,1}, exp(c.Estimate), c.pValue}; %#ok<AGROW>
        catch ME
            fprintf('  %-12s %-22s  not estimable (%s)\n', M{j,1}, vars{v,1}, ME.message);
        end
    end
end
if ~isempty(rows)
    writetable(cell2table(rows, 'VariableNames', {'Method','Variable','OddsRatioPerTertile','p'}), fullfile(outD, 'Summary_E24.xlsx'), 'Sheet', 'logistic');
end

% ---------- (3) most extreme warps that each method registers within 3 px
fprintf('\nLargest warp among the pairs registered within 3 px\n');
fprintf('  %-12s %8s %10s %10s %12s\n', 'Method', 'n', 'max|rot|', 'scale', 'max corner');
for j = 1:size(M,1)
    w = S3(:,j) == 1;
    if ~any(w), fprintf('  %-12s %8d %10s\n', M{j,1}, 0, '-'); continue; end
    fprintf('  %-12s %8d %10.2f %5.3f-%5.3f %12.1f\n', M{j,1}, nnz(w), max(abs(rot(w))), min(scl(w)), max(scl(w)), max(cdisp(w)));
end

% ---------- figure: SR3 by tertile of |rotation| and of corner displacement
fig = figure('Color', 'w', 'Position', [100 100 1000 380]);
show = {'Proposed', 'MINIMA-RoMa', 'XoFTR', 'ReDFeat', 'RIFT'};
mk = {'-o', '-s', '--^', '--d', ':v'};
for a = 1:2
    subplot(1, 2, a); hold on;
    vv = [1 3]; x = vars{vv(a),2}; e = quantile(x, [1/3 2/3]); b = 1 + (x > e(1)) + (x > e(2));
    for s = 1:numel(show)
        j = find(strcmp(M(:,1), show{s}));
        y = arrayfun(@(t) 100*mean(S3(b==t,j), 'omitnan'), 1:3);
        plot(1:3, y, mk{s}, 'LineWidth', 1.4, 'DisplayName', show{s});
    end
    set(gca, 'XTick', 1:3, 'XTickLabel', {'small', 'medium', 'large'}); xlim([0.8 3.2]);
    xlabel(sprintf('Tertile of %s', vars{vv(a),1})); ylabel('SR3 (%)'); grid on;
    if a == 1, legend('Location', 'best'); end
end
exportgraphics(fig, fullfile(outD, 'E24_warp_magnitude.png'), 'Resolution', 200);
fprintf('\nSaved %s\nSend me everything printed above and E24_warp_magnitude.png.\n', outD);

function [lo, hi] = wilson(k, n)
    if n == 0, lo = NaN; hi = NaN; return; end
    z = 1.959964; p = k/n; d = 1 + z^2/n; c = (p + z^2/(2*n)) / d;
    h = z * sqrt(p*(1-p)/n + z^2/(4*n^2)) / d; lo = 100*max(0, c-h); hi = 100*min(1, c+h);
end
