%% E18_phase_properties.m  -  direct test of the two properties derived for phase coherence
% =========================================================================
% Put this script in G:\Revision_Experiments (functions_E must hold fineSimilarity.m,
% computeStabilityPhaseCoherence.m) and press Run. About 30-40 min. Resumable.
% Uses 50 of the SEN1-2 pairs of E12 (accurately aligned, same random affine warp),
% 100 Harris points per pair, true correspondences from the known warp.
%
% PART A (property P1, brightness invariance). The optical image is changed in four
% ways and the similarity at the TRUE correspondence is measured each time:
%   T0 original | T1 contrast reversal (1 - I) | T2 strong non-linear curve (I^3)
%   T3 reversal of the fine detail only (coarse kept, detail inverted)
% Prediction: cross-modal phase coherence C hardly changes; NCC changes sign under
% T1 and drops under T2/T3. Also AUC (true vs. wrong correspondences) per change.
%
% PART B (property P3, peak at the correct position). The optical window is shifted
% by -5..+5 px; mean C and mean NCC are plotted against the shift.
% Prediction: peak at 0, quadratic fall-off, sharper for the 33 x 33 window.
% Nothing here is used to change the method.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E18');
cfg.nPairs = 50; cfg.nPts = 100; cfg.R = 5; cfg.seed = 2031;
p = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55,'tauW',0.30);
S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E12', 'PairListSEN.mat')); P = S.P;
P = P(round(linspace(1, numel(P), min(cfg.nPairs, numel(P)))));
od = fullfile(cfg.outDir, 'pairs'); if ~exist(od, 'dir'), mkdir(od); end
T = {'T0 original', 'T1 reversal', 'T2 curve I^3', 'T3 detail reversed'};
M = {'C 33x33', 'cmpc', 16; 'C 15x15', 'cmpc', 7; 'NCC 33x33', 'ncc', 16; 'NCC 15x15', 'ncc', 7};

for k = 1:numel(P)
    f = fullfile(od, sprintf('%s.mat', P(k).name));
    if exist(f, 'file'), continue; end
    r = struct('name', P(k).name, 'ok', false);
    try
        [Is, Io, Hgt] = loadPair(P(k));
        a = prep(Is); b0 = prep(Io); [rows, cols] = size(a);
        c = detectHarrisFeatures(im2uint8(a), 'MinQuality', 0.0001); pts = double(c.selectStrongest(5000).Location);
        q = applyH(Hgt, pts); mg = 16 + cfg.R + 3;
        in = pts(:,1) > mg & pts(:,1) < cols-mg & pts(:,2) > mg & pts(:,2) < rows-mg & ...
             q(:,1) > mg & q(:,1) < cols-mg & q(:,2) > mg & q(:,2) < rows-mg;
        pts = pts(in,:); q = q(in,:);
        if size(pts,1) > cfg.nPts, s = round(linspace(1, size(pts,1), cfg.nPts)); pts = pts(s,:); q = q(s,:); end
        % wrong correspondences: the true point moved 30-60 px in a random direction
        rng(cfg.seed + k, 'twister'); ang = 2*pi*rand(size(q,1),1); rad = 30 + 30*rand(size(q,1),1);
        qw = q + [cos(ang) sin(ang)] .* rad; qw(:,1) = min(max(qw(:,1), mg), cols-mg); qw(:,2) = min(max(qw(:,2), mg), rows-mg);
        L = Hgt(1:2,1:2);
        [~,~,~,~,EOs] = computeStabilityPhaseCoherence(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
        r.true = nan(numel(T), size(M,1), size(pts,1)); r.wrong = r.true;
        for t = 1:numel(T)
            b = changeOptical(b0, t);
            [~,~,~,~,EOo] = computeStabilityPhaseCoherence(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            for j = 1:size(M,1)
                r.true(t,j,:)  = fineSimilarity(M{j,2}, pts, q,  L, M{j,3}, 0, a, b, [], [], EOs, EOo);
                r.wrong(t,j,:) = fineSimilarity(M{j,2}, pts, qw, L, M{j,3}, 0, a, b, [], [], EOs, EOo);
                if t == 1   % PART B: profile over shifts, original images only
                    [Sc, D] = fineSimilarity(M{j,2}, pts, q, L, M{j,3}, cfg.R, a, b, [], [], EOs, EOo);
                    r.prof{j} = mean(Sc, 1, 'omitnan'); r.D = D;
                    [~, jb] = max(Sc, [], 2); r.peak0(j) = mean(all(D(jb,:) == 0, 2));
                end
            end
        end
        r.ok = true; r.n = size(pts,1);
    catch ME
        fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
    end
    save(f, '-struct', 'r');
    fprintf('  pair %3d / %d  %-10s done\n', k, numel(P), P(k).name);
end

%% ---------------- summary -------------------------------------------------
F = dir(fullfile(od, '*.mat')); A = cellfun(@(x) load(fullfile(od, x)), {F.name}, 'UniformOutput', false);
A = A(cellfun(@(s) s.ok, A)); A = [A{:}];
fprintf('\n%d pairs, %d correspondences\n', numel(A), sum([A.n]));
tru = cat(3, A.true); wro = cat(3, A.wrong);
fprintf('\nPART A - similarity at the TRUE correspondence (mean) and AUC true vs wrong\n');
fprintf('%-20s', 'change'); fprintf('%22s', M{:,1}); fprintf('\n');
tab = cell(numel(T), size(M,1));
for t = 1:numel(T)
    fprintf('%-20s', T{t});
    for j = 1:size(M,1)
        x = squeeze(tru(t,j,:)); y = squeeze(wro(t,j,:));
        tab{t,j} = sprintf('%.3f (AUC %.3f)', mean(x,'omitnan'), auc(x, y));
        fprintf('%22s', tab{t,j});
    end
    fprintf('\n');
end
fprintf('\nChange of the score at the true correspondence relative to T0 (median per point):\n');
for t = 2:numel(T)
    fprintf('%-20s', T{t});
    for j = 1:size(M,1), fprintf('%22.3f', median(squeeze(tru(t,j,:) - tru(1,j,:)), 'omitnan')); end
    fprintf('\n');
end

fprintf('\nPART B - peak exactly at the true position (fraction of points), shifts -%d..%d px\n', cfg.R, cfg.R);
pk = reshape([A.peak0], size(M,1), []);
for j = 1:size(M,1), fprintf('  %-10s %.3f\n', M{j,1}, mean(pk(j,:))); end
D = A(1).D; R = cfg.R; xs = -R:R;
fig = figure('Color', 'w', 'Position', [100 100 900 360]);
for ax = 1:2
    subplot(1, 2, ax); hold on;
    for j = 1:size(M,1)
        pr = mean(cell2mat(arrayfun(@(s) s.prof{j}, A, 'UniformOutput', false)'), 1);
        if ax == 1, sel = D(:,2) == 0; else, sel = D(:,1) == 0; end
        v = pr(sel); v = (v - min(v)) / (max(v) - min(v) + eps);   % scaled 0..1 to compare shapes
        plot(xs, v, '-o', 'LineWidth', 1.4, 'DisplayName', M{j,1});
    end
    xlabel(sprintf('shift in %s (px)', char('x' + (ax-1)))); ylabel('mean score, scaled to [0, 1]');
    grid on; xline(0, ':'); if ax == 1, legend('Location', 'south'); end
end
exportgraphics(fig, fullfile(cfg.outDir, 'E18_peak_profiles.png'), 'Resolution', 200);
save(fullfile(cfg.outDir, 'E18_summary.mat'), 'tab', 'pk', 'M', 'T');
fprintf('\nSaved %s\nSend me everything printed above and the figure E18_peak_profiles.png\n', cfg.outDir);

%% ---------------- helpers -------------------------------------------------
function b = changeOptical(b0, t)
    switch t
        case 1, b = b0;
        case 2, b = 1 - b0;                                    % contrast reversal
        case 3, b = b0 .^ 3;                                   % strong non-linear curve
        case 4, lp = imgaussfilt(b0, 4); b = lp - (b0 - lp);   % fine detail inverted, coarse kept
                b = (b - min(b(:))) / (max(b(:)) - min(b(:)) + eps);
    end
end
function a = auc(x, y)
    x = x(~isnan(x)); y = y(~isnan(y));
    if isempty(x) || isempty(y), a = NaN; return; end
    r = tiedrank([x; y]); a = (sum(r(1:numel(x))) - numel(x)*(numel(x)+1)/2) / (numel(x)*numel(y));
end
function [Is, Io, Hgt] = loadPair(p)
    Is = imread(p.sar); Io = imread(p.opt);
    [h, w, ~] = size(Is);
    if ~isequal(size(Io,1:2), [h w]), Io = imresize(Io, [h w]); end
    C  = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * p.A / C;
    Is = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    Hgt = inv(Ac);
end
function I = prep(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    I = im2double(I);
    try, I = adapthisteq(I, 'ClipLimit', 0.02); catch, end
end
function Y = applyH(H, X)
    Z = H * [X'; ones(1, size(X,1))]; Y = (Z(1:2,:) ./ Z(3,:))';
end
