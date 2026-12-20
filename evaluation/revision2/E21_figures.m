%% E21_figures.m  -  redraws Fig. 3 (correspondences of all methods) and Fig. 6 (peak profiles)
% =========================================================================
% Put this file in G:\Revision_Experiments and press Run. Nothing in the existing
% result folders is changed; all output goes to ...\Datasets\GT_Evaluation_E21.
%
%  'fig6' : re-plots Fig. 6 from the saved E18 results (GT_Evaluation_E18\pairs).
%           Seconds. Only the legend and fonts change; the data are the same.
%  'fig3' : Fig. 3 with the FINAL method and the final deep-learning runs.
%           One test pair per dataset; all ten methods are run on these 5 pairs
%           (same pairs, warps and seeds as test120). About 10-15 min. Resumable.
%           Pair choice (fixed rule, not chosen by looking at the pictures): in each
%           dataset, the test pair at the MEDIAN checkpoint error of the final method
%           (test120_Proposed), i.e. a typical pair, not the best one.
%           To use your own pairs instead, put their names in cfg.pairNames.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
addpath(fullfile(pwd, 'baselines'));
baselineDirs = struct( ...
  'RIFT',    'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main', ...
  'RIFT2',   'G:\Comparisons_Pilot_Test\Datasets\All codes\8. RIFT2\RIFT2-multimodal-matching-rotation-master', ...
  'OSSIFT',  'G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main', ...
  'MSHLMO',  'G:\Comparisons_Pilot_Test\Datasets\All codes\4.MS-HLMO\MS-HLMO_registration-v1.0-main\MS-HLMO_registration-v1.0', ...
  'HOPC',    'G:\Comparisons_Pilot_Test\Datasets\All codes\10. HOPC\HOPC-main');

cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E21');
cfg.mode    = {'fig6', 'fig3'};
cfg.pairNames = {};          % e.g. {'3.sar2opt/123', '4.SEN1-2/...', ...}; empty = median rule
cfg.seed = 2026; cfg.corrThresh = 3; cfg.maxLines = 150;
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3,'fineMode','cmpc','fineHalf',16);   % final method
dlDir = fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'dl_matches_T120');
cfg.methods = {
  'RIFT',         @runRIFTWrapper,   struct();
  'OS-SIFT',      @runOSSIFTWrapper, struct();
  'MS-HLMO',      @runMSHLMOWrapper, struct();
  'RIFT2',        @runRIFT2Wrapper,  struct();
  'HOPC',         @runHOPCWrapper,   struct();
  'ReDFeat*',     @runFromCSV,       struct('method','ReDFeat','dir',dlDir);
  'LoFTR*',       @runFromCSV,       struct('method','LoFTR','dir',dlDir);
  'XoFTR*',       @runFromCSV,       struct('method','XoFTR','dir',dlDir);
  'MINIMA-RoMa*', @runFromCSV,       struct('method','MINIMA-RoMa','dir',dlDir);
  'Proposed',     @(Is,Io,p) phaseCoherenceRegistrationE11(Is,Io,p), cfg.full};
if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end

for mode = cellstr(cfg.mode)
    switch mode{1}
        case 'fig6', fig6(cfg);
        case 'fig3', fig3(cfg, baselineDirs);
    end
end
fprintf('\nDone. Send me the two PNG files from %s\n', cfg.outDir);

%% ========================================================================
function fig6(cfg)
    od = fullfile(cfg.baseDir, 'GT_Evaluation_E18', 'pairs');
    F = dir(fullfile(od, '*.mat'));
    A = cellfun(@(x) load(fullfile(od, x)), {F.name}, 'UniformOutput', false);
    A = A(cellfun(@(s) s.ok, A)); A = [A{:}];
    names = {'Cross-modal coherence, 33 \times 33', 'Cross-modal coherence, 15 \times 15', ...
             'NCC of intensities, 33 \times 33', 'NCC of intensities, 15 \times 15'};
    col = {[0.05 0.25 0.60], [0.40 0.65 0.90], [0.85 0.35 0.05], [0.95 0.70 0.40]};
    sty = {'-', '--', '-', '--'}; mk = {'o', 's', '^', 'd'};
    D = A(1).D; R = max(abs(D(:))); xs = -R:R;
    fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 17 7.5]);
    t = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    for ax = 1:2
        a = nexttile(t); hold(a, 'on'); h = gobjects(1, 4);
        for j = 1:4
            pr = mean(cell2mat(arrayfun(@(s) s.prof{j}, A, 'UniformOutput', false)'), 1);
            if ax == 1, sel = D(:,2) == 0; else, sel = D(:,1) == 0; end
            v = pr(sel); v = (v - min(v)) / (max(v) - min(v) + eps);
            h(j) = plot(a, xs, v, sty{j}, 'Color', col{j}, 'Marker', mk{j}, 'MarkerSize', 4, ...
                'MarkerFaceColor', col{j}, 'LineWidth', 1.2);
        end
        xline(a, 0, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
        xlabel(a, sprintf('shift in %s (px)', char('x' + (ax-1))));
        if ax == 1, ylabel(a, 'mean score, scaled to [0, 1]'); end
        set(a, 'FontName', 'Times New Roman', 'FontSize', 10, 'Box', 'on', 'XTick', xs);
        grid(a, 'on'); xlim(a, [-R R]); ylim(a, [0 1.05]);
        title(a, sprintf('(%s)', char('a' + ax - 1)), 'FontWeight', 'normal');
    end
    lg = legend(h, names, 'Orientation', 'horizontal', 'NumColumns', 2, 'FontName', 'Times New Roman', 'FontSize', 9);
    lg.Layout.Tile = 'south';
    exportgraphics(fig, fullfile(cfg.outDir, 'Fig6_peak_profiles.png'), 'Resolution', 300);
    exportgraphics(fig, fullfile(cfg.outDir, 'Fig6_peak_profiles.pdf'), 'ContentType', 'vector');
    fprintf('Fig. 6 saved (%d pairs, %d correspondences)\n', numel(A), sum([A.n]));
end

%% ========================================================================
function fig3(cfg, D)
    S1 = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'));
    T120 = S1.P(strcmp({S1.P.split}, 'test'));
    key = strcat({T120.dataset}, '/', {T120.name});
    ds = unique({T120.dataset}, 'stable');
    if isempty(cfg.pairNames)
        R = loadRun(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed'));
        sel = zeros(1, numel(ds));
        for d = 1:numel(ds)
            w = find(strcmp(R.dataset, ds{d})); e = R.RMSE(w); e(isnan(e)) = Inf;
            [~, o] = sort(e); pick = w(o(ceil(numel(o)/2)));
            sel(d) = find(strcmp(key, [R.dataset{pick} '/' R.name{pick}]));
        end
    else
        sel = cellfun(@(n) find(strcmp(key, n)), cfg.pairNames);
    end
    cd0 = fullfile(cfg.outDir, 'fig3_cache'); if ~exist(cd0, 'dir'), mkdir(cd0); end
    M = cfg.methods; nM = size(M,1); nD = numel(sel);
    fprintf('Fig. 3 pairs:\n'); for d = 1:nD, fprintf('  %s\n', key{sel(d)}); end
    % ---- run every method once per pair (cached) ----
    for m = 1:nM
        setMethodPath(M{m,1}, D);
        for d = 1:nD
            k = sel(d); f = fullfile(cd0, sprintf('%s__%s__%s.mat', erase(M{m,1}, '*'), T120(k).dataset, T120(k).name));
            if exist(f, 'file'), continue; end
            [Is, Io, Hgt] = loadPair(T120(k));
            prm = M{m,3}; prm.pairId = sprintf('%s__%s', T120(k).dataset, T120(k).name);
            r = struct('matchedPts1', [], 'matchedPts2', []);
            try
                rng(cfg.seed + k, 'twister');                 % same seed as the test120 runs
                r = M{m,2}(Is, Io, prm);
            catch ME
                fprintf('  [ERR] %s %s: %s\n', M{m,1}, T120(k).name, ME.message);
            end
            p1 = []; p2 = [];
            if isfield(r, 'matchedPts1') && ~isempty(r.matchedPts1), p1 = double(r.matchedPts1); p2 = double(r.matchedPts2); end
            save(f, 'p1', 'p2', 'Hgt');
            fprintf('  %-13s %-28s %4d matches\n', M{m,1}, key{k}, size(p1,1));
        end
    end
    % ---- draw ----
    fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [1 1 17 20.5]);
    t = tiledlayout(fig, nM, nD, 'TileSpacing', 'tight', 'Padding', 'compact');
    for m = 1:nM
        for d = 1:nD
            k = sel(d);
            [Is, Io] = loadPair(T120(k));
            C = load(fullfile(cd0, sprintf('%s__%s__%s.mat', erase(M{m,1}, '*'), T120(k).dataset, T120(k).name)));
            a = nexttile(t); drawPanel(a, Is, Io, C.p1, C.p2, C.Hgt, cfg);
            if m == 1, title(a, regexprep(T120(k).dataset, '^[0-9]+\.', ''), 'FontWeight', 'normal', 'FontName', 'Times New Roman', 'FontSize', 9); end
            if d == 1
                ylabel(a, M{m,1}, 'Rotation', 0, 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', ...
                    'FontName', 'Times New Roman', 'FontSize', 9); a.YLabel.Visible = 'on';
            end
        end
    end
    exportgraphics(fig, fullfile(cfg.outDir, 'Fig3_correspondences.png'), 'Resolution', 300);
    fprintf('Fig. 3 saved\n');
end

function drawPanel(a, Is, Io, p1, p2, Hgt, cfg)
    g = @(I) im2double(im2gray(I));
    A = g(Is); B = g(Io); w = size(A, 2);
    imshow([A B], 'Parent', a); hold(a, 'on');
    nC = 0; n = size(p1, 1);
    if n > 0
        e = sqrt(sum((applyH(Hgt, p1) - p2).^2, 2)); ok = e < cfg.corrThresh; nC = nnz(ok);
        for col = {false, true}                      % red first, green on top
            idx = find(ok == col{1}); idx = idx(1:min(end, cfg.maxLines));
            if isempty(idx), continue; end
            X = [p1(idx,1) p2(idx,1) + w]'; Y = [p1(idx,2) p2(idx,2)]';
            if col{1}, c = [0.1 0.75 0.1]; else, c = [0.9 0.1 0.1]; end
            plot(a, X, Y, '-', 'Color', c, 'LineWidth', 0.5);
        end
        plot(a, p1(:,1), p1(:,2), '.', 'Color', [1 0.85 0], 'MarkerSize', 4);
        plot(a, p2(:,1) + w, p2(:,2), '.', 'Color', [1 0.85 0], 'MarkerSize', 4);
    end
    xlabel(a, sprintf('%d / %d', nC, n), 'FontName', 'Times New Roman', 'FontSize', 8);
    a.XLabel.Visible = 'on'; set(a, 'XTick', [], 'YTick', []);
end

%% ---------------- helpers (as in E10) ------------------------------------
function [Is, Io, Hgt] = loadPair(p)
    Is = imread(p.sar); Io = imread(p.opt);
    [h, w, ~] = size(Is);
    if ~isequal(size(Io,1:2), [h w]), Io = imresize(Io, [h w]); end
    C  = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * p.A / C;
    Is = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    Hgt = inv(Ac);
end
function Y = applyH(H, X)
    Z = H * [X'; ones(1, size(X,1))]; Y = (Z(1:2,:) ./ Z(3,:))';
end
function T = loadRun(folder)
    F = dir(fullfile(folder, '*.mat')); C = cell(numel(F), 1);
    for i = 1:numel(F), C{i} = orderfields(load(fullfile(F(i).folder, F(i).name))); end
    T = struct2table([C{:}]');
end
function setMethodPath(name, D)
    f = fieldnames(D);
    for i = 1:numel(f)
        if exist(D.(f{i}), 'dir'), rmpath(genpath(D.(f{i}))); end
    end
    key = strrep(strrep(name, '-', ''), '*', '');
    if isfield(D, key), addpath(genpath(D.(key))); end
    addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
end
function r = runFromCSV(~, ~, p)
    f = fullfile(p.dir, p.method, [p.pairId '.csv']);
    r = struct('putativePts1',[],'putativePts2',[],'matchedPts1',[],'matchedPts2',[], ...
               'tform',[],'success',false,'kp1',[],'kp2',[],'time',[]);
    if ~exist(f, 'file'), warning('missing %s', f); return; end
    M = readmatrix(f);
    if size(M,1) < 4, return; end
    r = commonRansac(M(:,1:2), M(:,3:4), r);
end
