%% E22_final_ablation.m  -  ablation of the FINAL method + |NCC| and MI as fine-alignment criteria
% =========================================================================
% Professor (round 3): Table 7 is an ablation of the EARLIER configuration; a component
% without effect there need not be without effect in the final method. And: Table 11
% has no |NCC| (polarity-free NCC) and no mutual information as criteria.
%
% BEFORE RUNNING: copy phaseCoherenceRegistrationE22.m and fineSimilarity2.m into
% G:\Revision_Experiments\functions_E. Put this script in G:\Revision_Experiments.
% Output: ...\Datasets\GT_Evaluation_E22 (nothing else is changed). Resumable: press Run
% again and finished pairs are skipped.
%
% MODES (cfg.mode)
%   'ablation' : single-variable ablation of the FINAL method (Stages 1-5, Table 2) on the
%                120 test pairs, same pairs, warps and seeds as test120. ~1 h per variant.
%                FULL = GT_Evaluation_E10\test120_Proposed (not re-run).
%                "No Stage 5" = GT_Evaluation_E9\test_top3_guard (not re-run).
%   'criteria' : fine-alignment criteria none / |NCC| / MI / cross-modal coherence on the
%                SAME Stage 4 estimate (as E19), on SEN150 and test120. ~2.5 h.
%   'summary'  : prints Table 7 (new) and the two new rows of Table 11.
% To split the work over two computers: run cfg.mode = {'criteria'} on one and
% {'ablation'} on the other, then copy GT_Evaluation_E22 together and run {'summary'}.
% Nothing in this script is chosen from its own results; the method stays frozen.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E22');
cfg.mode    = {'ablation', 'criteria', 'summary'};
cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;

final = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3,'fineMode','cmpc','fineHalf',16);
% single-variable changes of the final method (name, label, change)
cfg.variants = {
  'A1', 'Coherence maxima instead of Harris keypoints',      struct('useHarris', false);
  'A2', 'Uniform instead of coherence weights',              struct('useStabilityWeights', false);
  'A3', 'MIM only (no spectral signature)',                  struct('useSpectralComponent', false);
  'A5', 'Plain RANSAC, unweighted refit',                    struct('useConfidenceSampling', false, 'useWeightedRefit', false);
  'A6', 'No guided expansion',                               struct('useGuidedExpansion', false);
  'A7', 'No progressive descriptor refinement',              struct('useReanchor', false);
  'A8', 'Single rough consensus (no guards, one candidate)', struct('roughGuard', false, 'topK', 1, 'roughTrials', 3000);
  'A4', 'Spectral signature only (no MIM)',                  struct('useMIMComponent', false)};
cfg.refFull  = fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed');
cfg.refNoFine = fullfile(cfg.baseDir, 'GT_Evaluation_E9', 'test_top3_guard');
cfg.critModes = {'none', 'absncc', 'mi', 'cmpc'};
cfg.critNames = {'None (Stages 1-4 only)', '|NCC| of intensities', 'Mutual information', 'Cross-modal phase coherence'};
cfg.critSets  = {'SEN150', 'test120'};

if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
for mode = cfg.mode
    switch mode{1}
        case 'ablation'
            [P, seed] = loadSet('test120', cfg);
            for v = 1:size(cfg.variants, 1)
                runSet(P, ['abl_' cfg.variants{v,1}], seed, mergeStruct(final, cfg.variants{v,3}), cfg);
            end
        case 'criteria'
            prm = final; prm.fineModes = cfg.critModes;
            for s = cfg.critSets
                [P, seed] = loadSet(s{1}, cfg);
                runCrit(P, ['crit_' s{1}], seed, prm, cfg);
            end
        case 'summary'
            summarize(cfg);
    end
end

%% ========================================================================
function [P, seed] = loadSet(name, cfg)
    switch name
        case 'SEN150'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E12', 'PairListSEN.mat')); P = S.P; seed = 2030;
        case 'test120'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'));
            P = S.P(strcmp({S.P.split}, 'test')); seed = 2026;
    end
end

function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function runSet(P, tag, seed, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name));
        if exist(f, 'file'), continue; end
        m = struct('NCM',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'nFinal',0,'time',NaN);
        try
            [Is, Io, Hgt] = loadPair(P(k));
            rng(seed + k, 'twister');                         % same seed as the test120 runs
            t0 = tic; r = phaseCoherenceRegistrationE11(Is, Io, prm); m.time = toc(t0);
            m = gtMetrics(r, Hgt, size(Io(:,:,1)), cfg, m);
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        m.dataset = P(k).dataset; m.name = P(k).name;
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-14s NCM=%4d SR3=%d SR5=%d t=%.0fs\n', k, numel(P), m.name, m.NCM, m.success, m.success5, m.time);
    end
end

function runCrit(P, tag, seed, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
    nm = numel(cfg.critModes);
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset', P(k).dataset, 'name', P(k).name, 'success', zeros(1,nm), ...
                   'success5', zeros(1,nm), 'RMSE', nan(1,nm), 'time', NaN);
        try
            [Is, Io, Hgt] = loadPair(P(k));
            rng(seed + k, 'twister');
            t0 = tic; r = phaseCoherenceRegistrationE22(Is, Io, prm); m.time = toc(t0);
            for j = 1:nm
                r2 = r; if isfield(r, 'fineT'), r2.tform = r.fineT{j}; end
                g = gtMetrics(r2, Hgt, size(Io(:,:,1)), cfg, struct());
                m.success(j) = g.success; m.success5(j) = g.success5; m.RMSE(j) = g.RMSE;
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-14s SR3 none/|ncc|/mi/cmpc = %s  t=%.0fs\n', k, numel(P), m.name, sprintf('%d', m.success), m.time);
    end
end

function m = gtMetrics(r, Hgt, sz, cfg, m)
    m.RMSE = NaN; m.success = 0; m.success5 = 0;
    if isfield(r,'matchedPts1') && ~isempty(r.matchedPts1)
        e = sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2));
        m.nFinal = size(r.matchedPts1,1); m.NCM = nnz(e < cfg.corrThresh);
        m.precision = 100 * m.NCM / m.nFinal;
    end
    if isfield(r,'tform') && ~isempty(r.tform) && isfield(r,'success') && r.success
        [gx, gy] = meshgrid(linspace(1,sz(2),cfg.nGrid), linspace(1,sz(1),cfg.nGrid));
        Q = [gx(:) gy(:)];
        m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
        m.success = m.RMSE < cfg.srThresh; m.success5 = m.RMSE < 5;
    end
end

%% ---------------- summary -------------------------------------------------
function summarize(cfg)
    out = fullfile(cfg.outDir, 'Summary_E22.xlsx'); if exist(out, 'file'), delete(out); end
    F = loadRun(cfg.refFull);
    if isempty(F), error('FULL reference not found: %s', cfg.refFull); end
    key = @(T) strcat(T.dataset, '/', T.name);
    fprintf('\nNEW TABLE 7 - single-variable ablation of the FINAL method, 120 test pairs\n');
    fprintf('%-4s %-52s %6s %6s %7s %7s %8s %8s  %s\n', 'Var', 'Change', 'SR3', 'SR5', 'NCM', 'Prec', 'p(SR3)', 'p(NCM)', 'per dataset SR3/SR5');
    rows = {};
    list = {'FULL', 'Final method (Stages 1-5)', cfg.refFull};
    for v = 1:size(cfg.variants, 1)
        list(end+1,:) = {cfg.variants{v,1}, cfg.variants{v,2}, fullfile(cfg.outDir, ['abl_' cfg.variants{v,1}])}; %#ok<AGROW>
    end
    list(end+1,:) = {'A9', 'No fine alignment (Stage 5 removed)', cfg.refNoFine};
    for v = 1:size(list,1)
        T = loadRun(list{v,3});
        if isempty(T), fprintf('%-4s (not run yet)\n', list{v,1}); continue; end
        [~, ia, ib] = intersect(key(T), key(F));
        p3 = NaN; pN = NaN;
        if ~strcmp(list{v,1}, 'FULL')
            p3 = mcnemarExact(T.success(ia) > 0, F.success(ib) > 0);
            pN = signrank(double(T.NCM(ia)), double(F.NCM(ib)));
        end
        prec = NaN; if ismember('precision', T.Properties.VariableNames), prec = mean(T.precision, 'omitnan'); end
        ds = unique(T.dataset); pd = '';
        for j = 1:numel(ds)
            w = strcmp(T.dataset, ds{j});
            pd = [pd sprintf(' %s %d/%d', regexprep(ds{j}, '^[0-9]+\.', ''), nnz(T.success(w)), nnz(T.success5(w)))]; %#ok<AGROW>
        end
        fprintf('%-4s %-52s %6.1f %6.1f %7.1f %7.1f %8.4f %8.4f  n=%d%s\n', list{v,1}, list{v,2}, 100*mean(T.success), ...
            100*mean(T.success5), mean(T.NCM), prec, p3, pN, height(T), pd);
        rows(end+1,:) = {list{v,1}, list{v,2}, height(T), 100*mean(T.success), 100*mean(T.success5), mean(T.NCM), prec, p3, pN}; %#ok<AGROW>
    end
    if ~isempty(rows)
        writetable(cell2table(rows, 'VariableNames', {'Variant','Change','N','SR3','SR5','NCM','Precision','p_SR3_vs_FULL','p_NCM_vs_FULL'}), out, 'Sheet', 'ablation_final');
    end
    nm = numel(cfg.critModes); jc = find(strcmp(cfg.critModes, 'cmpc')); j0 = find(strcmp(cfg.critModes, 'none'));
    for s = cfg.critSets
        T = loadRun(fullfile(cfg.outDir, ['crit_' s{1}])); if isempty(T), continue; end
        S3 = vertcat(T.success); S5 = vertcat(T.success5); E = vertcat(T.RMSE);
        fprintf('\nCRITERIA, %s: %d pairs (same Stage 4 estimate for all criteria)\n', s{1}, size(S3,1));
        fprintf('%-32s %7s %7s %9s %10s %10s %16s\n', 'Criterion', 'SR3', 'SR5', 'med.RMSE', 'p vs none', 'p vs ours', 'ours-only/other');
        rows = cell(nm, 7);
        for j = 1:nm
            p0 = mcnemarExact(S3(:,j)>0, S3(:,j0)>0); pc = mcnemarExact(S3(:,j)>0, S3(:,jc)>0);
            fprintf('%-32s %7.1f %7.1f %9.2f %10.4f %10.4f %8d/%-7d\n', cfg.critNames{j}, 100*mean(S3(:,j)), 100*mean(S5(:,j)), ...
                median(E(:,j), 'omitnan'), p0, pc, nnz(S3(:,jc) & ~S3(:,j)), nnz(~S3(:,jc) & S3(:,j)));
            rows(j,:) = {cfg.critNames{j}, size(S3,1), 100*mean(S3(:,j)), 100*mean(S5(:,j)), median(E(:,j),'omitnan'), p0, pc};
        end
        writetable(cell2table(rows, 'VariableNames', {'Criterion','N','SR3','SR5','MedianRMSE','p3_vs_none','p3_vs_ours'}), out, 'Sheet', ['crit_' s{1}]);
        % check against E19: 'none' and 'cmpc' must reproduce the E19 columns
        R = loadRun(fullfile(cfg.baseDir, 'GT_Evaluation_E19', s{1}));
        if ~isempty(R)
            [~, ia, ib] = intersect(key(T), key(R)); R3 = vertcat(R.success);
            fprintf('Check vs E19: none same on %d/%d pairs, cmpc same on %d/%d pairs\n', ...
                nnz(S3(ia,j0) == R3(ib,1)), numel(ia), nnz(S3(ia,jc) == R3(ib,5)), numel(ia));
        end
    end
    fprintf('\nSaved %s\nSend me everything printed above.\n', out);
end

%% ---------------- helpers --------------------------------------------------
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
    F = dir(fullfile(folder, '*.mat')); T = table();
    if isempty(F), return; end
    C = cell(numel(F), 1);
    for i = 1:numel(F), C{i} = orderfields(load(fullfile(F(i).folder, F(i).name))); end
    try, T = struct2table([C{:}]'); catch, T = table(); end
end
function p = mcnemarExact(a, b)
    n01 = nnz(a & ~b); n10 = nnz(~a & b); n = n01 + n10;
    if n == 0, p = 1; return; end
    p = min(1, 2 * binocdf(min(n01, n10), n, 0.5));
end
