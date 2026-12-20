%% E19_ablation_phase.m  -  ablation: which criterion should the fine alignment use?
% =========================================================================
% Answers the professor's two questions on the experiments:
%   (1) Does phase coherence play a significant role? -> 'none' vs 'cmpc'
%   (2) Is phase coherence better than phase congruency? -> 'pck' vs 'cmpc'
% For every pair the method is run ONCE up to the rough transform; then five
% fine-alignment criteria are applied to the SAME rough transform and keypoints,
% with the same window (33 x 33) and the same random state:
%   none  : no fine alignment
%   ncc   : NCC of the intensities
%   pck   : NCC of phase-congruency maps (Kovesi)
%   gamma : NCC of the per-image stability coherence maps (submitted paper)
%   cmpc  : cross-modal phase coherence (final method)
% Data: SEN1-2 150 pairs (E12, exact ground truth), the 120 test pairs, OSdataset 424.
% Nothing is chosen from these results; the final method stays as frozen.
%
% BEFORE RUNNING: copy phaseCoherenceRegistrationE19.m into
% G:\Revision_Experiments\functions_E. Put this script in G:\Revision_Experiments.
% Runtime about 8-10 h for all three sets (run overnight). Resumable: press Run again
% and finished pairs are skipped. cfg.sets below chooses the sets.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E19');
cfg.sets    = {'SEN150', 'test120', 'OS424'};      % order of the runs
cfg.mode    = {'run', 'summary'};
cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;
cfg.modes   = {'none', 'ncc', 'pck', 'gamma', 'cmpc'};
cfg.names   = {'No fine alignment', 'NCC (intensity)', 'Phase congruency', ...
               'Per-image coherence gamma', 'Cross-modal phase coherence (ours)'};

full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3, 'fineHalf',16);
full.fineModes = cfg.modes;

if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
for mode = cfg.mode
    switch mode{1}
        case 'run'
            for s = cfg.sets
                [P, seed] = loadSet(s{1}, cfg);
                runSet(P, s{1}, seed, full, cfg);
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
        case 'OS424'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'PairListOS.mat')); P = S.P; seed = 2028;
    end
end

function runSet(P, tag, seed, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
    nm = numel(cfg.modes);
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset', P(k).dataset, 'name', P(k).name, 'success', zeros(1,nm), ...
                   'success5', zeros(1,nm), 'RMSE', nan(1,nm), 'fineInl', zeros(1,nm), 'time', NaN);
        try
            [Is, Io, Hgt] = loadPair(P(k));
            rng(seed + k, 'twister');                     % same seed as E10 / E12 / test120
            t0 = tic; r = phaseCoherenceRegistrationE19(Is, Io, prm); m.time = toc(t0);
            for j = 1:nm
                r2 = r; if isfield(r, 'fineT'), r2.tform = r.fineT{j}; end
                g = gtMetrics(r2, Hgt, size(Io(:,:,1)), cfg);
                m.success(j) = g.success; m.success5(j) = g.success5; m.RMSE(j) = g.RMSE;
            end
            if isfield(r, 'fineInl'), m.fineInl = r.fineInl; end
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-14s SR3 none/ncc/pck/gamma/cmpc = %s  t=%.0fs\n', k, numel(P), m.name, ...
            sprintf('%d', m.success), m.time);
    end
end

function summarize(cfg)
    out = fullfile(cfg.outDir, 'Summary_E19.xlsx'); if exist(out, 'file'), delete(out); end
    nm = numel(cfg.modes); jc = find(strcmp(cfg.modes, 'cmpc')); j0 = find(strcmp(cfg.modes, 'none'));
    for s = cfg.sets
        T = loadRun(fullfile(cfg.outDir, s{1})); if isempty(T), continue; end
        S3 = vertcat(T.success); S5 = vertcat(T.success5); E = vertcat(T.RMSE);
        fprintf('\n=== %s: %d pairs ===\n', s{1}, size(S3,1));
        fprintf('%-36s %7s %7s %9s %16s %16s\n', 'Fine-alignment criterion', 'SR3 %', 'SR5 %', 'med.RMSE', 'p vs none (3/5)', 'p vs ours (3/5)');
        rows = cell(nm, 8);
        for j = 1:nm
            p0 = [mcnemarExact(S3(:,j)>0, S3(:,j0)>0), mcnemarExact(S5(:,j)>0, S5(:,j0)>0)];
            pc = [mcnemarExact(S3(:,j)>0, S3(:,jc)>0), mcnemarExact(S5(:,j)>0, S5(:,jc)>0)];
            fprintf('%-36s %7.1f %7.1f %9.2f %8.4f/%-7.4f %8.4f/%-7.4f\n', cfg.names{j}, 100*mean(S3(:,j)), ...
                100*mean(S5(:,j)), median(E(:,j), 'omitnan'), p0, pc);
            rows(j,:) = {cfg.names{j}, size(S3,1), 100*mean(S3(:,j)), 100*mean(S5(:,j)), median(E(:,j),'omitnan'), p0(1), p0(2), pc(1)};
        end
        jn = find(strcmp(cfg.modes, 'ncc')); jp = find(strcmp(cfg.modes, 'pck'));
        fprintf('Pairs (SR3) ours-only / NCC-only: %d / %d;  ours-only / phase-congruency-only: %d / %d\n', ...
            nnz(S3(:,jc) & ~S3(:,jn)), nnz(~S3(:,jc) & S3(:,jn)), nnz(S3(:,jc) & ~S3(:,jp)), nnz(~S3(:,jc) & S3(:,jp)));
        writetable(cell2table(rows, 'VariableNames', {'Criterion','N','SR3','SR5','MedianRMSE','p3_vs_none','p5_vs_none','p3_vs_ours'}), ...
            out, 'Sheet', s{1});
        % check: the 'cmpc' and 'none' columns must reproduce the earlier runs of the same pairs
        ref = struct('OS424', {{'GT_Evaluation_E10', 'os_Proposed', 'os_Abl-noFine'}}, ...
                     'test120', {{'GT_Evaluation_E10', 'test120_Proposed', ''}});
        if isfield(ref, s{1})
            rr = ref.(s{1});
            for q = 2:3
                if isempty(rr{q}), continue; end
                R = loadRun(fullfile(cfg.baseDir, rr{1}, rr{q})); if isempty(R), continue; end
                [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(R.dataset,'/',R.name));
                jj = ternary(q == 2, jc, j0);
                fprintf('Check vs earlier run %s: same SR3 outcome on %d of %d pairs\n', rr{q}, ...
                    nnz((S3(ia,jj) > 0) == (R.success(ib) > 0)), numel(ia));
            end
        end
    end
    % why 20.8 % = 20.8 % on OSdataset in E10 (final method vs NCC fine alignment)
    A = loadRun(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'os_Proposed'));
    B = loadRun(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'os_Abl-fineNCC'));
    if ~isempty(A) && ~isempty(B)
        [~, ia, ib] = intersect(strcat(A.dataset,'/',A.name), strcat(B.dataset,'/',B.name));
        a = A.success(ia) > 0; b = B.success(ib) > 0;
        fprintf('\nE10 OSdataset SR3: ours %d, NCC %d; both %d, only ours %d, only NCC %d, neither %d\n', ...
            nnz(a), nnz(b), nnz(a & b), nnz(a & ~b), nnz(~a & b), nnz(~a & ~b));
    end
    fprintf('\nSaved %s\nSend me everything printed by the summary.\n', out);
end

function m = gtMetrics(r, Hgt, sz, cfg)
    m = struct('RMSE', NaN, 'success', 0, 'success5', 0);
    if isfield(r,'tform') && ~isempty(r.tform) && isfield(r,'success') && r.success
        [gx, gy] = meshgrid(linspace(1,sz(2),cfg.nGrid), linspace(1,sz(1),cfg.nGrid));
        Q = [gx(:) gy(:)];
        m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
        m.success = m.RMSE < cfg.srThresh; m.success5 = m.RMSE < 5;
    end
end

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

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end
