%% E9_fine_alignment.m  -  revision round 2: phase coherence for fine alignment
% =========================================================================
% BEFORE RUNNING: copy phaseCoherenceRegistrationE9.m into G:\Revision_Experiments\functions_E.
% Put this script in G:\Revision_Experiments. Output: ...\Datasets\GT_Evaluation_E9.
%
% WHY: E8 (guarded one-to-one rough RANSAC, 3 candidates per keypoint) was adopted
% by the fixed rule: validation SR3 17.7 -> 20.8 %, SR5 33.8 -> 45.4 %. Many pairs
% are now registered within 3-5 px, so the remaining limit is precision. E9 tests
% the role where phase coherence BETWEEN the two images should help: fine
% alignment. Three similarity measures are compared IN THE SAME ROLE, with the same
% points, search window (+-3 px), window size (17 x 17) and refit:
%   fine_cmpc : cross-modal phase coherence (all 24 log-Gabor bands)
%   fine_ncc  : normalised cross-correlation of intensities
%   fine_pc   : normalised cross-correlation of phase-congruency maps
% All settings of the fine alignment were fixed before running, not tuned.
%
% MODES
%   'val'     : 3 runs on the 130 validation pairs                        ~3 h
%   'decide'  : rule below, writes chosen.mat
%   'test'    : ONCE on the 120 test pairs: test_off (final method, must give
%               SR3 = 17.5 %), test_top3_guard (E8) and the E9 choice (if any)
%   'summary' : Summary_E9.xlsx
%
% DECISION RULE (fixed in advance): the fine-alignment run with the highest
% validation SR3 (ties: SR5) is adopted only if SR3 >= 20.77 + 3 = 23.77 %
% (E8 top3_guard on the same 130 pairs). Phase coherence is credited only if
% fine_cmpc is that run AND beats fine_ncc and fine_pc.
% After E9 the method is FROZEN; the next step is the held-out OSdataset test.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));

cfg.baseDir   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir    = fullfile(cfg.baseDir, 'GT_Evaluation_E9');
cfg.refVal    = fullfile(cfg.baseDir, 'GT_Evaluation_E8', 'val_top3_guard');   % E8 method, same 130 pairs
cfg.offVal    = fullfile(cfg.baseDir, 'GT_Evaluation_E6', 'val_off');          % final method
cfg.pairList1 = fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat');
cfg.pairList2 = fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat');
cfg.mode = {'test','summary'};     % tonight; then {'test','summary'}
cfg.seed = 2026; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10; cfg.maxHyp = 5;
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false);
cfg.base = struct('roughGuard',true,'roughTrials',20000,'topK',3);          % E8 top3_guard
cfg.runs = {
  'fine_cmpc', struct('fineMode','cmpc');
  'fine_ncc',  struct('fineMode','ncc');
  'fine_pc',   struct('fineMode','pc')};
cfg.minGain = 3;

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
S1 = load(cfg.pairList1); P1 = S1.P; S2 = load(cfg.pairList2);
VAL  = [P1(strcmp({P1.split}, 'val')), S2.P(:)'];
TEST = P1(strcmp({P1.split}, 'test'));
fprintf('Validation pairs: %d, test pairs: %d\n', numel(VAL), numel(TEST));
reg = @(Is,Io,p) phaseCoherenceRegistrationE9(Is,Io,p);

for mode = cellstr(cfg.mode)
  switch mode{1}
    case 'val'
      for c = 1:size(cfg.runs,1)
          runSet(VAL, ['val_' cfg.runs{c,1}], reg, mergeStruct(mergeStruct(cfg.full, cfg.base), cfg.runs{c,2}), cfg);
      end
    case 'decide'
      decide(cfg);
    case 'test'
      C = load(fullfile(cfg.outDir, 'chosen.mat'));
      runSet(TEST, 'test_off', reg, cfg.full, cfg);                                   % final method (Table 7)
      runSet(TEST, 'test_top3_guard', reg, mergeStruct(cfg.full, cfg.base), cfg);     % E8
      if ~strcmp(C.run, 'off')
          k = find(strcmp(cfg.runs(:,1), C.run));
          runSet(TEST, ['test_' C.run], reg, mergeStruct(mergeStruct(cfg.full, cfg.base), cfg.runs{k,2}), cfg);
      end
    case 'summary'
      summarizeE9(cfg);
  end
end

%% ========================================================================
function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function decide(cfg)
    R = loadRun(cfg.refVal); if isempty(R), error('E8 val_top3_guard not found: %s', cfg.refVal); end
    off = 100*mean(R.success);
    rows = {'top3_guard (E8)', off, 100*mean(R.success5)};
    for c = 1:size(cfg.runs,1)
        T = loadRun(fullfile(cfg.outDir, ['val_' cfg.runs{c,1}]));
        if isempty(T), error('validation run %s missing', cfg.runs{c,1}); end
        rows(end+1,:) = {cfg.runs{c,1}, 100*mean(T.success), 100*mean(T.success5)}; %#ok<AGROW>
    end
    D = cell2table(rows, 'VariableNames', {'Run','SR3','SR5'}); disp(D);
    cand = sortrows(D(2:end,:), {'SR3','SR5'}, 'descend');
    if cand.SR3(1) >= off + cfg.minGain, run = cand.Run{1}; else, run = 'off'; end
    fprintf('DECISION (rule fixed in advance): %s\n', run);
    save(fullfile(cfg.outDir, 'chosen.mat'), 'run', 'D');
end

function summarizeE9(cfg)
    out = fullfile(cfg.outDir, 'Summary_E9.xlsx'); if exist(out,'file'), delete(out); end
    D = dir(cfg.outDir); D = D([D.isdir] & (startsWith({D.name},'val_') | startsWith({D.name},'test_')));
    rows = {}; drows = {};
    Rv = loadRun(cfg.refVal); Rt = loadRun(fullfile(cfg.outDir, 'test_top3_guard'));
    for k = 1:numel(D)
        T = loadRun(fullfile(cfg.outDir, D(k).name)); if isempty(T), continue; end
        if startsWith(D(k).name, 'val_'), R = Rv; else, R = Rt; end
        if strcmp(D(k).name, 'test_top3_guard'), R = loadRun(fullfile(cfg.outDir, 'test_off')); end   % E8 vs final method
        p = NaN;
        if ~isempty(R) && ~strcmp(D(k).name, 'test_off')
            [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(R.dataset,'/',R.name));
            if numel(ia) > 5, p = mcnemarExact(T.success(ia) > 0, R.success(ib) > 0); end
        end
        rm = T.RMSE(T.success == 1);
        rows(end+1,:) = {D(k).name, height(T), 100*mean(T.success), 100*mean(T.success5), mean(T.NCM), mean(rm), ...
                         100*mean(T.nPutCorrect >= 10), mean(T.time,'omitnan'), p}; %#ok<AGROW>
        ds = unique(T.dataset);
        for j = 1:numel(ds)
            w = strcmp(T.dataset, ds{j});
            drows(end+1,:) = {D(k).name, ds{j}, nnz(w), 100*mean(T.success(w)), 100*mean(T.success5(w)), median(T.nPutCorrect(w))}; %#ok<AGROW>
        end
    end
    S = cell2table(rows, 'VariableNames', {'Run','N','SR3','SR5','NCM','RMSE_success','PctPairs_10correctPutative','Time','p_McNemar_vs_reference'});
    disp(S); writetable(S, out, 'Sheet', 'runs');
    P = cell2table(drows, 'VariableNames', {'Run','dataset','N','SR3','SR5','MedianCorrectPutative'});
    disp(P); writetable(P, out, 'Sheet', 'per_dataset');
    A = loadRun(fullfile(cfg.outDir, 'val_fine_cmpc'));                % same role, different measure
    for o = {'val_fine_ncc', 'val_fine_pc'}
        B = loadRun(fullfile(cfg.outDir, o{1}));
        if isempty(A) || isempty(B), continue; end
        [~, ia, ib] = intersect(strcat(A.dataset,'/',A.name), strcat(B.dataset,'/',B.name));
        fprintf('fine_cmpc vs %s: SR3 %.1f vs %.1f %%, SR5 %.1f vs %.1f %%, McNemar p(SR3) = %.3f\n', o{1}, ...
            100*mean(A.success(ia)), 100*mean(B.success(ib)), 100*mean(A.success5(ia)), 100*mean(B.success5(ib)), ...
            mcnemarExact(A.success(ia) > 0, B.success(ib) > 0));
    end
    fprintf('Saved %s\n', out);
end

function a = aucRank(s, y)
    r = tiedrank(s); n1 = nnz(y); n0 = nnz(~y);
    a = (sum(r(y)) - n1*(n1+1)/2) / (n1*n0);
end

function p = mcnemarExact(a, b)
    n01 = nnz(a & ~b); n10 = nnz(~a & b); n = n01 + n10;
    if n == 0, p = 1; return; end
    p = min(1, 2 * binocdf(min(n01, n10), n, 0.5));
end

%% ---------------- shared evaluation (as in Evaluate_GT / E5) ------------
function runSet(S, tag, fcn, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od,'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(S));
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = emptyM(cfg);
        try
            [Is, Io, Hgt] = loadPair(S(k));
            rng(cfg.seed + k, 'twister');
            t0 = tic; r = fcn(Is, Io, prm); tt = toc(t0);
            m = gtMetrics(r, Hgt, size(Io(:,:,1)), cfg); m.time = tt;
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        m.dataset = S(k).dataset; m.name = S(k).name;
        save(f, '-struct', 'm');
        fprintf('  %-16s %-20s NCM=%4d RMSE=%6.2f SR=%d | hyp=%d oracle=%d correctPut=%4d | t=%.1fs\n', ...
            m.dataset, m.name, m.NCM, m.RMSE, m.success, nnz(~isnan(m.hypRMSE)), any(m.hypRMSE < 3), m.nPutCorrect, m.time);
    end
end

function m = emptyM(cfg)
    m = struct('NCM',0,'CMR',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'Rep',0,'nPut',0,'nFinal',0,'time',NaN, ...
        'nPutCorrect',0,'cmScore',NaN,'hypRMSE',nan(1,cfg.maxHyp),'hypNCM',nan(1,cfg.maxHyp), ...
        'hypSup',nan(1,cfg.maxHyp),'hypCM',nan(1,cfg.maxHyp));
end

function [Is, Io, Hgt] = loadPair(p)
    Is = imread(p.sar); Io = imread(p.opt);
    [h, w, ~] = size(Is);
    C  = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1];
    Ac = C * p.A / C;
    Is = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    if ~isequal(size(Is,1:2), size(Io,1:2)), Io = imresize(Io, [h w]); end
    Hgt = inv(Ac);
end

function m = gtMetrics(r, Hgt, sz, cfg)
    m = emptyM(cfg);
    [gx, gy] = meshgrid(linspace(1,sz(2),cfg.nGrid), linspace(1,sz(1),cfg.nGrid));
    Q = [gx(:) gy(:)]; Qgt = applyH(Hgt, Q);
    if isfield(r,'matchedPts1') && ~isempty(r.matchedPts1)
        e = sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2));
        m.nFinal = size(r.matchedPts1,1); m.NCM = nnz(e < cfg.corrThresh);
        m.precision = 100 * m.NCM / m.nFinal;
    end
    if isfield(r,'putativePts1') && ~isempty(r.putativePts1)
        m.nPut = size(r.putativePts1,1); m.CMR = 100 * m.NCM / m.nPut;
        m.nPutCorrect = nnz(sqrt(sum((applyH(Hgt, r.putativePts1) - r.putativePts2).^2, 2)) < cfg.corrThresh);
    end
    if isfield(r,'kp1') && ~isempty(r.kp1) && ~isempty(r.kp2)
        q = applyH(Hgt, r.kp1);
        in = q(:,1)>=1 & q(:,1)<=sz(2) & q(:,2)>=1 & q(:,2)<=sz(1);
        if any(in)
            dmin = min(pdist2(q(in,:), r.kp2), [], 2);
            m.Rep = 100 * nnz(dmin < cfg.corrThresh) / min(nnz(in), size(r.kp2,1));
        end
    end
    if isfield(r,'tform') && ~isempty(r.tform) && isfield(r,'success') && r.success
        m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - Qgt).^2, 2)));
        m.success = m.RMSE < cfg.srThresh; m.success5 = m.RMSE < 5;
    end
    if isfield(r,'cmScore'), m.cmScore = r.cmScore; end
    if isfield(r,'hyp') && ~isempty(r.hyp)
        for j = 1:min(numel(r.hyp), cfg.maxHyp)
            H = r.hyp(j);
            m.hypRMSE(j) = sqrt(mean(sum((transformPointsForward(H.tform, Q) - Qgt).^2, 2)));
            if ~isempty(H.m1)
                m.hypNCM(j) = nnz(sqrt(sum((applyH(Hgt, H.m1) - H.m2).^2, 2)) < cfg.corrThresh);
            end
            m.hypSup(j) = H.sup; m.hypCM(j) = H.cm;
        end
    end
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
