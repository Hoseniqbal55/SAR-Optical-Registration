%% E7_rough_estimation.m  -  revision round 2: stronger rough model estimation
% =========================================================================
% BEFORE RUNNING: copy phaseCoherenceRegistrationE7.m into G:\Revision_Experiments\functions_E.
% Put this script in G:\Revision_Experiments. Output: ...\Datasets\GT_Evaluation_E7.
%
% WHY: E6 showed that when every SAR keypoint also proposes its 3 nearest optical
% candidates (topK = 3), the share of validation pairs with >= 10 CORRECT putative
% matches rises from 35 % to 85 %, but the success rate falls (13 %), because the
% rough RANSAC (3000 trials, confidence 99 %) can no longer find the right model
% among the extra outliers. Here the rough estimation is made stronger:
%   *_strong : 20000 trials, confidence 99.99 %
%   *_prog   : progressive sampling - RANSAC on the 300, 1000 and all matches with
%              the smallest descriptor distance, best model scored on all matches
% for topK = 1 (the final method's matches) and topK = 3.
%
% MODES
%   'val'     : 4 runs on the 130 validation pairs                         ~4-5 h
%   'decide'  : rule below, writes chosen.mat
%   'test'    : test_off (must reproduce Table 7: SR3 = 17.5 %) + the chosen run,
%               ONCE on the 120 test pairs
%   'summary' : Summary_E7.xlsx
%
% DECISION RULE (fixed in advance): the run with the highest validation SR3
% (ties: SR5) is adopted only if its SR3 is at least 3 percentage points above the
% final method on the same 130 pairs (E6 val_off = 17.69 %).
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));

cfg.baseDir   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir    = fullfile(cfg.baseDir, 'GT_Evaluation_E7');
cfg.refVal    = fullfile(cfg.baseDir, 'GT_Evaluation_E6', 'val_off');   % final method, same 130 pairs
cfg.pairList1 = fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat');
cfg.pairList2 = fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat');
cfg.mode      = {'val', 'decide', 'summary'};     % tonight; then {'test','summary'}
cfg.seed = 2026; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10; cfg.maxHyp = 5;
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false);
cfg.runs = {
  'top1_strong', struct('roughTrials',20000,'roughConf',99.99);
  'top1_prog',   struct('roughTrials',10000,'roughConf',99.99,'roughSubsets',[300 1000 Inf]);
  'top3_strong', struct('topK',3,'roughTrials',20000,'roughConf',99.99);
  'top3_prog',   struct('topK',3,'roughTrials',10000,'roughConf',99.99,'roughSubsets',[300 1000 Inf])};
cfg.minGain = 3;

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
S1 = load(cfg.pairList1); P1 = S1.P; S2 = load(cfg.pairList2);
VAL  = [P1(strcmp({P1.split}, 'val')), S2.P(:)'];
TEST = P1(strcmp({P1.split}, 'test'));
fprintf('Validation pairs: %d, test pairs: %d\n', numel(VAL), numel(TEST));
reg = @(Is,Io,p) phaseCoherenceRegistrationE7(Is,Io,p);

for mode = cellstr(cfg.mode)
  switch mode{1}
    case 'val'
      for c = 1:size(cfg.runs,1)
          runSet(VAL, ['val_' cfg.runs{c,1}], reg, mergeStruct(cfg.full, cfg.runs{c,2}), cfg);
      end
    case 'decide'
      decide(cfg);
    case 'test'
      C = load(fullfile(cfg.outDir, 'chosen.mat'));
      runSet(TEST, 'test_off', reg, cfg.full, cfg);
      if ~strcmp(C.run, 'off')
          k = find(strcmp(cfg.runs(:,1), C.run));
          runSet(TEST, ['test_' C.run], reg, mergeStruct(cfg.full, cfg.runs{k,2}), cfg);
      end
    case 'summary'
      summarizeE7(cfg);
  end
end

%% ========================================================================
function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function decide(cfg)
    R = loadRun(cfg.refVal); if isempty(R), error('E6 val_off not found: %s', cfg.refVal); end
    off = 100*mean(R.success);
    rows = {'off (E6 val_off)', off, 100*mean(R.success5)};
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

function summarizeE7(cfg)
    out = fullfile(cfg.outDir, 'Summary_E7.xlsx'); if exist(out,'file'), delete(out); end
    D = dir(cfg.outDir); D = D([D.isdir] & (startsWith({D.name},'val_') | startsWith({D.name},'test_')));
    rows = {}; drows = {};
    Rv = loadRun(cfg.refVal); Rt = loadRun(fullfile(cfg.outDir, 'test_off'));
    for k = 1:numel(D)
        T = loadRun(fullfile(cfg.outDir, D(k).name)); if isempty(T), continue; end
        if startsWith(D(k).name, 'val_'), R = Rv; else, R = Rt; end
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
    S = cell2table(rows, 'VariableNames', {'Run','N','SR3','SR5','NCM','RMSE_success','PctPairs_10correctPutative','Time','p_vs_off_McNemar'});
    disp(S); writetable(S, out, 'Sheet', 'runs');
    P = cell2table(drows, 'VariableNames', {'Run','dataset','N','SR3','SR5','MedianCorrectPutative'});
    disp(P); writetable(P, out, 'Sheet', 'per_dataset');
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
