%% E6_hypothesis_selection.m  -  revision round 2: cross-modal phase coherence for model selection
% =========================================================================
% BEFORE RUNNING: copy phaseCoherenceRegistrationE6.m into G:\Revision_Experiments\functions_E
% (crossModalCoherence.m from E5 must already be there). Put this script in
% G:\Revision_Experiments. Output: ...\Datasets\GT_Evaluation_E6 (nothing else is changed).
%
% WHY: E5 showed that ~44 % of the validation pairs fail grossly (RMSE > 10 px),
% because the rough RANSAC picks a wrong model. Re-weighting or filtering matches
% inside one model (E5) cannot repair that. Here the method produces up to 5
% DIFFERENT geometric hypotheses (sequential RANSAC; optionally 3 nearest optical
% candidates per SAR keypoint), and a hypothesis is chosen either by
%   'sup' : descriptor support (number of descriptor matches it explains) - the
%           criterion the method already uses, or
%   'cm'  : cross-modal phase coherence between the SAR image and the optical
%           image under that hypothesis (computed BETWEEN the two images).
% Both rules are applied to the SAME hypotheses, so any difference is due to the
% selection criterion alone.
%
% MODES
%   'val'     : 3 runs on the 130 validation pairs                        ~3-5 h
%               off       = final method (must reproduce E5 val_off: SR3 = 17.69 %)
%               seq5      = 5 sequential hypotheses
%               top3seq5  = 5 sequential hypotheses, 3 candidates per keypoint
%   'decide'  : applies the rule below, writes chosen.mat
%   'test'    : test_off + the chosen run, ONCE on the 120 test pairs      ~1-2 h
%   'summary' : Summary_E6.xlsx
%
% DECISION RULE (fixed in advance, as in E5): among seq5_sup, seq5_cm,
% top3seq5_sup and top3seq5_cm, the variant with the highest validation SR3
% (ties: SR5) is adopted only if its SR3 is at least 3 percentage points above
% 'off'. Cross-modal coherence is credited only if the '_cm' variant beats the
% '_sup' variant built from the same hypotheses.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));

cfg.baseDir   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir    = fullfile(cfg.baseDir, 'GT_Evaluation_E6');
cfg.pairList1 = fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat');
cfg.pairList2 = fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat');
cfg.mode      = {'val', 'decide', 'summary'};     % tonight; then {'test','summary'}
cfg.seed = 2026; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10; cfg.maxHyp = 5;
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true);
cfg.runs = {
  'off',      struct();
  'seq5',     struct('numStarts',5,'hypMode','seq');
  'top3seq5', struct('numStarts',5,'hypMode','seq','topK',3)};
cfg.minGain = 3;

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
S1 = load(cfg.pairList1); P1 = S1.P; S2 = load(cfg.pairList2);
VAL  = [P1(strcmp({P1.split}, 'val')), S2.P(:)'];
TEST = P1(strcmp({P1.split}, 'test'));
fprintf('Validation pairs: %d, test pairs: %d\n', numel(VAL), numel(TEST));
reg = @(Is,Io,p) phaseCoherenceRegistrationE6(Is,Io,p);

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
      summarizeE6(cfg);
  end
end

%% ========================================================================
function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function V = variants(T)
    % success of each selection rule from the stored hypotheses of one run
    n = height(T);
    sup = T.success > 0; sup5 = T.success5 > 0;
    cm = false(n,1); cm5 = false(n,1); orc = false(n,1); ncmCM = zeros(n,1);
    for i = 1:n
        r = T.hypRMSE(i,:); c = T.hypCM(i,:); v = ~isnan(r) & ~isnan(c);
        orc(i) = any(r < 3);
        if any(v)
            c(~v) = -Inf; [~, j] = max(c);
            cm(i) = r(j) < 3; cm5(i) = r(j) < 5; ncmCM(i) = T.hypNCM(i,j);
        end
    end
    V = struct('sup',sup,'sup5',sup5,'cm',cm,'cm5',cm5,'oracle',orc,'ncmSup',T.NCM,'ncmCM',ncmCM);
end

function decide(cfg)
    rows = {}; off = [];
    for c = 1:size(cfg.runs,1)
        T = loadRun(fullfile(cfg.outDir, ['val_' cfg.runs{c,1}]));
        if isempty(T), error('validation run %s missing', cfg.runs{c,1}); end
        V = variants(T);
        if strcmp(cfg.runs{c,1}, 'off')
            off = 100*mean(V.sup);
            rows(end+1,:) = {'off', 'off', 'sup', off, 100*mean(V.sup5), 100*mean(V.oracle)}; %#ok<AGROW>
        else
            rows(end+1,:) = {[cfg.runs{c,1} '_sup'], cfg.runs{c,1}, 'sup', 100*mean(V.sup), 100*mean(V.sup5), 100*mean(V.oracle)}; %#ok<AGROW>
            rows(end+1,:) = {[cfg.runs{c,1} '_cm'],  cfg.runs{c,1}, 'cm',  100*mean(V.cm),  100*mean(V.cm5),  100*mean(V.oracle)}; %#ok<AGROW>
        end
    end
    D = cell2table(rows, 'VariableNames', {'Variant','Run','Rule','SR3','SR5','Oracle_SR3'}); disp(D);
    fprintf('Check: val_off SR3 must be 17.69 %% (E5 val_off). Here: %.2f %%\n', off);
    cand = sortrows(D(~strcmp(D.Variant,'off'),:), {'SR3','SR5'}, 'descend');
    if cand.SR3(1) >= off + cfg.minGain
        variant = cand.Variant{1}; run = cand.Run{1}; rule = cand.Rule{1};
    else
        variant = 'off'; run = 'off'; rule = 'sup';
    end
    fprintf('DECISION (rule fixed in advance): %s\n', variant);
    save(fullfile(cfg.outDir, 'chosen.mat'), 'variant', 'run', 'rule', 'D');
end

function summarizeE6(cfg)
    out = fullfile(cfg.outDir, 'Summary_E6.xlsx'); if exist(out,'file'), delete(out); end
    D = dir(cfg.outDir); D = D([D.isdir] & (startsWith({D.name},'val_') | startsWith({D.name},'test_')));
    rows = {}; drows = {};
    for k = 1:numel(D)
        T = loadRun(fullfile(cfg.outDir, D(k).name)); if isempty(T), continue; end
        V = variants(T);
        rows(end+1,:) = {D(k).name, 'sup', height(T), 100*mean(V.sup), 100*mean(V.sup5), mean(V.ncmSup), 100*mean(V.oracle), NaN, ...
                         100*mean(T.nPutCorrect >= 10)}; %#ok<AGROW>
        if ~endsWith(D(k).name, '_off')
            rows(end+1,:) = {D(k).name, 'cm', height(T), 100*mean(V.cm), 100*mean(V.cm5), mean(V.ncmCM), 100*mean(V.oracle), ...
                             mcnemarExact(V.cm, V.sup), 100*mean(T.nPutCorrect >= 10)}; %#ok<AGROW>
        end
        ds = unique(T.dataset);
        for j = 1:numel(ds)
            w = strcmp(T.dataset, ds{j});
            drows(end+1,:) = {D(k).name, ds{j}, nnz(w), 100*mean(V.sup(w)), 100*mean(V.cm(w)), 100*mean(V.oracle(w)), ...
                              median(T.nPutCorrect(w))}; %#ok<AGROW>
        end
        if endsWith(D(k).name, '_off')                     % failure detection without ground truth
            h = ~isnan(T.cmScore) & T.cmScore > 0;
            if nnz(h) > 10 && any(T.success(h)) && any(~T.success(h))
                fprintf('%s: AUC of cross-modal coherence of the final model for "registration correct": %.3f (NCM as predictor: %.3f, n=%d)\n', ...
                    D(k).name, aucRank(T.cmScore(h), T.success(h) > 0), aucRank(T.NCM(h), T.success(h) > 0), nnz(h));
            end
        end
    end
    S = cell2table(rows, 'VariableNames', {'Run','Selection','N','SR3','SR5','NCM','Oracle_SR3','p_cm_vs_sup','PctPairs_10correctPutative'});
    disp(S); writetable(S, out, 'Sheet', 'variants');
    P = cell2table(drows, 'VariableNames', {'Run','dataset','N','SR3_sup','SR3_cm','Oracle_SR3','MedianCorrectPutative'});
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
