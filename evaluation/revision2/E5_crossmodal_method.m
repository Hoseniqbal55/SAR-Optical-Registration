%% E5_crossmodal_method.m  -  revision round 2: build cross-modal phase coherence into the method
% =========================================================================
% BEFORE RUNNING: copy phaseCoherenceRegistrationCM.m and crossModalCoherence.m
% into G:\Revision_Experiments\functions_E. Put this script in G:\Revision_Experiments.
% Output: ...\Datasets\GT_Evaluation_E5 (nothing existing is changed).
%
% Answers the professor's comment that the test set was involved in design
% choices: every option is chosen on VALIDATION pairs only, with a decision rule
% fixed here IN ADVANCE; the test pairs are used once, at the end.
%
% MODES
%   'val'        : all configurations below on the 130 validation pairs
%                  (30 of PairList + 100 of PairList2).                     ~3 h
%   'decide'     : applies the rule below and writes chosen.mat.
%   'test'       : runs 'off' (must reproduce Table 7: SR3 = 17.5 %) and the
%                  chosen configuration ONCE on the 120 test pairs.          ~1.2 h
%   'align_rift' : (problem 2) an INDEPENDENT method (RIFT) on the unwarped test
%                  pairs. If RIFT and the proposed method both find the same
%                  offset away from identity, the dataset pair itself is not
%                  aligned (wrong ground truth), not the method.            ~15 min
%   'summary'    : Summary_E5.xlsx
%
% DECISION RULE (fixed in advance): the cross-modal configuration with the highest
% validation SR3 is adopted only if its SR3 is at least 3 percentage points above
% 'off' on the 130 validation pairs; ties are broken by SR5. Otherwise 'off' stays.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
addpath(fullfile(pwd, 'baselines'));
baselineDirs = struct('RIFT', 'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main');

cfg.baseDir   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir    = fullfile(cfg.baseDir, 'GT_Evaluation_E5');
cfg.e4Dir     = fullfile(cfg.baseDir, 'GT_Evaluation_E4');
cfg.pairList1 = fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat');
cfg.pairList2 = fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat');
cfg.mode      = {'align_rift', 'val', 'decide', 'summary'};   % night 1; then {'test','summary'}
cfg.seed = 2026; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true);
cfg.configs = {
  'off',        struct('cmMode','off');
  'conf',       struct('cmMode','conf');
  'select50',   struct('cmMode','select','cmKeep',0.5);
  'select70',   struct('cmMode','select','cmKeep',0.7);
  'both50',     struct('cmMode','both','cmKeep',0.5)};
cfg.minGain = 3;     % percentage points (decision rule)

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
S1 = load(cfg.pairList1); P1 = S1.P; S2 = load(cfg.pairList2);
VAL  = [P1(strcmp({P1.split}, 'val')), S2.P(:)'];
TEST = P1(strcmp({P1.split}, 'test'));
fprintf('Validation pairs: %d, test pairs: %d\n', numel(VAL), numel(TEST));
reg = @(Is,Io,p) phaseCoherenceRegistrationCM(Is,Io,p);

for mode = cellstr(cfg.mode)
  switch mode{1}
    case 'val'
      for c = 1:size(cfg.configs,1)
          runSet(VAL, ['val_' cfg.configs{c,1}], reg, mergeStruct(cfg.full, cfg.configs{c,2}), cfg);
      end
    case 'decide'
      decide(cfg);
    case 'test'
      C = load(fullfile(cfg.outDir, 'chosen.mat'));
      runSet(TEST, 'test_off', reg, mergeStruct(cfg.full, struct('cmMode','off')), cfg);
      if ~strcmp(C.name, 'off')
          k = find(strcmp(cfg.configs(:,1), C.name));
          runSet(TEST, ['test_' C.name], reg, mergeStruct(cfg.full, cfg.configs{k,2}), cfg);
      end
    case 'align_rift'
      alignRift(TEST, cfg, baselineDirs);
    case 'summary'
      summarizeE5(cfg);
  end
end

%% ========================================================================
function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function decide(cfg)
    rows = {};
    for c = 1:size(cfg.configs,1)
        T = loadRun(fullfile(cfg.outDir, ['val_' cfg.configs{c,1}]));
        if isempty(T), error('validation run %s missing', cfg.configs{c,1}); end
        rows(end+1,:) = {cfg.configs{c,1}, height(T), 100*mean(T.success), 100*mean(T.success5)}; %#ok<AGROW>
    end
    V = cell2table(rows, 'VariableNames', {'Config','N','SR3','SR5'}); disp(V);
    base = V.SR3(strcmp(V.Config,'off'));
    cand = V(~strcmp(V.Config,'off'), :);
    cand = sortrows(cand, {'SR3','SR5'}, 'descend');
    if cand.SR3(1) >= base + cfg.minGain, name = cand.Config{1}; else, name = 'off'; end
    fprintf('DECISION (rule fixed in advance): %s\n', name);
    save(fullfile(cfg.outDir, 'chosen.mat'), 'name', 'V');
end

function alignRift(S, cfg, D)
    od = fullfile(cfg.outDir, 'align_rift'); if ~exist(od,'dir'), mkdir(od); end
    addpath(genpath(D.RIFT)); addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
    fprintf('\n=== RIFT on the unwarped test pairs ===\n');
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset',S(k).dataset,'name',S(k).name,'tx',NaN,'ty',NaN,'errIdentity',NaN,'nInl',0);
        try
            Is = imread(S(k).sar); Io = imread(S(k).opt);
            if ~isequal(size(Io,1:2), size(Is,1:2)), Io = imresize(Io, size(Is,1:2)); end
            rng(cfg.seed + k, 'twister');
            r = runRIFTWrapper(Is, Io, struct());
            if isfield(r,'tform') && ~isempty(r.tform) && r.success
                [gx, gy] = meshgrid(linspace(1,size(Io,2),cfg.nGrid), linspace(1,size(Io,1),cfg.nGrid));
                Q = [gx(:) gy(:)]; d = transformPointsForward(r.tform, Q) - Q;
                m.errIdentity = sqrt(mean(sum(d.^2,2))); m.tx = mean(d(:,1)); m.ty = mean(d(:,2));
                m.nInl = size(r.matchedPts1,1);
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %-16s %-18s RIFT offset (%6.2f, %6.2f) px, error vs identity %6.2f\n', m.dataset, m.name, m.tx, m.ty, m.errIdentity);
    end
end

function summarizeE5(cfg)
    out = fullfile(cfg.outDir, 'Summary_E5.xlsx'); if exist(out,'file'), delete(out); end
    % validation and test runs
    D = dir(cfg.outDir); D = D([D.isdir] & (startsWith({D.name},'val_') | startsWith({D.name},'test_')));
    rows = {};
    for k = 1:numel(D)
        T = loadRun(fullfile(cfg.outDir, D(k).name)); if isempty(T), continue; end
        ref = regexprep(D(k).name, '_.*$', '_off'); pS = NaN; pN = NaN;
        if ~strcmp(ref, D(k).name) && exist(fullfile(cfg.outDir, ref), 'dir')
            R = loadRun(fullfile(cfg.outDir, ref));
            [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(R.dataset,'/',R.name));
            if numel(ia) > 5
                pS = mcnemarExact(T.success(ia) > 0, R.success(ib) > 0);
                pN = signrank(T.NCM(ia), R.NCM(ib));
            end
        end
        rm = T.RMSE(T.success == 1);
        rows(end+1,:) = {D(k).name, height(T), 100*mean(T.success), 100*mean(T.success5), mean(T.NCM), mean(rm), ref, pS, pN}; %#ok<AGROW>
    end
    if ~isempty(rows)
        S = cell2table(rows, 'VariableNames', {'Run','N','SR3','SR5','NCM','RMSE_success','ComparedTo','p_SR_McNemar','p_NCM_Wilcoxon'});
        disp(S); writetable(S, out, 'Sheet', 'runs');
    end
    % independent alignment check: proposed (E4) vs RIFT on unwarped pairs
    A = loadRun(fullfile(cfg.e4Dir, 'align')); B = loadRun(fullfile(cfg.outDir, 'align_rift'));
    if ~isempty(A) && ~isempty(B)
        [~, ia, ib] = intersect(strcat(A.dataset,'/',A.name), strcat(B.dataset,'/',B.name));
        A = A(ia,:); B = B(ib,:);
        both = ~isnan(A.tx) & ~isnan(B.tx) & A.errIdentity < 30 & B.errIdentity < 30;
        agree = hypot(A.tx - B.tx, A.ty - B.ty);
        J = table(A.dataset, A.name, A.tx, A.ty, A.errIdentity, B.tx, B.ty, B.errIdentity, agree, ...
            'VariableNames', {'dataset','name','tx_proposed','ty_proposed','err_proposed','tx_RIFT','ty_RIFT','err_RIFT','offsetDifference'});
        writetable(J, out, 'Sheet', 'align_pairs');
        ds = unique(A.dataset); rows = {};
        for i = 1:numel(ds)
            s = both & strcmp(A.dataset, ds{i});
            shifted = s & A.errIdentity > 3 & B.errIdentity > 3;          % both methods: not identity
            consistent = shifted & agree < 2;                              % ... and the same offset
            rows(end+1,:) = {ds{i}, nnz(s), median(A.errIdentity(s)), median(B.errIdentity(s)), ...
                nnz(shifted), nnz(consistent), median(agree(s))}; %#ok<AGROW>
        end
        Z = cell2table(rows, 'VariableNames', {'dataset','PairsBothRegistered','MedianErr_proposed','MedianErr_RIFT', ...
            'BothAway3px','BothSameOffset','MedianOffsetDifference'});
        disp(Z); writetable(Z, out, 'Sheet', 'align_summary');
    end
    fprintf('Saved %s\n', out);
end

function p = mcnemarExact(a, b)
    n01 = nnz(~a & b); n10 = nnz(a & ~b); n = n01 + n10;
    if n == 0, p = 1; return; end
    p = min(1, 2 * binocdf(min(n01, n10), n, 0.5));
end

%% ---------------- shared evaluation (as in Evaluate_GT) -----------------
function runSet(S, tag, fcn, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od,'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(S));
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('NCM',0,'CMR',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'Rep',0,'nPut',0,'nFinal',0,'time',NaN);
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
        fprintf('  %-16s %-20s NCM=%4d RMSE=%6.2f SR=%d t=%.1fs\n', m.dataset, m.name, m.NCM, m.RMSE, m.success, m.time);
    end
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
    m = struct('NCM',0,'CMR',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'Rep',0,'nPut',0,'nFinal',0,'time',NaN);
    if isfield(r,'matchedPts1') && ~isempty(r.matchedPts1)
        e = sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2));
        m.nFinal = size(r.matchedPts1,1); m.NCM = nnz(e < cfg.corrThresh);
        m.precision = 100 * m.NCM / m.nFinal;
    end
    if isfield(r,'putativePts1') && ~isempty(r.putativePts1)
        m.nPut = size(r.putativePts1,1); m.CMR = 100 * m.NCM / m.nPut;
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
        [gx, gy] = meshgrid(linspace(1,sz(2),cfg.nGrid), linspace(1,sz(1),cfg.nGrid));
        Q = [gx(:) gy(:)];
        m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
        m.success = m.RMSE < cfg.srThresh; m.success5 = m.RMSE < 5;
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
