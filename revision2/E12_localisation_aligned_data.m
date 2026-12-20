%% E12_localisation_aligned_data.m  -  phase coherence vs NCC on data with VERIFIED alignment
% =========================================================================
% BEFORE RUNNING: phaseCoherenceRegistrationE11.m and fineSimilarity.m must be in
% G:\Revision_Experiments\functions_E (from E11). Put this script in G:\Revision_Experiments.
% Output: ...\Datasets\GT_Evaluation_E12 (nothing else is changed).
%
% WHY: in E11 every similarity measure (NCC included) located the true position
% within 1 px for only 5-8 % of the points - BELOW random (9/49 = 18 %). The ground
% truth of OSdataset is therefore not pixel-accurate, and E11 could not decide
% anything. The localisation question is asked again on SEN1-2, the only dataset
% whose alignment was verified independently BEFORE these tests (E5: two methods,
% median offset 1.7 px, no consistent offset).
%
% DATA: 150 NEW SEN1-2 pairs (test folder), disjoint from all pairs used before
% (PairList, PairList2, E3 large list). Same random affine protocol.
%
% MODES: 'pairs' | 'peak' | 'fine' | 'decide' | 'summary'   (same as E11)
%   'peak' also reports the share within 2 px, and the chance level, so the quality
%   of the ground truth itself can be checked: NCC must be clearly above chance.
%
% RULES (fixed in advance)
%   0. Validity: if NCC (ncc_h8) is not clearly above chance (within 1 px > 30 %),
%      the ground truth is not accurate enough and no conclusion is drawn.
%   1. As in E11, the phase-coherence setting (cmpc*/swcmpc*) with the highest
%      within-1-px accuracy is selected.
%   2. CLAIM about localisation: phase coherence between the images localises better
%      than NCC only if the selected setting beats ncc_h8 (pooled within 1 px) AND the
%      per-pair Wilcoxon test gives p < 0.05.
%   3. The METHOD is not changed by E12 unless the selected setting also gives
%      SR3 >= frozen + 3 points in 'fine' (as E11 rule 3).
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));

cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E12');
cfg.senSar  = fullfile(cfg.baseDir, '4.SEN1-2', 'test', 'sar');
cfg.senOpt  = fullfile(cfg.baseDir, '4.SEN1-2', 'test', 'opt');
cfg.used    = {fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'), ...
               fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat'), ...
               fullfile(cfg.baseDir, 'GT_Evaluation_E3', 'PairList_large.mat')};
cfg.mode    = {'pairs', 'peak', 'fine', 'decide', 'summary'};
cfg.nPairs = 150; cfg.nPts = 100; cfg.R = 3;
cfg.seed = 2030; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;
cfg.rotDeg = 10; cfg.scale = [0.90 1.10]; cfg.shear = 0.05; cfg.transPx = 20;
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false);
cfg.base   = struct('roughGuard',true,'roughTrials',20000,'topK',3);
cfg.frozen = mergeStruct(mergeStruct(cfg.full, cfg.base), struct('fineMode','ncc','fineHalf',8));
% similarity settings for 'peak': name, mode, half window, first scale, map family
cfg.sims = {
  'cmpc_h8',       'cmpc',   8, 1, 'cm';
  'cmpc_h16',      'cmpc',  16, 1, 'cm';
  'cmpc_s2_h16',   'cmpc',  16, 2, 'cm';
  'swcmpc_h8',     'swcmpc', 8, 1, 'cm';
  'swcmpc_h16',    'swcmpc',16, 1, 'cm';
  'swcmpc_s2_h16', 'swcmpc',16, 2, 'cm';
  'ncc_h8',        'ncc',    8, 1, 'ncc';
  'ncc_h16',       'ncc',   16, 1, 'ncc';
  'gamma_h8',      'gamma',  8, 1, 'other';
  'gamma_h16',     'gamma', 16, 1, 'other';
  'pc_h8',         'pc',     8, 1, 'other';
  'pc_h16',        'pc',    16, 1, 'other'};
reg = @(Is,Io,p) phaseCoherenceRegistrationE11(Is,Io,p);

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
for mode = cellstr(cfg.mode)
  switch mode{1}
    case 'pairs'
      P = buildSENList(cfg); fprintf('SEN1-2 (new): %d pairs\n', numel(P));
    case 'peak'
      P = buildSENList(cfg); peakRun(P, cfg);
    case 'fine'
      P = buildSENList(cfg); C = selectSims(cfg);
      runSet(P, 'fine_frozen', reg, cfg.frozen, cfg);
      runSet(P, ['fine_' C.cm], reg, fineParams(cfg, C.cm), cfg);
      if ~strcmp(C.ncc, 'ncc_h8'), runSet(P, ['fine_' C.ncc], reg, fineParams(cfg, C.ncc), cfg); end
    case 'decide'
      decideE11(cfg);
    case 'summary'
      summarizeE11(cfg);
  end
end

%% ========================================================================
function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function prm = fineParams(cfg, name)
    k = find(strcmp(cfg.sims(:,1), name));
    prm = mergeStruct(mergeStruct(cfg.full, cfg.base), ...
        struct('fineMode', cfg.sims{k,2}, 'fineHalf', cfg.sims{k,3}, 'fineScaleMin', cfg.sims{k,4}));
end

function P = buildSENList(cfg)
    f = fullfile(cfg.outDir, 'PairListSEN.mat');
    if exist(f, 'file'), S = load(f); P = S.P; return; end
    sf = listImgs(cfg.senSar); of = listImgs(cfg.senOpt);
    [~, sn] = cellfun(@fileparts, {sf.name}, 'UniformOutput', false);
    [~, on] = cellfun(@fileparts, {of.name}, 'UniformOutput', false);
    [common, is, io] = intersect(sn, on, 'stable');
    used = {};
    for u = 1:numel(cfg.used)
        if exist(cfg.used{u}, 'file')
            U = load(cfg.used{u}); U = U.P; used = [used, {U(strcmp({U.dataset}, '4.SEN1-2')).name}]; %#ok<AGROW>
        end
    end
    cand = find(~ismember(common, used));
    fprintf('SEN1-2: %d pairs, %d not used before\n', numel(common), numel(cand));
    rng(cfg.seed, 'twister');
    pick = sort(cand(randperm(numel(cand), min(cfg.nPairs, numel(cand)))));
    P = struct('dataset',{},'name',{},'sar',{},'opt',{},'split',{},'A',{});
    for j = 1:numel(pick)
        q = pick(j);
        P(j).dataset = '4.SEN1-2'; P(j).name = common{q};
        P(j).sar = fullfile(sf(is(q)).folder, sf(is(q)).name);
        P(j).opt = fullfile(of(io(q)).folder, of(io(q)).name);
        P(j).split = 'E12'; P(j).A = randomAffine(cfg);
    end
    save(f, 'P');
end

function A = randomAffine(cfg)
    r  = deg2rad((2*rand-1) * cfg.rotDeg);
    s  = cfg.scale(1) + rand * diff(cfg.scale);
    sh = (2*rand-1) * cfg.shear;
    t  = (2*rand(2,1)-1) * cfg.transPx;
    A  = [s*cos(r), -s*sin(r) + sh, t(1);  s*sin(r), s*cos(r), t(2);  0 0 1];
end

%% ---------------- localisation analysis with the ground truth -------------
function peakRun(S, cfg)
    od = fullfile(cfg.outDir, 'peak'); if ~exist(od,'dir'), mkdir(od); end
    p = cfg.full; R = cfg.R; hMax = max(cell2mat(cfg.sims(:,3)));
    fprintf('\n=== localisation of the similarity measures (%d pairs, %d points each) ===\n', numel(S), cfg.nPts);
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset', S(k).dataset, 'name', S(k).name, 'nPts', 0);
        for j = 1:size(cfg.sims,1), m.(['within1_' cfg.sims{j,1}]) = NaN; m.(['within2_' cfg.sims{j,1}]) = NaN; m.(['exact_' cfg.sims{j,1}]) = NaN; end
        try
            [Is, Io, Hgt] = loadPair(S(k), true);
            a = prep(Is); b = prep(Io); [rows, cols] = size(a);
            [G_s, ~, ~, ~, EOs] = computeStabilityPhaseCoherence(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            [G_o, ~, ~, ~, EOo] = computeStabilityPhaseCoherence(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            PCs = computePhaseCongruency(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf);
            PCo = computePhaseCongruency(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf);
            PCs = PCs / (max(PCs(:)) + 1e-10); PCo = PCo / (max(PCo(:)) + 1e-10);
            c = detectHarrisFeatures(im2uint8(a), 'MinQuality', 0.0001);
            c = c.selectStrongest(5000); pts = double(c.Location);
            q = applyH(Hgt, pts); mg = hMax + R + 3;
            in = pts(:,1) > mg & pts(:,1) < cols-mg & pts(:,2) > mg & pts(:,2) < rows-mg & ...
                 q(:,1) > mg & q(:,1) < cols-mg & q(:,2) > mg & q(:,2) < rows-mg;
            pts = pts(in,:); q = q(in,:);
            if size(pts,1) > cfg.nPts, sel = round(linspace(1, size(pts,1), cfg.nPts)); pts = pts(sel,:); q = q(sel,:); end
            L = Hgt(1:2,1:2); m.nPts = size(pts,1);
            for j = 1:size(cfg.sims,1)
                mode = cfg.sims{j,2}; h = cfg.sims{j,3}; s0 = cfg.sims{j,4};
                keepB = true(size(EOs)); keepB(1:s0-1, :) = false;
                switch mode
                    case 'gamma', [Sc, D] = fineSimilarity('pc', pts, q, L, h, R, a, b, G_s, G_o, {}, {});
                    case 'pc',    [Sc, D] = fineSimilarity('pc', pts, q, L, h, R, a, b, PCs, PCo, {}, {});
                    otherwise,    [Sc, D] = fineSimilarity(mode, pts, q, L, h, R, a, b, [], [], EOs(keepB), EOo(keepB));
                end
                [~, jb] = max(Sc, [], 2); d = D(jb,:);
                m.(['within1_' cfg.sims{j,1}]) = mean(max(abs(d), [], 2) <= 1);
                m.(['exact_' cfg.sims{j,1}])   = mean(all(d == 0, 2));
                m.(['within2_' cfg.sims{j,1}]) = mean(max(abs(d), [], 2) <= 2);
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        msg = sprintf('  %-10s n=%3d', m.name, m.nPts);
        for j = [1 4 5 7 9 11]
            fn = ['within1_' cfg.sims{j,1}];
            msg = [msg sprintf('  %s=%.2f', cfg.sims{j,1}, m.(fn))]; %#ok<AGROW>
        end
        fprintf('%s\n', msg);
    end
end

function C = selectSims(cfg)
    f = fullfile(cfg.outDir, 'selected.mat');
    if exist(f, 'file'), C = load(f); return; end
    T = loadRun(fullfile(cfg.outDir, 'peak'));
    if isempty(T), error('run ''peak'' first'); end
    T = T(T.nPts > 0, :);
    acc = zeros(size(cfg.sims,1),1);
    for j = 1:size(cfg.sims,1)
        acc(j) = sum(T.(['within1_' cfg.sims{j,1}]) .* T.nPts) / sum(T.nPts);   % pooled over points
    end
    fam = cfg.sims(:,5);
    icm = find(strcmp(fam,'cm')); [~, a] = max(acc(icm)); C.cm = cfg.sims{icm(a),1};
    inc = find(strcmp(fam,'ncc')); [~, b] = max(acc(inc)); C.ncc = cfg.sims{inc(b),1};
    C.acc = acc; C.names = cfg.sims(:,1);
    fprintf('Selected by localisation (rule 1): phase coherence = %s, NCC = %s\n', C.cm, C.ncc);
    save(f, '-struct', 'C');
end

function decideE11(cfg)
    C = selectSims(cfg);
    T = loadRun(fullfile(cfg.outDir, 'peak')); T = T(T.nPts > 0, :);
    accN = 100*sum(T.within1_ncc_h8 .* T.nPts) / sum(T.nPts);
    accC = 100*sum(T.(['within1_' C.cm]) .* T.nPts) / sum(T.nPts);
    fprintf('Rule 0 (validity): ncc_h8 within 1 px = %.1f %% -> ground truth %s\n', accN, ternary(accN > 30, 'ACCURATE ENOUGH', 'NOT accurate enough: no conclusion'));
    pW = signrank(T.(['within1_' C.cm]), T.within1_ncc_h8);
    fprintf('Rule 2 (localisation claim): %s %.1f %% vs ncc_h8 %.1f %%, Wilcoxon p = %.4f -> %s\n', C.cm, accC, accN, pW, ...
        ternary(accN > 30 && accC > accN && pW < 0.05, 'phase coherence localises BETTER than NCC', 'no claim'));
    F = loadRun(fullfile(cfg.outDir, 'fine_frozen'));
    M = loadRun(fullfile(cfg.outDir, ['fine_' C.cm]));
    if strcmp(C.ncc, 'ncc_h8'), N = F; else, N = loadRun(fullfile(cfg.outDir, ['fine_' C.ncc])); end
    sF = 100*mean(F.success); sM = 100*mean(M.success); sN = 100*mean(N.success);
    fprintf('SR3: frozen (ncc_h8) %.1f %% | %s %.1f %% | %s %.1f %%\n', sF, C.cm, sM, C.ncc, sN);
    adopt = sM >= sF + 3 && sM >= sN;
    if adopt, fprintf('DECISION (rule 3, method): phase-coherence fine alignment %s ADOPTED\n', C.cm);
    else,     fprintf('DECISION (rule 3, method): frozen method kept (NCC fine alignment)\n'); end
    save(fullfile(cfg.outDir, 'chosen.mat'), 'adopt', 'C', 'sF', 'sM', 'sN');
end

function summarizeE11(cfg)
    out = fullfile(cfg.outDir, 'Summary_E11.xlsx'); if exist(out,'file'), delete(out); end
    T = loadRun(fullfile(cfg.outDir, 'peak'));
    if ~isempty(T)
        T = T(T.nPts > 0, :); rows = {};
        for j = 1:size(cfg.sims,1)
            w1 = T.(['within1_' cfg.sims{j,1}]); ex = T.(['exact_' cfg.sims{j,1}]); w2 = T.(['within2_' cfg.sims{j,1}]);
            rows(end+1,:) = {cfg.sims{j,1}, 100*sum(w1.*T.nPts)/sum(T.nPts), 100*sum(w2.*T.nPts)/sum(T.nPts), ...
                100*sum(ex.*T.nPts)/sum(T.nPts), 100*median(w1)}; %#ok<AGROW>
        end
        Pk = cell2table(rows, 'VariableNames', {'Similarity','PctWithin1px','PctWithin2px','PctExact','MedianPairWithin1px'});
        w = 2*cfg.R+1; fprintf('Chance level: within 1 px %.1f %%, within 2 px %.1f %%, exact %.1f %%\n', 100*9/w^2, 100*25/w^2, 100/w^2);
        disp(Pk); writetable(Pk, out, 'Sheet', 'localisation');
        b = T.within1_cmpc_h8; o = {'ncc_h8','ncc_h16','gamma_h8','pc_h8','swcmpc_h16','cmpc_h16'};
        for j = 1:numel(o)
            fprintf('  per-pair Wilcoxon cmpc_h8 vs %s: p = %.4f\n', o{j}, signrank(b, T.(['within1_' o{j}])));
        end
    end
    D = dir(fullfile(cfg.outDir, 'fine_*')); D = D([D.isdir]); rows = {};
    F = loadRun(fullfile(cfg.outDir, 'fine_frozen'));
    for k = 1:numel(D)
        R = loadRun(fullfile(D(k).folder, D(k).name)); if isempty(R), continue; end
        p = NaN;
        if ~isempty(F) && ~strcmp(D(k).name, 'fine_frozen')
            [~, ia, ib] = intersect(R.name, F.name); p = mcnemarExact(R.success(ia) > 0, F.success(ib) > 0);
        end
        rows(end+1,:) = {D(k).name, height(R), 100*mean(R.success), 100*mean(R.success5), mean(R.RMSE(R.success==1)), p}; %#ok<AGROW>
    end
    if ~isempty(rows)
        Fi = cell2table(rows, 'VariableNames', {'Run','N','SR3','SR5','RMSE_success','p_vs_frozen'});
        disp(Fi); writetable(Fi, out, 'Sheet', 'fine_alignment');
    end
    fprintf('Saved %s\n', out);
end

%% ---------------- shared evaluation --------------------------------------
function runSet(S, tag, fcn, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od,'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(S));
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('NCM',0,'RMSE',NaN,'success',0,'success5',0,'time',NaN);
        try
            [Is, Io, Hgt] = loadPair(S(k), true);
            rng(cfg.seed + k, 'twister');
            t0 = tic; r = fcn(Is, Io, prm); m.time = toc(t0);
            if isfield(r,'matchedPts1') && ~isempty(r.matchedPts1)
                m.NCM = nnz(sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2)) < cfg.corrThresh);
            end
            if ~isempty(r.tform) && r.success
                [gx, gy] = meshgrid(linspace(1,size(Io,2),cfg.nGrid), linspace(1,size(Io,1),cfg.nGrid));
                Q = [gx(:) gy(:)];
                m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
                m.success = m.RMSE < cfg.srThresh; m.success5 = m.RMSE < 5;
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        m.dataset = S(k).dataset; m.name = S(k).name;
        save(f, '-struct', 'm');
        fprintf('  %-10s NCM=%4d RMSE=%7.2f SR=%d t=%.1fs\n', m.name, m.NCM, m.RMSE, m.success, m.time);
    end
end

function [Is, Io, Hgt] = loadPair(p, warpIt)
    Is = imread(p.sar); Io = imread(p.opt); Hgt = eye(3);
    [h, w, ~] = size(Is);
    if ~isequal(size(Io,1:2), [h w]), Io = imresize(Io, [h w]); end
    if ~warpIt, return; end
    C  = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1];
    Ac = C * p.A / C;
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

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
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

function F = listImgs(p)
    F = [dir(fullfile(p,'*.png')); dir(fullfile(p,'*.jpg')); dir(fullfile(p,'*.tif')); dir(fullfile(p,'*.bmp'))];
    [~, o] = sort(lower({F.name})); F = F(o);
end
