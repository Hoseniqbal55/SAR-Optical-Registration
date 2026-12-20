%% E3_revision_experiments.m  -  New experiments for the second MTAP revision
% =========================================================================
% Put this file in G:\Revision_Experiments and run it from there.
% It uses the same functions (functions_E), baseline wrappers (baselines),
% pair lists and ground-truth protocol as Evaluate_GT / E1 / E2.
% Nothing in the existing result folders is changed: all output goes to
% ...\Datasets\GT_Evaluation_E3.
%
% MODES (set cfg.mode below; several can be listed and run in order)
%   'reliability' : (Reviewer 5, issues 2/3/6/7) On the 120 TEST pairs, runs the
%                   FINAL method once per pair and asks: do correct putative
%                   matches have a higher reliability score than wrong ones?
%                   Compares, on the SAME matches, the stability-weighted
%                   coherence (gamma, Eq. 1) with standard phase congruency
%                   (Kovesi) and a random score. Measure: AUC (0.5 = no
%                   information). ~1.5 h.
%   'pc_test'     : (issue 6) FINAL method (Harris) with gamma vs with Kovesi
%                   phase congruency as the reliability map, 120 test pairs. ~1 h
%                   (FULL itself is re-run so both use identical code).
%   'large'       : (Reviewer 5 Comment 7 / professor comment 18) a NEW, larger
%                   ground-truth test set (cfg.nLarge pairs per dataset, disjoint
%                   from all earlier pairs). Runs the methods in cfg.largeMethods.
%                   PC-SGM ~35 s/pair, all conventional baselines ~70 s/pair.
%   'export'      : writes the warped 'large' pairs as PNG + list.csv for the
%                   deep-learning baselines (run_dl_matchers.py on Colab).
%   'summary'     : writes GT_Evaluation_E3\Summary_E3.xlsx with mean metrics,
%                   paired tests (Wilcoxon for NCM, exact McNemar for success)
%                   and the reliability AUCs.
% Every pair result is saved immediately; re-running skips finished pairs, so the
% script can be stopped and restarted at any time.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
addpath(fullfile(pwd, 'baselines'));

baselineDirs = struct( ...
  'RIFT',    'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main', ...
  'RIFT2',   'G:\Comparisons_Pilot_Test\Datasets\All codes\8. RIFT2\RIFT2-multimodal-matching-rotation-master', ...
  'OSSIFT',  'G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main', ...
  'MSHLMO',  'G:\Comparisons_Pilot_Test\Datasets\All codes\4.MS-HLMO\MS-HLMO_registration-v1.0-main\MS-HLMO_registration-v1.0', ...
  'HOPC',    'G:\Comparisons_Pilot_Test\Datasets\All codes\10. HOPC\HOPC-main');

%% ------------------------------ CONFIG ----------------------------------
cfg.baseDir   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir    = fullfile(cfg.baseDir, 'GT_Evaluation_E3');
cfg.pairList1 = fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat');        % 30 val + 120 test
cfg.pairList2 = fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat');  % 100 second-validation pairs
cfg.datasets  = {'3.sar2opt', '4.SEN1-2', '5.WHU-SEN-City', '7.GF3', '8.Radarsat'};
cfg.layout = containers.Map( ...
    {'3.sar2opt', '4.SEN1-2', '5.WHU-SEN-City', '7.GF3', '8.Radarsat'}, ...
    {{'testA','testB'}, {'test\sar','test\opt'}, {'test\sar','test\opt'}, {'sar','opt'}, {'sar','opt'}});

cfg.mode = {'reliability', 'pc_test', 'summary'};    % first night; then {'large','export','summary'}

cfg.seed      = 2026;          % identical random streams as Evaluate_GT (rng(seed + k))
cfg.nLarge    = 100;           % NEW test pairs per dataset (5 x 100 = 500); lower if time is short
cfg.seedLarge = 2028;          % different seed -> different pairs and transforms
cfg.rotDeg = 10; cfg.scale = [0.90 1.10]; cfg.shear = 0.05; cfg.transPx = 20;   % same GT transforms as before
cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;

% FINAL configuration of the revised manuscript (Harris keypoints)
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true);

% Variants of the final method compared under identical conditions
cfg.variants = {
  'FULL',   struct();                                   % gamma (Eq. 1) as reliability map
  'PC',     struct('coherenceMode','kovesi');           % standard phase congruency instead of gamma
  'D2',     struct('useStabilityWeights',false)};       % uniform reliability weights

% Methods for the 'large' test set (names must match the wrappers in 'baselines')
cfg.largeMethods = {'PC-SGM','PC','D2','RIFT','RIFT2','OS-SIFT','MS-HLMO','HOPC'};
cfg.useDL = false;   % set true after copying the dl_matches folder (from Colab) into cfg.outDir

%% ------------------------------ RUN -------------------------------------
if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
S1 = load(cfg.pairList1); P1 = S1.P;
T120 = P1(strcmp({P1.split}, 'test'));
fprintf('Test pairs: %d\n', numel(T120));

modes = cellstr(cfg.mode);
for mi = 1:numel(modes)
  switch modes{mi}
    case 'reliability'
      setMethodPath('PC-SGM', baselineDirs);
      reliabilityRun(T120, 'rel_test', cfg);

    case 'pc_test'
      setMethodPath('PC-SGM', baselineDirs);
      for v = 1:size(cfg.variants,1)
          prm = mergeStruct(cfg.full, cfg.variants{v,2});
          runSet(T120, ['test_' cfg.variants{v,1}], @(Is,Io,p) phaseCoherenceRegistration(Is,Io,p), prm, cfg);
      end

    case 'large'
      PL = buildLargeList(cfg);
      fprintf('Large test set: %d pairs\n', numel(PL));
      for k = 1:numel(cfg.largeMethods)
          name = cfg.largeMethods{k};
          [fcn, prm] = methodFor(name, cfg);
          setMethodPath(name, baselineDirs);
          runSet(PL, ['large_' name], fcn, prm, cfg);
      end
      if cfg.useDL
          for dl = {'LoFTR','XoFTR','ReDFeat','MINIMA-RoMa'}
              prm = struct('method',dl{1},'dir',fullfile(cfg.outDir,'dl_matches'));
              runSet(PL, ['large_' dl{1}], @runFromCSV, prm, cfg);
          end
      end

    case 'export'
      PL = buildLargeList(cfg);
      ed = fullfile(cfg.outDir, 'export'); if ~exist(ed,'dir'), mkdir(ed); end
      fid = fopen(fullfile(ed, 'list.csv'), 'w'); fprintf(fid, 'id,sar,opt\n');
      for k = 1:numel(PL)
          [Is, Io] = loadPair(PL(k), true);
          id = sprintf('%s__%s', PL(k).dataset, PL(k).name);
          imwrite(Is, fullfile(ed, [id '_sar.png'])); imwrite(Io, fullfile(ed, [id '_opt.png']));
          fprintf(fid, '%s,%s,%s\n', id, [id '_sar.png'], [id '_opt.png']);
      end
      fclose(fid);
      fprintf('Exported %d pairs to %s -> zip and run run_dl_matchers.py on Colab\n', numel(PL), ed);

    case 'summary'
      summarizeE3(cfg);
  end
end

%% ========================================================================
%% LOCAL FUNCTIONS
%% ========================================================================
function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function [fcn, prm] = methodFor(name, cfg)
    reg = @(Is,Io,p) phaseCoherenceRegistration(Is,Io,p);
    switch name
        case 'PC-SGM', fcn = reg; prm = cfg.full;
        case 'PC',     fcn = reg; prm = mergeStruct(cfg.full, struct('coherenceMode','kovesi'));
        case 'D2',     fcn = reg; prm = mergeStruct(cfg.full, struct('useStabilityWeights',false));
        case 'D7',     fcn = reg; prm = mergeStruct(cfg.full, struct('useReanchor',false));
        case 'RIFT',   fcn = @runRIFTWrapper;   prm = struct();
        case 'RIFT2',  fcn = @runRIFT2Wrapper;  prm = struct();
        case 'OS-SIFT',fcn = @runOSSIFTWrapper; prm = struct();
        case 'MS-HLMO',fcn = @runMSHLMOWrapper; prm = struct();
        case 'HOPC',   fcn = @runHOPCWrapper;   prm = struct();
        otherwise, error('Unknown method %s', name);
    end
end

%% ---------------- reliability analysis (same matches, three scores) -----
function reliabilityRun(S, tag, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od,'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(S));
    prm = cfg.full; prm.returnCandidates = true;
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset',S(k).dataset,'name',S(k).name,'nPut',0,'nCorrect',0, ...
                   'aucGamma',NaN,'aucPC',NaN,'aucRand',NaN, ...
                   'meanGammaCorrect',NaN,'meanGammaWrong',NaN,'meanPCCorrect',NaN,'meanPCWrong',NaN, ...
                   'success',0);
        try
            [Is, Io, Hgt] = loadPair(S(k), true);
            rng(cfg.seed + k, 'twister');                                   % identical to Evaluate_GT
            r = phaseCoherenceRegistration(Is, Io, prm);
            g = gtMetrics(r, Hgt, size(Io(:,:,1)), cfg); m.success = g.success;
            if ~isempty(r.putativePts1)
                p1 = r.putativePts1; p2 = r.putativePts2;
                err = sqrt(sum((applyH(Hgt, p1) - p2).^2, 2));
                y = err < cfg.corrThresh;                                   % correct under ground truth
                % score 1: stability-weighted coherence (the maps used by the method)
                sG = (sampleMap(r.PC_sar, p1) + sampleMap(r.PC_opt, p2)) / 2;
                % score 2: standard phase congruency (Kovesi) on the SAME images and filters
                [pcS, pcO] = kovesiMaps(Is, Io, prm);
                sP = (sampleMap(pcS, p1) + sampleMap(pcO, p2)) / 2;
                % score 3: random (chance level)
                sR = rand(size(y));
                m.nPut = numel(y); m.nCorrect = nnz(y);
                m.aucGamma = aucScore(sG, y); m.aucPC = aucScore(sP, y); m.aucRand = aucScore(sR, y);
                m.meanGammaCorrect = mean(sG(y)); m.meanGammaWrong = mean(sG(~y));
                m.meanPCCorrect = mean(sP(y));    m.meanPCWrong = mean(sP(~y));
                m.scoresGamma = sG; m.scoresPC = sP; m.labels = y;          % kept for pooled analysis
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %-16s %-20s put=%4d correct=%3d  AUC gamma=%.3f  PC=%.3f\n', ...
            m.dataset, m.name, m.nPut, m.nCorrect, m.aucGamma, m.aucPC);
    end
end

function [pcS, pcO] = kovesiMaps(Is, Io, p)
    % same preprocessing as phaseCoherenceRegistration (grayscale + CLAHE 0.02)
    a = prep(Is); b = prep(Io);
    pcS = computePhaseCongruency(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf);
    pcO = computePhaseCongruency(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf);
    pcS = pcS / (max(pcS(:)) + 1e-10); pcO = pcO / (max(pcO(:)) + 1e-10);
end

function I = prep(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    I = im2double(I);
    try, I = adapthisteq(I, 'ClipLimit', 0.02); catch, end
end

function v = sampleMap(M, p)
    x = min(max(round(p(:,1)),1), size(M,2)); y = min(max(round(p(:,2)),1), size(M,1));
    v = M(sub2ind(size(M), y, x));
end

function a = aucScore(s, y)
    % area under the ROC curve via the Mann-Whitney statistic (ties counted half)
    y = logical(y(:)); s = s(:); np = nnz(y); nn = nnz(~y);
    if np == 0 || nn == 0, a = NaN; return; end
    r = tiedrank(s);
    a = (sum(r(y)) - np*(np+1)/2) / (np*nn);
end

%% ---------------- larger test set ---------------------------------------
function P = buildLargeList(cfg)
    f = fullfile(cfg.outDir, 'PairList_large.mat');
    if exist(f, 'file'), S = load(f); P = S.P; return; end
    S1 = load(cfg.pairList1); S2 = load(cfg.pairList2); Pold = [S1.P(:); S2.P(:)];
    rng(cfg.seedLarge, 'twister');
    P = struct('dataset',{},'name',{},'sar',{},'opt',{},'split',{},'A',{});
    for d = 1:numel(cfg.datasets)
        dp = fullfile(cfg.baseDir, cfg.datasets{d});
        L = cfg.layout(cfg.datasets{d}); sd = fullfile(dp, L{1}); od = fullfile(dp, L{2});
        if ~exist(sd,'dir') || ~exist(od,'dir')
            sd = firstDir(dp, {'sar','SAR'}); od = firstDir(dp, {'opt','optical','OPT'});
        end
        sf = listImgs(sd); of = listImgs(od);
        sn = relStems(sf, sd); on = relStems(of, od);
        [common, is, io] = intersect(sn, on, 'stable');
        if numel(common) < min(numel(sf), numel(of)) / 2
            ks = numKey(sf); ko = numKey(of);
            [~, is, io] = intersect(ks, ko, 'stable'); common = sn(is);
        end
        used = {Pold(strcmp({Pold.dataset}, cfg.datasets{d})).name};
        cand = find(~ismember(common, used));                  % disjoint from all 250 earlier pairs
        pick = cand(randperm(numel(cand), min(cfg.nLarge, numel(cand))));
        fprintf('  %-16s %5d candidate pairs, %d drawn\n', cfg.datasets{d}, numel(cand), numel(pick));
        for j = 1:numel(pick)
            q = pick(j); k = numel(P) + 1;
            P(k).dataset = cfg.datasets{d}; P(k).name = common{q};
            P(k).sar = fullfile(sf(is(q)).folder, sf(is(q)).name);
            P(k).opt = fullfile(of(io(q)).folder, of(io(q)).name);
            P(k).split = 'large'; P(k).A = randomAffine(cfg);
        end
    end
    save(f, 'P');
    writetable(struct2table(rmfield(P, 'A')), fullfile(cfg.outDir, 'PairList_large.csv'));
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
            [Is, Io, Hgt] = loadPair(S(k), true);
            prm.pairId = sprintf('%s__%s', S(k).dataset, S(k).name);
            rng(cfg.seed + k, 'twister');
            t0 = tic; r = fcn(Is, Io, prm); tt = toc(t0);
            if isfield(r, 'time') && ~isempty(r.time), tt = r.time; end
            m = gtMetrics(r, Hgt, size(Io(:,:,1)), cfg); m.time = tt;
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        m.dataset = S(k).dataset; m.name = S(k).name;
        save(f, '-struct', 'm');
        fprintf('  %-16s %-20s NCM=%4d RMSE=%6.2f SR=%d t=%.1fs\n', m.dataset, m.name, m.NCM, m.RMSE, m.success, m.time);
    end
end

function [Is, Io, Hgt] = loadPair(p, warpIt)
    Is = imread(p.sar); Io = imread(p.opt); Hgt = eye(3);
    if ~warpIt, return; end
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

function A = randomAffine(cfg)
    r = deg2rad((2*rand-1) * cfg.rotDeg); s = cfg.scale(1) + rand * diff(cfg.scale);
    sh = (2*rand-1) * cfg.shear; t = (2*rand(2,1)-1) * cfg.transPx;
    A = [s*cos(r), -s*sin(r) + sh, t(1); s*sin(r), s*cos(r), t(2); 0 0 1];
end

%% ---------------- summary ------------------------------------------------
function summarizeE3(cfg)
    out = fullfile(cfg.outDir, 'Summary_E3.xlsx'); if exist(out,'file'), delete(out); end
    D = dir(cfg.outDir); D = D([D.isdir] & ~startsWith({D.name}, '.') & ~strcmp({D.name},'export') & ~strcmp({D.name},'dl_matches'));
    % 1) registration runs
    rows = {};
    for k = 1:numel(D)
        if startsWith(D(k).name, 'rel_'), continue; end
        T = loadRun(fullfile(cfg.outDir, D(k).name)); if isempty(T), continue; end
        ref = refRun(cfg, D(k).name);
        pN = NaN; pS = NaN;
        if ~isempty(ref) && ~strcmp(ref, D(k).name)
            R = loadRun(fullfile(cfg.outDir, ref));
            [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(R.dataset,'/',R.name));
            if numel(ia) > 5
                pN = signrank(T.NCM(ia), R.NCM(ib));
                pS = mcnemarExact(T.success(ia) > 0, R.success(ib) > 0);
            end
        end
        rm = T.RMSE(T.success == 1);
        rows(end+1,:) = {D(k).name, height(T), mean(T.NCM), std(T.NCM), mean(rm), ...
            100*mean(T.success), 100*mean(T.success5), mean(T.CMR), mean(T.time,'omitnan'), ref, pN, pS}; %#ok<AGROW>
    end
    S = cell2table(rows, 'VariableNames', {'Run','N','NCM_mean','NCM_std','RMSE_success','SR3','SR5','CMR','Time','ComparedTo','p_NCM_Wilcoxon','p_SR_McNemar'});
    disp(S); writetable(S, out, 'Sheet', 'registration');
    % 2) reliability analysis
    F = dir(fullfile(cfg.outDir, 'rel_test', '*.mat'));
    if ~isempty(F)
        C = cell(numel(F),1); yAll = []; gAll = []; pAll = [];
        for i = 1:numel(F)
            m = load(fullfile(F(i).folder, F(i).name));
            if isfield(m,'labels'), yAll = [yAll; m.labels(:)]; gAll = [gAll; m.scoresGamma(:)]; pAll = [pAll; m.scoresPC(:)]; end %#ok<AGROW>
            m = rmfield(m, intersect(fieldnames(m), {'labels','scoresGamma','scoresPC'}));
            C{i} = orderfields(m);
        end
        R = struct2table([C{:}]'); writetable(R, out, 'Sheet', 'reliability_per_pair');
        v = ~isnan(R.aucGamma) & ~isnan(R.aucPC);
        pPair = NaN; if nnz(v) > 5, pPair = signrank(R.aucGamma(v), R.aucPC(v)); end
        pG = NaN; pPC = NaN;
        if nnz(v) > 5, pG = signrank(R.aucGamma(v) - 0.5); pPC = signrank(R.aucPC(v) - 0.5); end
        Z = table(nnz(v), median(R.aucGamma(v)), median(R.aucPC(v)), median(R.aucRand(v),'omitnan'), ...
            aucScore(gAll, yAll), aucScore(pAll, yAll), pG, pPC, pPair, ...
            'VariableNames', {'PairsWithBothClasses','MedianAUC_gamma','MedianAUC_PC','MedianAUC_random', ...
            'PooledAUC_gamma','PooledAUC_PC','p_gamma_vs_chance','p_PC_vs_chance','p_gamma_vs_PC'});
        disp(Z); writetable(Z, out, 'Sheet', 'reliability_summary');
    end
    fprintf('Saved %s\n', out);
end

function ref = refRun(cfg, name)
    % every variant / baseline is compared with the proposed method on the same pairs
    if startsWith(name, 'test_'), ref = 'test_FULL';
    elseif startsWith(name, 'large_'), ref = 'large_PC-SGM';
    else, ref = ''; end
    if ~exist(fullfile(cfg.outDir, ref), 'dir'), ref = ''; end
end

function p = mcnemarExact(a, b)
    % exact two-sided McNemar test on paired success indicators
    n01 = nnz(~a & b); n10 = nnz(a & ~b); n = n01 + n10;
    if n == 0, p = 1; return; end
    p = min(1, 2 * binocdf(min(n01, n10), n, 0.5));
end

function T = loadRun(folder)
    F = dir(fullfile(folder, '*.mat')); T = table();
    if isempty(F), return; end
    C = cell(numel(F), 1);
    for i = 1:numel(F)
        m = load(fullfile(F(i).folder, F(i).name));
        if ~isfield(m, 'success5'), m.success5 = double(~isnan(m.RMSE) && m.RMSE < 5); end
        C{i} = orderfields(m);
    end
    T = struct2table([C{:}]');
end

%% ---------------- helpers copied from Evaluate_GT -----------------------
function setMethodPath(name, D)
    f = fieldnames(D);
    for i = 1:numel(f)
        if exist(D.(f{i}), 'dir'), rmpath(genpath(D.(f{i}))); end
    end
    key = strrep(name, '-', '');
    if isfield(D, key), addpath(genpath(D.(key))); end
    addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
end

function d = firstDir(base, names)
    d = '';
    for i = 1:numel(names)
        if exist(fullfile(base, names{i}), 'dir'), d = fullfile(base, names{i}); return; end
    end
end

function F = listImgs(p)
    F = [dir(fullfile(p,'**','*.png')); dir(fullfile(p,'**','*.jpg')); ...
         dir(fullfile(p,'**','*.tif')); dir(fullfile(p,'**','*.bmp'))];
    k = strcat({F.folder}, filesep, {F.name}); [~, o] = sort(lower(k)); F = F(o);
end

function k = numKey(F)
    k = cell(1, numel(F));
    for i = 1:numel(F)
        t = regexp(F(i).name, '(\d+)(?!.*\d)', 'tokens', 'once');
        if isempty(t), k{i} = ['#' F(i).name]; else, k{i} = t{1}; end
    end
end

function n = relStems(F, root)
    n = cell(1, numel(F));
    for i = 1:numel(F)
        rel = erase(F(i).folder, root); rel = strrep(strip(rel, 'left', filesep), filesep, '_');
        [~, b] = fileparts(F(i).name);
        if isempty(rel), n{i} = b; else, n{i} = [rel '_' b]; end
    end
end

function r = runFromCSV(~, ~, p)
    f = fullfile(p.dir, p.method, [p.pairId '.csv']);
    r = struct('putativePts1',[],'putativePts2',[],'matchedPts1',[],'matchedPts2',[], ...
               'tform',[],'success',false,'kp1',[],'kp2',[],'time',[]);
    if ~exist(f, 'file'), warning('missing %s', f); return; end
    M = readmatrix(f);
    tf = fullfile(p.dir, p.method, [p.pairId '_time.txt']);
    if exist(tf, 'file'), r.time = str2double(fileread(tf)); end
    if size(M,1) < 4, return; end
    r = commonRansac(M(:,1:2), M(:,3:4), r);
end
