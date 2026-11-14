%% Evaluate_GT.m  --  Ground-truth evaluation for PC-SGM (MTAP revision)
% =========================================================================
% Replaces PhaseCoherence_Batch_V8.m and AblationStudy_Chapter3.m for the paper.
%   * Known synthetic affine transform per pair  -> ground truth H_gt
%   * Validation / test split (parameters chosen on validation ONLY)
%   * GT metrics: NCM (correct under H_gt), CMR, checkpoint RMSE, success rate,
%     true repeatability, run time.  Mean +- std.  Paired Wilcoxon for ablation.
%   * NO Algorithm 2 (its RMSE is computed on moved points and is not accuracy)
%   * Resumable: every pair result is saved; re-running skips finished pairs.
%
% Run the modes in this order:
%   1) cfg.mode = 'check'        -> verifies the original pairs are pre-aligned
%   2) cfg.mode = 'sensitivity'  -> parameter sweeps on the VALIDATION split
%   3) set the chosen values in cfg.full, then cfg.mode = 'main' (all methods)
%   4) cfg.mode = 'ablation'     -> all variants on the TEST split
%   5) cfg.mode = 'summary'      -> tables (xlsx) for the paper
% Needs: Image Processing Toolbox, Statistics Toolbox (signrank), R2022b+.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');   % undo legacy rand('state',...) mode that some baseline code switches on
% restoredefaultpath: start from MATLAB's own path. The OS-SIFT folder contains its
% own det.m and cummax.m, which override MATLAB's built-ins if left on the path.
cd(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(pwd, 'functions'));      % copies of your functions + the two patched files
addpath(fullfile(pwd, 'baselines'));        % wrappers + commonRansac.m
% Official code of the baselines. Several of them contain functions with the
% same names (phasecong3, lowpassfilter, FSC, ...). To avoid that one method
% silently uses another method's function, ONLY the folder of the method that
% is currently running is on the MATLAB path (see setMethodPath below).
baselineDirs = struct( ...
  'RIFT',    'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main', ...
  'RIFT2',   'G:\Comparisons_Pilot_Test\Datasets\All codes\8. RIFT2\RIFT2-multimodal-matching-rotation-master', ...
  'OSSIFT',  'G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main', ...
  'MSHLMO',  'G:\Comparisons_Pilot_Test\Datasets\All codes\4.MS-HLMO\MS-HLMO_registration-v1.0-main\MS-HLMO_registration-v1.0', ...
  'HOPC',    'G:\Comparisons_Pilot_Test\Datasets\All codes\10. HOPC\HOPC-main');

%% ------------------------------ CONFIG ----------------------------------
cfg.baseDir  = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir   = fullfile(cfg.baseDir, 'GT_Evaluation_E1');     % NEW results folder for experiment E1
cfg.pairList2 = fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat');   % the existing 100 pairs (read only)
cfg.pairList1 = fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat');   % pairs to EXCLUDE (val + test)
cfg.nPerDataset2 = 20;          % NEW validation pairs per dataset (5 x 20 = 100)
cfg.seed2 = 2027;               % different seed -> different pairs and transforms
cfg.datasets = {'3.sar2opt', '4.SEN1-2', '5.WHU-SEN-City', '7.GF3', '8.Radarsat'};
% Folder layout of the FULL datasets (same as your dataset.py). The script tries
% these first, then falls back to <dataset>\sar and <dataset>\opt.
% GF3 / Radarsat scene sub-folders (plain, rural, ...) are searched recursively.
cfg.layout = containers.Map( ...
    {'3.sar2opt', '4.SEN1-2', '5.WHU-SEN-City', '7.GF3', '8.Radarsat'}, ...
    {{'testA','testB'}, {'test\sar','test\opt'}, {'test\sar','test\opt'}, {'sar','opt'}, {'sar','opt'}});
cfg.mode     = {'sensitivity', 'summary'};   % second validation set only   % one mode, or a list run in order          % 'check' | 'sensitivity' | 'main' | 'ablation' | 'export' | 'summary'

cfg.nPerDataset = 30;            % pairs drawn per dataset (increase if time allows)
cfg.nVal        = 6;             % of these, validation pairs (rest = test)
cfg.seed        = 2026;          % fixed seed -> same pairs and transforms for every method

% Synthetic ground-truth transform (affine, about the image centre)
cfg.rotDeg  = 10;                % rotation in [-rotDeg, rotDeg]
cfg.scale   = [0.90 1.10];       % isotropic scale range
cfg.shear   = 0.05;              % shear in [-shear, shear]
cfg.transPx = 20;                % translation in [-transPx, transPx] px

cfg.corrThresh = 3;              % a match is correct if its GT error < 3 px
cfg.srThresh   = 3;              % a pair is a success if checkpoint RMSE < 3 px
cfg.nGrid      = 10;             % 10 x 10 = 100 checkpoints

% PC-SGM configuration (FULL). Edit after the sensitivity step.
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false, ...
    'expandRadius',2);   % chosen on the 30 validation pairs (round 3); all else = original defaults

% Methods for 'main'. Add baselines with a wrapper that returns the same fields
% (see runBaselineTemplate at the bottom of this file).
cfg.methods = { 'PC-SGM', @(Is,Io,p) phaseCoherenceRegistration(Is,Io,p), cfg.full };
% Conventional baselines (files in the 'baselines' folder; add each method's
% official code folder to the path first, see the header of each wrapper).
cfg.methods(end+1,:) = {'RIFT',    @runRIFTWrapper,   struct()};
cfg.methods(end+1,:) = {'RIFT2',   @runRIFT2Wrapper,  struct()};
cfg.methods(end+1,:) = {'OS-SIFT', @runOSSIFTWrapper, struct()};
cfg.methods(end+1,:) = {'MS-HLMO', @runMSHLMOWrapper, struct()};
cfg.methods(end+1,:) = {'HOPC',    @runHOPCWrapper,   struct()};
% Deep-learning baselines: matches computed with run_dl_matchers.py, read back here.
% Set to true after copying the dl_matches folder into cfg.outDir.
cfg.useDL = true;     % the four dl_matches folders are in GT_Evaluation
if cfg.useDL
    for dl = {'LoFTR','XoFTR','ReDFeat','MINIMA-RoMa'}
        cfg.methods(end+1,:) = {dl{1}, @runFromCSV, struct('method',dl{1},'dir',fullfile(cfg.outDir,'dl_matches'))};
    end
end
% Run only some methods (empty = all). Example for the RIFT2 session: {'RIFT2'}
% Methods to run now (finished pairs are skipped automatically). Re-run after the fix:
cfg.runOnly = {'PC-SGM'};   % baselines are finished

% Ablation variants (overrides of cfg.full). Names follow the revised Table 6.
cfg.ablation = {
  'FULL',   struct();
  'I1a',    struct('useStabilityWeights',false);                 % uniform weights
  'I1b',    struct('useHarris',true);                            % Harris corners
  'I1c',    struct('coherenceMode','kovesi');                    % Kovesi PC instead of gamma
  'I2a',    struct('useSpectralComponent',false);                % MIM only
  'I2b',    struct('useMIMComponent',false);                     % spectral only
  'I3a',    struct('useWeightedRefit',false);                    % unweighted refit
  'I3b',    struct('useConfidenceSampling',false);               % uniform RANSAC
  'I3c',    struct('useConfidenceSampling',false,'useWeightedRefit',false);
  'I4',     struct('useGuidedExpansion',false);                  % no guided expansion
  'I5',     struct('useReanchor',false);                         % no descriptor re-anchoring
  'I1bI2a', struct('useHarris',true,'useSpectralComponent',false)};

% Sensitivity sweeps (validation split only): {param, values}
% Round 1 (done, tag 'sens'): tauW, alpha, cornerThresh, specMaxNeighbors,
% specSpatialSigma, inlierThresh, T_init, numEigs -> results in sens_* folders.
% Round 2 (tag 'sens2'): the new coherence-guided refinement (Step 11, V17).
% Round 2 (refinement, Step 11) was tested and dropped (not reliable).
% Round 3 (tag 'sens3'): the matching / estimation stages, where the near-miss
% failures come from (rough RANSAC, guided expansion, final RANSAC budget).
% Round 3 (tag 'sens3', done): matching/estimation stages -> expandRadius = 2.
% Round 4 (tag 'sens4'): V18 descriptor re-anchoring of the final transform.
% Round 4 (tag 'sens4', done): re-anchoring on, gates 8-5-3, check on, similarity.
% Round 5 (tag 'sens5'): plain LS vs robust (MSAC) fit inside the gates.
% Second validation set (100 new pairs). Decision rule fixed IN ADVANCE:
% V19 (numStarts > 1) is adopted only if its success rate (< 3 px) is at least
% 5 percentage points higher than V18 (numStarts = 1) on these pairs.
% ---- Experiment E1 (coherence-based keypoint selection), on top of the FINAL method (Harris) ----
% Rule fixed IN ADVANCE: the better of cohFilterPct = 20 / 40 is adopted only if its success
% rate (< 3 px) is at least 5 percentage points above the final method on these 100 pairs
% (reference: v2_useHarris_1 = 21 %), i.e. SR3 >= 26 %.
cfg.sweepTag  = 'v2h';
cfg.sweepBase = struct('useHarris', true);            % applied to every run of this sweep
cfg.sweeps = {
  'cohFilterPct',     [0 20 40]};   % 0 = final method; must reproduce v2_useHarris_1 (21 % / 35 %) - reproducibility check
% Decision rule for useHarris (fixed in advance): adopted only if success (< 3 px)
% is at least 5 percentage points higher than V18 (v2_useReanchor_1).

%% ------------------------------ PAIRS -----------------------------------
if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
P = buildPairList2(cfg);                      % NEW pairs, disjoint from PairList.mat
fprintf('Pairs: %d validation, %d test\n', nnz(strcmp({P.split},'val')), nnz(strcmp({P.split},'test')));

modes = cellstr(cfg.mode);           % one mode, or several run one after another
for mi = 1:numel(modes)
  switch modes{mi}
      case 'check'
        % Run PC-SGM on 3 UNWARPED pairs per dataset. If the datasets are pre-aligned,
        % the estimated transform must be close to identity (checkpoint RMSE small).
        fprintf('\nAlignment check (estimated transform vs identity):\n');
        for d = 1:numel(cfg.datasets)
            idx = find(strcmp({P.dataset}, cfg.datasets{d}), 3);
            for k = idx
                [Is, Io] = loadPair(P(k), false);
                rng(cfg.seed + k, 'twister');                       % reproducible RANSAC
                r = phaseCoherenceRegistration(Is, Io, cfg.full);
                m = gtMetrics(r, eye(3), size(Io(:,:,1)), cfg);
                [~, sn_] = fileparts(P(k).sar); [~, on_] = fileparts(P(k).opt);
                fprintf('  %-16s SAR %-14s OPT %-14s RMSE vs identity = %6.2f px  (NCM=%d)\n', ...
                    P(k).dataset, sn_, on_, m.RMSE, m.NCM);
            end
        end
        fprintf(['\nIf most values are below ~2 px, the pairs are pre-aligned and the\n' ...
                 'synthetic ground truth is valid. If not, STOP and tell me.\n']);

      case 'sensitivity'
      setMethodPath('PC-SGM', baselineDirs);   % no baseline folder on the path
        V = P(strcmp({P.split}, 'val'));
        for s = 1:size(cfg.sweeps,1)
            name = cfg.sweeps{s,1};
            vals = cfg.sweeps{s,2}; if ~iscell(vals), vals = num2cell(vals); end
            for vi = 1:numel(vals)
                v = vals{vi};
                prm = cfg.full;
                if isfield(cfg,'sweepBase'), fb = fieldnames(cfg.sweepBase); for qq = 1:numel(fb), prm.(fb{qq}) = cfg.sweepBase.(fb{qq}); end, end
                prm.(name) = v;
                if strcmp(name,'alpha'), prm.beta = 1 - v; end
                if ischar(v), vs = v; else, vs = regexprep(num2str(v), '\s+', '-'); end
                tag = sprintf('%s_%s_%s', cfg.sweepTag, name, vs);
                runSet(V, tag, @(Is,Io,p) phaseCoherenceRegistration(Is,Io,p), prm, cfg);
            end
        end

      case 'main'
        T = P(strcmp({P.split}, 'test'));
        for k = 1:size(cfg.methods,1)
            if ~isempty(cfg.runOnly) && ~ismember(cfg.methods{k,1}, cfg.runOnly), continue; end
            setMethodPath(cfg.methods{k,1}, baselineDirs);
            runSet(T, ['main_' cfg.methods{k,1}], cfg.methods{k,2}, cfg.methods{k,3}, cfg);
        end

      case 'ablation'
      setMethodPath('PC-SGM', baselineDirs);   % no baseline folder on the path
        T = P(strcmp({P.split}, 'test'));
        for k = 1:size(cfg.ablation,1)
            prm = cfg.full; ov = cfg.ablation{k,2};
            for f = fieldnames(ov)', prm.(f{1}) = ov.(f{1}); end
            runSet(T, ['abl_' cfg.ablation{k,1}], @(Is,Io,p) phaseCoherenceRegistration(Is,Io,p), prm, cfg);
        end

      case 'export'
        % Writes the warped TEST pairs as PNG files + list.csv for run_dl_matchers.py
        ed = fullfile(cfg.outDir, 'export'); if ~exist(ed,'dir'), mkdir(ed); end
        T = P(strcmp({P.split}, 'test'));
        fid = fopen(fullfile(ed, 'list.csv'), 'w'); fprintf(fid, 'id,sar,opt\n');
        for k = 1:numel(T)
            [Is, Io] = loadPair(T(k), true);
            id = sprintf('%s__%s', T(k).dataset, T(k).name);
            imwrite(Is, fullfile(ed, [id '_sar.png']));
            imwrite(Io, fullfile(ed, [id '_opt.png']));
            fprintf(fid, '%s,%s,%s\n', id, [id '_sar.png'], [id '_opt.png']);
        end
        fclose(fid);
        fprintf('Exported %d pairs to %s  -> zip this folder and upload it to Colab\n', numel(T), ed);

      case 'summary'
        summarize(cfg);
    end
end

%% ========================================================================
%% LOCAL FUNCTIONS
%% ========================================================================
function P = buildPairList(cfg)
    f = fullfile(cfg.outDir, 'PairList.mat');
    if exist(f, 'file'), S = load(f); P = S.P; return; end
    rng(cfg.seed, 'twister');
    P = struct('dataset',{},'name',{},'sar',{},'opt',{},'split',{},'A',{});
    for d = 1:numel(cfg.datasets)
        dp = fullfile(cfg.baseDir, cfg.datasets{d});
        sd = ''; od = '';
        if isKey(cfg.layout, cfg.datasets{d})
            L = cfg.layout(cfg.datasets{d});
            if exist(fullfile(dp, L{1}), 'dir') && exist(fullfile(dp, L{2}), 'dir')
                sd = fullfile(dp, L{1}); od = fullfile(dp, L{2});
            end
        end
        if isempty(sd), sd = firstDir(dp, {'sar','SAR'}); od = firstDir(dp, {'opt','optical','OPT'}); end
        if isempty(sd) || isempty(od), warning('Missing folders in %s', dp); continue; end
        sf = listImgs(sd); of = listImgs(od);
        fprintf('  %-16s %5d SAR / %5d optical images found\n', cfg.datasets{d}, numel(sf), numel(of));
        sn = relStems(sf, sd); on = relStems(of, od);   % sub-folder + name, e.g. 'urban/pair1'
        % 1) match by identical name (sar2opt, SEN1-2, WHU-SEN-City)
        [common, is, io] = intersect(sn, on, 'stable');
        how = 'name';
        if numel(common) < min(numel(sf), numel(of)) / 2
            % 2) match by the file NUMBER, e.g. sar\sar_7956 <-> opt\water\opt_7956 (3MOS)
            ks = numKey(sf); ko = numKey(of);
            if numel(unique(ks)) < numel(ks) || numel(unique(ko)) < numel(ko)
                error('%s: file numbers are not unique, cannot pair safely. Tell me the file names.', cfg.datasets{d});
            end
            [~, is, io] = intersect(ks, ko, 'stable');
            common = sn(is); how = 'file number';
        end
        if numel(is) < min(numel(sf), numel(of)) / 2      % NEVER pair by order
            error('%s: could not pair SAR and optical files (%d matched). Tell me the file names.', ...
                  cfg.datasets{d}, numel(is));
        end
        fprintf('  %-16s %5d pairs matched by %s\n', cfg.datasets{d}, numel(is), how);
        n = numel(is); pick = randperm(n, min(cfg.nPerDataset, n));
        for j = 1:numel(pick)
            q = pick(j); k = numel(P) + 1;
            P(k).dataset = cfg.datasets{d};
            P(k).name    = common{q};
            P(k).sar     = fullfile(sf(is(q)).folder, sf(is(q)).name);
            P(k).opt     = fullfile(of(io(q)).folder, of(io(q)).name);
            P(k).split   = ternary(j <= cfg.nVal, 'val', 'test');
            P(k).A       = randomAffine(cfg);            % warp applied to the SAR image
        end
    end
    save(f, 'P');
    T = struct2table(rmfield(P, 'A')); writetable(T, fullfile(cfg.outDir, 'PairList.csv'));
end

function P = buildPairList2(cfg)
    f = fullfile(cfg.outDir, 'PairList2.mat');
    if exist(f, 'file'), S = load(f); P = S.P; return; end
    if isfield(cfg, 'pairList2') && exist(cfg.pairList2, 'file')    % reuse the existing 100 pairs (read only)
        S = load(cfg.pairList2); P = S.P; save(f, 'P'); return;
    end
    S1 = load(cfg.pairList1); P1 = S1.P;                % original 150 pairs (never reused)
    rng(cfg.seed2, 'twister');
    P = struct('dataset',{},'name',{},'sar',{},'opt',{},'split',{},'A',{});
    for d = 1:numel(cfg.datasets)
        dp = fullfile(cfg.baseDir, cfg.datasets{d});
        sd = ''; od = '';
        if isKey(cfg.layout, cfg.datasets{d})
            L = cfg.layout(cfg.datasets{d});
            if exist(fullfile(dp, L{1}), 'dir') && exist(fullfile(dp, L{2}), 'dir')
                sd = fullfile(dp, L{1}); od = fullfile(dp, L{2});
            end
        end
        if isempty(sd), sd = firstDir(dp, {'sar','SAR'}); od = firstDir(dp, {'opt','optical','OPT'}); end
        if isempty(sd) || isempty(od), warning('Missing folders in %s', dp); continue; end
        sf = listImgs(sd); of = listImgs(od);
        sn = relStems(sf, sd); on = relStems(of, od);
        [common, is, io] = intersect(sn, on, 'stable');
        if numel(common) < min(numel(sf), numel(of)) / 2
            ks = numKey(sf); ko = numKey(of);
            [~, is, io] = intersect(ks, ko, 'stable');
            common = sn(is);
        end
        used = {P1(strcmp({P1.dataset}, cfg.datasets{d})).name};
        cand = find(~ismember(common, used));             % exclude all 150 original pairs
        pick = cand(randperm(numel(cand), min(cfg.nPerDataset2, numel(cand))));
        fprintf('  %-16s %5d new validation pairs\n', cfg.datasets{d}, numel(pick));
        for j = 1:numel(pick)
            q = pick(j); k = numel(P) + 1;
            P(k).dataset = cfg.datasets{d};
            P(k).name    = common{q};
            P(k).sar     = fullfile(sf(is(q)).folder, sf(is(q)).name);
            P(k).opt     = fullfile(of(io(q)).folder, of(io(q)).name);
            P(k).split   = 'val';
            P(k).A       = randomAffine(cfg);
        end
    end
    save(f, 'P');
    T = struct2table(rmfield(P, 'A')); writetable(T, fullfile(cfg.outDir, 'PairList2.csv'));
end

function A = randomAffine(cfg)
    r  = deg2rad((2*rand-1) * cfg.rotDeg);
    s  = cfg.scale(1) + rand * diff(cfg.scale);
    sh = (2*rand-1) * cfg.shear;
    t  = (2*rand(2,1)-1) * cfg.transPx;
    A  = [s*cos(r), -s*sin(r) + sh, t(1);  s*sin(r), s*cos(r), t(2);  0 0 1];
end

function [Is, Io, Hgt] = loadPair(p, warpIt)
    Is = imread(p.sar); Io = imread(p.opt);
    Hgt = eye(3);
    if ~warpIt, return; end
    [h, w, ~] = size(Is);
    c  = [(w+1)/2; (h+1)/2];
    C  = [1 0 c(1); 0 1 c(2); 0 0 1];
    Ac = C * p.A / C;                                % affine about the image centre
    Is = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    if ~isequal(size(Is,1:2), size(Io,1:2))         % keep both images the same size
        Io = imresize(Io, [h w]);
    end
    Hgt = inv(Ac);                                   % warped-SAR coords -> optical coords
end

function runSet(S, tag, fcn, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od,'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(S));
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end          % resume
        m = struct('NCM',0,'CMR',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'Rep',0,'nPut',0,'nFinal',0,'time',NaN);
        try
            [Is, Io, Hgt] = loadPair(S(k), true);
            prm.pairId = sprintf('%s__%s', S(k).dataset, S(k).name);
            rng(cfg.seed + k, 'twister');                       % same random stream for every method -> reproducible
            t0 = tic; r = fcn(Is, Io, prm); tt = toc(t0);
            if isfield(r, 'time') && ~isempty(r.time), tt = r.time; end   % GPU time from CSV
            m = gtMetrics(r, Hgt, size(Io(:,:,1)), cfg); m.time = tt;
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        m.dataset = S(k).dataset; m.name = S(k).name;
        save(f, '-struct', 'm');
        fprintf('  %-16s %-20s NCM=%4d RMSE=%6.2f SR=%d CMR=%5.1f%% t=%.1fs\n', ...
            m.dataset, m.name, m.NCM, m.RMSE, m.success, m.CMR, m.time);
    end
end

function m = gtMetrics(r, Hgt, sz, cfg)
    m = struct('NCM',0,'CMR',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'Rep',0,'nPut',0,'nFinal',0,'time',NaN);
    if isfield(r,'matchedPts1') && ~isempty(r.matchedPts1)
        e = sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2));
        m.nFinal = size(r.matchedPts1,1);
        m.NCM = nnz(e < cfg.corrThresh);                 % correct under ground truth
        m.precision = 100 * m.NCM / m.nFinal;
    end
    if isfield(r,'putativePts1') && ~isempty(r.putativePts1)
        m.nPut = size(r.putativePts1,1);
        m.CMR  = 100 * m.NCM / m.nPut;                   % correct matches / putative matches
    end
    if isfield(r,'kp1') && ~isempty(r.kp1) && ~isempty(r.kp2)
        q  = applyH(Hgt, r.kp1);
        in = q(:,1)>=1 & q(:,1)<=sz(2) & q(:,2)>=1 & q(:,2)<=sz(1);
        if any(in)
            dmin = min(pdist2(q(in,:), r.kp2), [], 2);
            m.Rep = 100 * nnz(dmin < cfg.corrThresh) / min(nnz(in), size(r.kp2,1));
        end
    end
    ok = isfield(r,'tform') && ~isempty(r.tform) && isfield(r,'success') && r.success;
    if ok
        [gx, gy] = meshgrid(linspace(1,sz(2),cfg.nGrid), linspace(1,sz(1),cfg.nGrid));
        Q  = [gx(:) gy(:)];
        P1 = transformPointsForward(r.tform, Q);
        P2 = applyH(Hgt, Q);
        m.RMSE = sqrt(mean(sum((P1 - P2).^2, 2)));       % checkpoint error of the final transform
        m.success = m.RMSE < cfg.srThresh;
        m.success5 = m.RMSE < 5;
    end
end

function Y = applyH(H, X)
    Z = H * [X'; ones(1, size(X,1))];
    Y = (Z(1:2,:) ./ Z(3,:))';
end

function summarize(cfg)
    D = dir(cfg.outDir); D = D([D.isdir] & ~startsWith({D.name}, '.'));
    rows = {}; perDS = {};
    full = [];
    for k = 1:numel(D)
        F = dir(fullfile(cfg.outDir, D(k).name, '*.mat'));
        if isempty(F), continue; end
        T = loadRun(F);
        T = sortrows(T, {'dataset','name'});
        if strcmp(D(k).name, 'abl_FULL'), full = T; end
        dsMean = varfun(@mean, T, 'InputVariables', 'NCM', 'GroupingVariable', 'dataset');
        cv = 100 * std(dsMean.mean_NCM) / mean(dsMean.mean_NCM);
        rm = T.RMSE(T.success == 1);
        rows(end+1,:) = {D(k).name, height(T), mean(T.NCM), std(T.NCM), mean(rm), std(rm), ...
            100*mean(T.success), 100*mean(T.success5), mean(T.precision), mean(T.Rep), mean(T.time,'omitnan'), cv, NaN, NaN}; %#ok<AGROW>
        for d = 1:height(dsMean)
            sel = strcmp(T.dataset, dsMean.dataset{d});
            perDS(end+1,:) = {D(k).name, dsMean.dataset{d}, mean(T.NCM(sel)), std(T.NCM(sel)), ...
                mean(T.RMSE(sel & T.success==1)), 100*mean(T.success(sel)), 100*mean(T.success5(sel))}; %#ok<AGROW>
        end
    end
    S = cell2table(rows, 'VariableNames', {'Run','N','NCM_mean','NCM_std','RMSE_mean','RMSE_std', ...
        'SR','SR5','CMR','Rep','Time','CV','p_NCM','p_RMSE'});
    % paired Wilcoxon of every ablation variant against FULL (same pairs, same order)
    if ~isempty(full)
        for i = 1:height(S)
            if ~startsWith(S.Run{i}, 'abl_') || strcmp(S.Run{i}, 'abl_FULL'), continue; end
            F = dir(fullfile(cfg.outDir, S.Run{i}, '*.mat'));
            T = sortrows(loadRun(F), {'dataset','name'});
            if height(T) == height(full)
                S.p_NCM(i) = signrank(T.NCM, full.NCM);
                r1 = T.RMSE; r0 = full.RMSE; v = ~isnan(r1) & ~isnan(r0);
                if nnz(v) > 5, S.p_RMSE(i) = signrank(r1(v), r0(v)); end
            end
        end
    end
    disp(S);
    writetable(S, fullfile(cfg.outDir, 'Summary.xlsx'), 'Sheet', 'overall');
    writetable(cell2table(perDS, 'VariableNames', {'Run','Dataset','NCM_mean','NCM_std','RMSE_mean','SR','SR5'}), ...
        fullfile(cfg.outDir, 'Summary.xlsx'), 'Sheet', 'per_dataset');
    fprintf('Saved %s\n', fullfile(cfg.outDir, 'Summary.xlsx'));
end

function d = firstDir(base, names)
    d = '';
    for i = 1:numel(names)
        if exist(fullfile(base, names{i}), 'dir'), d = fullfile(base, names{i}); return; end
    end
end

function F = listImgs(p)
    % recursive, so scene sub-folders (GF3, Radarsat) are included
    F = [dir(fullfile(p,'**','*.png')); dir(fullfile(p,'**','*.jpg')); ...
         dir(fullfile(p,'**','*.tif')); dir(fullfile(p,'**','*.bmp'))];
    k = strcat({F.folder}, filesep, {F.name}); [~, o] = sort(lower(k)); F = F(o);
end

function T = loadRun(F)
    % load per-pair results; older files have no success5 -> derive it from RMSE
    C = cell(numel(F), 1);
    for i = 1:numel(F)
        m = load(fullfile(F(i).folder, F(i).name));
        if ~isfield(m, 'success5'), m.success5 = double(~isnan(m.RMSE) && m.RMSE < 5); end
        C{i} = orderfields(m);
    end
    T = struct2table([C{:}]');
end

function setMethodPath(name, D)
    % remove every baseline folder, then add only the one this method needs
    f = fieldnames(D);
    for i = 1:numel(f)
        if exist(D.(f{i}), 'dir'), rmpath(genpath(D.(f{i}))); end
    end
    key = strrep(name, '-', '');
    if isfield(D, key), addpath(genpath(D.(key))); end
    addpath(fullfile(pwd, 'functions'), fullfile(pwd, 'baselines'));   % keep ours on top
end

function k = numKey(F)
    % last group of digits in the file name ('sar_7956.jpg' -> '7956')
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

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end

%% ------------------------------------------------------------------------
%% Deep-learning baselines: read matches written by run_dl_matchers.py
%% ------------------------------------------------------------------------
function r = runFromCSV(~, ~, p)
    f = fullfile(p.dir, p.method, [p.pairId '.csv']);
    r = struct('putativePts1',[],'putativePts2',[],'matchedPts1',[],'matchedPts2',[], ...
               'tform',[],'success',false,'kp1',[],'kp2',[],'time',[]);
    if ~exist(f, 'file'), warning('missing %s', f); return; end
    M = readmatrix(f);                                % columns: x0 y0 x1 y1 conf (1-based pixels)
    tf = fullfile(p.dir, p.method, [p.pairId '_time.txt']);
    if exist(tf, 'file'), r.time = str2double(fileread(tf)); end
    if size(M,1) < 4, return; end
    r = commonRansac(M(:,1:2), M(:,3:4), r);
end

%% ------------------------------------------------------------------------
%% Template for baseline methods: return the SAME fields as PC-SGM
%% ------------------------------------------------------------------------
function r = runBaselineTemplate(Is, Io, p) %#ok<DEFNU>
    % 1) call the baseline's own code to get putative matches m1, m2 (N x 2, [x y])
    % 2) run the SAME robust estimator for every baseline, e.g.:
    %    [tf, inl] = estimateGeometricTransform2D(m1, m2, 'affine', 'MaxDistance', 3, 'MaxNumTrials', 2000);
    %    Example for RIFT (adapt names to your RIFT code):
    %      [des1, des2, kps1, kps2] = ...  RIFT descriptors of Is and Io
    %      idx = matchFeatures(des1, des2, 'MaxRatio', 1, 'MatchThreshold', 100);
    %      m1 = kps1(idx(:,1),1:2);  m2 = kps2(idx(:,2),1:2);
    %    Use the putative matches BEFORE the baseline's own outlier removal (FSC/RANSAC),
    %    so that all methods share the same estimator in commonRansac.
    error('Fill in the baseline call.');
    r = struct('kp1',[],'kp2',[]); %#ok<UNRCH>      % fill kp1/kp2 if available (repeatability)
    r = commonRansac(m1, m2, r);
end
