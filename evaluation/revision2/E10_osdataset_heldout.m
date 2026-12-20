%% E10_osdataset_heldout.m  -  revision round 2: final, held-out evaluation on OSdataset
% =========================================================================
% BEFORE RUNNING: phaseCoherenceRegistrationE11.m and fineSimilarity.m must be in
% G:\Revision_Experiments\functions_E (from E11). Put this script in G:\Revision_Experiments.
% Output: ...\Datasets\GT_Evaluation_E10 (nothing else is changed).
%
% The method is FROZEN (decided on validation data only, E5-E12):
%   Proposed = final method + guarded one-to-one rough RANSAC with 3 candidates per
%              keypoint (E8) + fine alignment by cross-modal phase coherence, 33 x 33
%              window, all scales (E12, rule 3: SEN1-2 SR3 45.3 -> 66.7 %, p = 2e-8).
% OSdataset (SOPatch, test split, 424 pairs, 512 x 512) was never used for any
% decision. Same protocol as before: random affine warp of the SAR image (rotation
% +-10 deg, scale 0.9-1.1, shear 0.05, translation +-20 px), 10 x 10 checkpoints,
% success if checkpoint RMSE < 3 px (also 5 px and curves 1..10 px).
% Nothing in this script is chosen from its own results.
%
% MODES (run in this order; every run is resumable - finished pairs are skipped)
%   'pairs'   : builds PairListOS.mat (424 pairs, seed 2028)                ~1 min
%   'export'  : warped pairs as PNG + list.csv for the deep-learning methods on
%               Colab (run_dl_matchers.py)                                  ~5 min
%   'align'   : Proposed and RIFT on 100 UNWARPED pairs: is OSdataset pre-aligned?
%   'main'    : all methods in cfg.methods on the 424 warped pairs   (long, 2 nights)
%   'cmpc'    : repeats the match-level test of E4 on 200 OSdataset pairs: how well do
%               cross-modal phase coherence, NCC, per-image coherence and phase
%               congruency separate correct from wrong putative matches (AUC)
%   'export120': the 120 test pairs of the paper (same warps as test120) as PNG
%               for the deep-learning methods on Colab (run_dl_E10.py --set t120)
%   'test120dl': scores the deep-learning matches of the 120 test pairs
%   'summary' : Summary_E10.xlsx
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

cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E10');
cfg.osSar   = 'G:\PHD STUDY\02.Datasets\Registration\SOPatch\Image\OSdataset\test\sar';
cfg.osOpt   = 'G:\PHD STUDY\02.Datasets\Registration\SOPatch\Image\OSdataset\test\opt';
cfg.mode    = {'test120dl','summary'};   % STEP 1: export the 120 test pairs; STEP 2 (after Colab): {'test120dl','summary'}
cfg.seed = 2028; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;
cfg.rotDeg = 10; cfg.scale = [0.90 1.10]; cfg.shear = 0.05; cfg.transPx = 20;   % as before
cfg.nAlign = 100; cfg.nCmpc = 200; cfg.half = 7;

cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false);
cfg.base   = struct('roughGuard',true,'roughTrials',20000,'topK',3);       % E8
cfg.frozen = mergeStruct(mergeStruct(cfg.full, cfg.base), struct('fineMode','cmpc','fineHalf',16));   % E12
reg = @(Is,Io,p) phaseCoherenceRegistrationE11(Is,Io,p);

% Methods, in the order they are run. Proposed first, then the baselines, then the
% ablation of the revision steps (all declared here, before any result is seen).
cfg.methods = {
  'Proposed',        reg,               cfg.frozen;
  'Proposed-v14',    reg,               cfg.full;                                         % submitted method
  'RIFT',            @runRIFTWrapper,   struct();
  'RIFT2',           @runRIFT2Wrapper,  struct();
  'OS-SIFT',         @runOSSIFTWrapper, struct();
  'MS-HLMO',         @runMSHLMOWrapper, struct();
  'HOPC',            @runHOPCWrapper,   struct();
  'Abl-noFine',      reg,               mergeStruct(cfg.full, cfg.base);                  % E8 only, no fine alignment
  'Abl-fineNCC',     reg,               mergeStruct(mergeStruct(cfg.full, cfg.base), struct('fineMode','ncc','fineHalf',8))};   % E9
cfg.useDL   = true;      % true after copying the Colab results (dl_matches folder) into cfg.outDir
if cfg.useDL
    for dl = {'LoFTR','XoFTR','ReDFeat','MINIMA-RoMa'}
        cfg.methods(end+1,:) = {dl{1}, @runFromCSV, struct('method',dl{1},'dir',fullfile(cfg.outDir,'dl_matches'))};
    end
end
cfg.runOnly = {'LoFTR','XoFTR','ReDFeat','MINIMA-RoMa'};

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
for mode = cellstr(cfg.mode)
  switch mode{1}
    case 'pairs'
      P = buildOSList(cfg); fprintf('OSdataset: %d test pairs\n', numel(P));
    case 'export'
      P = buildOSList(cfg);
      ed = fullfile(cfg.outDir, 'export'); if ~exist(ed,'dir'), mkdir(ed); end
      if ~exist(fullfile(ed, 'list.csv'), 'file')
          fid = fopen(fullfile(ed, 'list.csv'), 'w'); fprintf(fid, 'id,sar,opt\n');
          for k = 1:numel(P)
              [Is, Io] = loadPair(P(k), true);
              id = sprintf('%s__%s', P(k).dataset, P(k).name);
              imwrite(Is, fullfile(ed, [id '_sar.png'])); imwrite(Io, fullfile(ed, [id '_opt.png']));
              fprintf(fid, '%s,%s,%s\n', id, [id '_sar.png'], [id '_opt.png']);
          end
          fclose(fid);
      end
      fprintf('Export ready: %s -> zip and run run_dl_matchers.py on Colab\n', ed);
    case 'align'
      P = buildOSList(cfg); alignRun(P(1:min(cfg.nAlign, numel(P))), cfg, reg, baselineDirs);
    case 'main'
      P = buildOSList(cfg);
      for k = 1:size(cfg.methods,1)
          if ~isempty(cfg.runOnly) && ~ismember(cfg.methods{k,1}, cfg.runOnly), continue; end
          setMethodPath(cfg.methods{k,1}, baselineDirs);
          runSet(P, ['os_' cfg.methods{k,1}], cfg.methods{k,2}, cfg.methods{k,3}, cfg);
      end
    case 'test120'
      % the final method ONCE on the 120 test pairs of the paper (same pairs, warps and
      % seeds as E9: compare with GT_Evaluation_E9\test_off and the main_* baselines)
      setMethodPath('Proposed', baselineDirs);
      S1 = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat')); T120 = S1.P(strcmp({S1.P.split}, 'test'));
      c2 = cfg; c2.seed = 2026;
      runSet(T120, 'test120_Proposed', reg, cfg.frozen, c2);
    case 'export120'
      T120 = loadT120(cfg);
      ed = fullfile(cfg.outDir, 'export_T120'); if ~exist(ed,'dir'), mkdir(ed); end
      fid = fopen(fullfile(ed, 'list.csv'), 'w'); fprintf(fid, 'id,sar,opt\n');
      for k = 1:numel(T120)
          [Is, Io] = loadPair(T120(k), true);
          id = sprintf('%s__%s', T120(k).dataset, T120(k).name);
          imwrite(Is, fullfile(ed, [id '_sar.png'])); imwrite(Io, fullfile(ed, [id '_opt.png']));
          fprintf(fid, '%s,%s,%s\n', id, [id '_sar.png'], [id '_opt.png']);
      end
      fclose(fid);
      fprintf('Export ready: %s (%d pairs) -> zip as export_T120.zip for Colab\n', ed, numel(T120));
    case 'test120dl'
      T120 = loadT120(cfg); c2 = cfg; c2.seed = 2026;
      for dl = {'LoFTR','XoFTR','ReDFeat','MINIMA-RoMa'}
          runSet(T120, ['test120_' dl{1}], @runFromCSV, ...
              struct('method',dl{1},'dir',fullfile(cfg.outDir,'dl_matches_T120')), c2);
      end
    case 'cmpc'
      setMethodPath('Proposed', baselineDirs);
      P = buildOSList(cfg); cmpcRun(P(1:min(cfg.nCmpc, numel(P))), cfg);
    case 'summary'
      summarizeE10(cfg);
  end
end

%% ========================================================================
function T120 = loadT120(cfg)
    S1 = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'));
    T120 = S1.P(strcmp({S1.P.split}, 'test'));
end

function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function P = buildOSList(cfg)
    f = fullfile(cfg.outDir, 'PairListOS.mat');
    if exist(f, 'file'), S = load(f); P = S.P; return; end
    sf = listImgs(cfg.osSar); of = listImgs(cfg.osOpt);
    [~, sn] = cellfun(@fileparts, {sf.name}, 'UniformOutput', false);
    [~, on] = cellfun(@fileparts, {of.name}, 'UniformOutput', false);
    [common, is, io] = intersect(sn, on, 'stable');
    fprintf('OSdataset: %d SAR, %d optical, %d pairs matched by name\n', numel(sf), numel(of), numel(common));
    if numel(common) < 0.9 * min(numel(sf), numel(of)), error('SAR and optical names do not match. Tell me the file names.'); end
    rng(cfg.seed, 'twister');
    P = struct('dataset',{},'name',{},'sar',{},'opt',{},'split',{},'A',{});
    for q = 1:numel(common)
        P(q).dataset = 'OSdataset'; P(q).name = common{q};
        P(q).sar = fullfile(sf(is(q)).folder, sf(is(q)).name);
        P(q).opt = fullfile(of(io(q)).folder, of(io(q)).name);
        P(q).split = 'heldout'; P(q).A = randomAffine(cfg);
    end
    save(f, 'P');
    writetable(struct2table(rmfield(P, 'A')), fullfile(cfg.outDir, 'PairListOS.csv'));
end

function A = randomAffine(cfg)
    r  = deg2rad((2*rand-1) * cfg.rotDeg);
    s  = cfg.scale(1) + rand * diff(cfg.scale);
    sh = (2*rand-1) * cfg.shear;
    t  = (2*rand(2,1)-1) * cfg.transPx;
    A  = [s*cos(r), -s*sin(r) + sh, t(1);  s*sin(r), s*cos(r), t(2);  0 0 1];
end

%% ---------------- alignment check of OSdataset --------------------------
function alignRun(S, cfg, reg, D)
    for meth = {'Proposed', 'RIFT'}
        od = fullfile(cfg.outDir, ['align_' meth{1}]); if ~exist(od,'dir'), mkdir(od); end
        setMethodPath(meth{1}, D);
        fprintf('\n=== alignment check, %s, %d UNWARPED pairs ===\n', meth{1}, numel(S));
        for k = 1:numel(S)
            f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
            if exist(f, 'file'), continue; end
            m = struct('dataset',S(k).dataset,'name',S(k).name,'tx',NaN,'ty',NaN,'errIdentity',NaN,'nInl',0);
            try
                [Is, Io] = loadPair(S(k), false);
                if k <= 8 && strcmp(meth{1}, 'Proposed'), saveZoom(Is, Io, cfg, S(k).name); end
                rng(cfg.seed + k, 'twister');
                if strcmp(meth{1}, 'Proposed'), r = reg(Is, Io, cfg.frozen); else, r = runRIFTWrapper(Is, Io, struct()); end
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
            fprintf('  %-8s %-10s offset (%6.2f, %6.2f) px, error vs identity %7.2f\n', meth{1}, m.name, m.tx, m.ty, m.errIdentity);
        end
    end
end

function saveZoom(Is, Io, cfg, name)
    % checkerboard of the central 128 x 128 px, enlarged 4x, to see offsets of a few pixels
    vd = fullfile(cfg.outDir, 'overlays'); if ~exist(vd,'dir'), mkdir(vd); end
    a = prep(Is); b = prep(Io); [h, w] = size(a);
    r = round(h/2) + (-63:64); c = round(w/2) + (-63:64);
    a = imresize(a(r,c), 4, 'nearest'); b = imresize(b(r,c), 4, 'nearest');
    [X, Y] = meshgrid(1:size(a,2), 1:size(a,1)); m = mod(floor(X/64) + floor(Y/64), 2) == 0;
    C = b; C(m) = a(m);
    imwrite(C, fullfile(vd, sprintf('zoom_%s.png', name)));
end

%% ---------------- match-level test of the coherence measures (as E4) ----
function cmpcRun(S, cfg)
    od = fullfile(cfg.outDir, 'cmpc'); if ~exist(od,'dir'), mkdir(od); end
    prm = rmfield(cfg.full, 'computeCM'); prm.returnCandidates = true;
    fprintf('\n=== cross-modal phase coherence, match level (%d pairs) ===\n', numel(S));
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset',S(k).dataset,'name',S(k).name,'nPut',0,'nCorrect',0, ...
            'auc_cmpc',NaN,'auc_ncc',NaN,'auc_absNcc',NaN,'auc_gamma',NaN,'auc_pc',NaN);
        try
            [Is, Io, Hgt] = loadPair(S(k), true);
            rng(cfg.seed + k, 'twister');
            r = phaseCoherenceRegistration(Is, Io, prm);                % submitted method: same as E4
            if isempty(r.putativePts1), error('no putative matches'); end
            p1 = r.putativePts1; p2 = r.putativePts2;
            y  = sqrt(sum((applyH(Hgt, p1) - p2).^2, 2)) < cfg.corrThresh;
            a = prep(Is); b = prep(Io);
            [~,~,~,~,EOs] = computeStabilityPhaseCoherence(uint8(a*255), prm.nscale, prm.norient, prm.minWaveLength, prm.mult, prm.sigmaOnf, prm.tauW);
            [~,~,~,~,EOo] = computeStabilityPhaseCoherence(uint8(b*255), prm.nscale, prm.norient, prm.minWaveLength, prm.mult, prm.sigmaOnf, prm.tauW);
            rng(cfg.seed + k, 'twister'); L = eye(2);
            try
                tf0 = estgeotform2d(p1, p2, 'similarity', 'MaxDistance', 8, 'MaxNumTrials', 3000, 'Confidence', 99);
                A0 = tf0.A; L = A0(1:2,1:2);
            catch
            end
            [sc, ncc] = crossCoherence(EOs, EOo, a, b, p1, p2, L, cfg.half);
            sG = (sampleMap(r.PC_sar, p1) + sampleMap(r.PC_opt, p2)) / 2;
            [pcS, pcO] = kovesiMaps(a, b, prm);
            sP = (sampleMap(pcS, p1) + sampleMap(pcO, p2)) / 2;
            m.nPut = numel(y); m.nCorrect = nnz(y);
            m.auc_cmpc = aucScore(sc, y); m.auc_ncc = aucScore(ncc, y); m.auc_absNcc = aucScore(abs(ncc), y);
            m.auc_gamma = aucScore(sG, y); m.auc_pc = aucScore(sP, y);
            m.labels = y; m.s_cmpc = sc; m.s_ncc = ncc; m.s_gamma = sG; m.s_pc = sP;
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %-10s put=%4d ok=%3d  AUC cmpc=%.3f ncc=%.3f gamma=%.3f pc=%.3f\n', ...
            m.name, m.nPut, m.nCorrect, m.auc_cmpc, m.auc_ncc, m.auc_gamma, m.auc_pc);
    end
end

function [score, ncc] = crossCoherence(EOs, EOo, Is, Io, p1, p2, L, h)
    [gx, gy] = meshgrid(-h:h, -h:h); U = [gx(:) gy(:)]'; V = L * U;
    n = size(p1,1); N = size(U,2);
    XS = p1(:,1) + U(1,:); YS = p1(:,2) + U(2,:);
    XO = p2(:,1) + V(1,:); YO = p2(:,2) + V(2,:);
    K = numel(EOs); C = nan(n, K);
    for kk = 1:K
        zs = interp2(real(EOs{kk}), XS, YS, 'linear', NaN) + 1i*interp2(imag(EOs{kk}), XS, YS, 'linear', NaN);
        zo = interp2(real(EOo{kk}), XO, YO, 'linear', NaN) + 1i*interp2(imag(EOo{kk}), XO, YO, 'linear', NaN);
        d  = (zs ./ (abs(zs) + eps)) .* conj(zo ./ (abs(zo) + eps));
        valid = ~isnan(d); d(~valid) = 0; nv = sum(valid, 2);
        C(:,kk) = abs(sum(d, 2)) ./ max(nv, 1);
        C(nv < N/2, kk) = NaN;
    end
    score = mean(C, 2, 'omitnan');
    is = interp2(Is, XS, YS, 'linear', NaN); io = interp2(Io, XO, YO, 'linear', NaN);
    ncc = nan(n,1);
    for i = 1:n
        v = ~isnan(is(i,:)) & ~isnan(io(i,:));
        if nnz(v) > N/2, c = corrcoef(is(i,v), io(i,v)); ncc(i) = c(1,2); end
    end
end

%% ---------------- summary ------------------------------------------------
function summarizeE10(cfg)
    out = fullfile(cfg.outDir, 'Summary_E10.xlsx'); if exist(out,'file'), delete(out); end
    T = loadRun(fullfile(cfg.outDir, 'test120_Proposed'));
    if ~isempty(T)
        fprintf('\n120 test pairs: final method SR3 %.1f %%, SR5 %.1f %%, NCM %.1f\n', 100*mean(T.success), 100*mean(T.success5), mean(T.NCM));
        for ref = {'test_off', 'test_top3_guard', 'test_fine_ncc'}
            R = loadRun(fullfile(cfg.baseDir, 'GT_Evaluation_E9', ref{1}));
            if isempty(R), continue; end
            [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(R.dataset,'/',R.name));
            fprintf('  vs %-16s SR3 %.1f %% -> McNemar p = %.4f\n', ref{1}, 100*mean(R.success(ib)), mcnemarExact(T.success(ia) > 0, R.success(ib) > 0));
        end
        ds = unique(T.dataset);
        for j = 1:numel(ds), w = strcmp(T.dataset, ds{j}); fprintf('  %-16s SR3 %.1f %%  SR5 %.1f %%\n', ds{j}, 100*mean(T.success(w)), 100*mean(T.success5(w))); end
        for dl = {'LoFTR','XoFTR','ReDFeat','MINIMA-RoMa'}
            R = loadRun(fullfile(cfg.outDir, ['test120_' dl{1}]));
            if isempty(R), continue; end
            [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(R.dataset,'/',R.name));
            fprintf('  %-12s SR3 %.1f %% (p = %.4f)  SR5 %.1f %% (p = %.4f) |', dl{1}, ...
                100*mean(R.success(ib)), mcnemarExact(T.success(ia) > 0, R.success(ib) > 0), ...
                100*mean(R.success5(ib)), mcnemarExact(T.success5(ia) > 0, R.success5(ib) > 0));
            for j = 1:numel(ds), w = strcmp(R.dataset, ds{j}); fprintf(' %s %.0f/%.0f', regexprep(ds{j}, '^[0-9]+\.', ''), 100*mean(R.success(w)), 100*mean(R.success5(w))); end
            fprintf('\n');
        end
    end
    D = dir(fullfile(cfg.outDir, 'os_*')); D = D([D.isdir]);
    Pr = loadRun(fullfile(cfg.outDir, 'os_Proposed'));
    rows = {}; curves = {};
    for k = 1:numel(D)
        T = loadRun(fullfile(D(k).folder, D(k).name)); if isempty(T), continue; end
        p = NaN; p5 = NaN;
        if ~isempty(Pr) && ~strcmp(D(k).name, 'os_Proposed')
            [~, ia, ib] = intersect(strcat(T.dataset,'/',T.name), strcat(Pr.dataset,'/',Pr.name));
            if numel(ia) > 5
                p  = mcnemarExact(T.success(ia) > 0, Pr.success(ib) > 0);
                p5 = mcnemarExact(T.success5(ia) > 0, Pr.success5(ib) > 0);
            end
        end
        rm = T.RMSE(T.success == 1);
        rows(end+1,:) = {erase(D(k).name,'os_'), height(T), 100*mean(T.success), 100*mean(T.success5), ...
            mean(T.NCM), mean(rm), median(T.RMSE,'omitnan'), mean(T.time,'omitnan'), p, p5}; %#ok<AGROW>
        e = T.RMSE; e(isnan(e)) = Inf;
        curves(end+1,:) = [{erase(D(k).name,'os_')}, num2cell(arrayfun(@(t) 100*mean(e < t), 1:10))]; %#ok<AGROW>
    end
    if ~isempty(rows)
        S = cell2table(rows, 'VariableNames', {'Method','N','SR3','SR5','NCM','RMSE_success','MedianRMSE','Time','p_SR3_vs_Proposed','p_SR5_vs_Proposed'});
        S = sortrows(S, 'SR3', 'descend'); disp(S); writetable(S, out, 'Sheet', 'methods');
        C = cell2table(curves, 'VariableNames', [{'Method'}, arrayfun(@(t) sprintf('SR_%dpx', t), 1:10, 'UniformOutput', false)]);
        writetable(C, out, 'Sheet', 'success_curves');
    end
    A = loadRun(fullfile(cfg.outDir, 'align_Proposed')); B = loadRun(fullfile(cfg.outDir, 'align_RIFT'));
    if ~isempty(A)
        fprintf('\nAlignment check (unwarped OSdataset pairs): Proposed median error vs identity %.2f px (n=%d registered)\n', ...
            median(A.errIdentity,'omitnan'), nnz(~isnan(A.errIdentity)));
        ok = A.errIdentity < 30;
        fprintf('  Proposed: median offset tx = %.2f px, ty = %.2f px; pairs > 3 px from identity: %d of %d\n', ...
            median(A.tx(ok),'omitnan'), median(A.ty(ok),'omitnan'), nnz(A.errIdentity(ok) > 3), nnz(ok));
        if ~isempty(B)
            okB = B.errIdentity < 30;
            fprintf('  RIFT:     median offset tx = %.2f px, ty = %.2f px; pairs > 3 px from identity: %d of %d\n', ...
                median(B.tx(okB),'omitnan'), median(B.ty(okB),'omitnan'), nnz(B.errIdentity(okB) > 3), nnz(okB));
        end
        if ~isempty(B)
            [~, ia, ib] = intersect(A.name, B.name); A = A(ia,:); B = B(ib,:);
            both = ~isnan(A.errIdentity) & ~isnan(B.errIdentity) & A.errIdentity < 30 & B.errIdentity < 30;
            fprintf('  RIFT median %.2f px; both > 3 px from identity: %d of %d; same offset (< 2 px): %d\n', ...
                median(B.errIdentity,'omitnan'), nnz(both & A.errIdentity > 3 & B.errIdentity > 3), nnz(both), ...
                nnz(both & A.errIdentity > 3 & B.errIdentity > 3 & hypot(A.tx-B.tx, A.ty-B.ty) < 2));
            J = table(A.name, A.tx, A.ty, A.errIdentity, B.tx, B.ty, B.errIdentity, ...
                'VariableNames', {'name','tx_Proposed','ty_Proposed','err_Proposed','tx_RIFT','ty_RIFT','err_RIFT'});
            writetable(J, out, 'Sheet', 'align');
        end
    end
    M = loadRun(fullfile(cfg.outDir, 'cmpc'));
    if ~isempty(M)
        v = ~isnan(M.auc_cmpc);
        names = {'auc_cmpc','auc_ncc','auc_absNcc','auc_gamma','auc_pc'}; rr = {};
        for j = 1:numel(names)
            x = M.(names{j})(v); w = ~isnan(x);
            rr(end+1,:) = {names{j}, nnz(w), median(x(w)), signrank(x(w) - 0.5), ...
                signrank(M.auc_cmpc(v & ~isnan(M.(names{j}))), M.(names{j})(v & ~isnan(M.(names{j}))))}; %#ok<AGROW>
        end
        R = cell2table(rr, 'VariableNames', {'Score','Pairs','MedianAUC','p_vs_chance','p_vs_cmpc'});
        disp(R); writetable(R, out, 'Sheet', 'match_level_auc');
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
        fprintf('  %-10s NCM=%4d RMSE=%7.2f SR=%d t=%.1fs\n', m.name, m.NCM, m.RMSE, m.success, m.time);
    end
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

function I = prep(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    I = im2double(I);
    try, I = adapthisteq(I, 'ClipLimit', 0.02); catch, end
end

function [pcS, pcO] = kovesiMaps(a, b, p)
    pcS = computePhaseCongruency(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf);
    pcO = computePhaseCongruency(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf);
    pcS = pcS / (max(pcS(:)) + 1e-10); pcO = pcO / (max(pcO(:)) + 1e-10);
end

function v = sampleMap(M, p)
    x = min(max(round(p(:,1)),1), size(M,2)); y = min(max(round(p(:,2)),1), size(M,1));
    v = M(sub2ind(size(M), y, x));
end

function a = aucScore(s, y)
    y = logical(y(:)); s = s(:); v = ~isnan(s); y = y(v); s = s(v);
    np = nnz(y); nn = nnz(~y);
    if np == 0 || nn == 0, a = NaN; return; end
    r = tiedrank(s); a = (sum(r(y)) - np*(np+1)/2) / (np*nn);
end

function setMethodPath(name, D)
    f = fieldnames(D);
    for i = 1:numel(f)
        if exist(D.(f{i}), 'dir'), rmpath(genpath(D.(f{i}))); end
    end
    key = strrep(name, '-', '');
    if isfield(D, key), addpath(genpath(D.(key))); end
    addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
end

function F = listImgs(p)
    F = [dir(fullfile(p,'*.png')); dir(fullfile(p,'*.jpg')); dir(fullfile(p,'*.tif')); dir(fullfile(p,'*.bmp'))];
    [~, o] = sort(lower({F.name})); F = F(o);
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
