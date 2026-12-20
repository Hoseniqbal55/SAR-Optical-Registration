%% E4_diagnostics_and_crossmodal_coherence.m  -  second revision, round 2
% =========================================================================
% Put this file in G:\Revision_Experiments (next to E3) and run it there.
% Output: ...\Datasets\GT_Evaluation_E4  (nothing existing is changed)
%
% PROBLEM 2 (low success of ALL methods): is the evaluation protocol sound?
%   'align'   : runs the final method on the 120 test pairs WITHOUT the synthetic
%               warp. If a dataset is truly pre-aligned, the estimated transform
%               must be close to identity. Large residuals mean the "ground truth"
%               itself is wrong for that dataset. Also saves checkerboard overlays
%               (4 pairs per dataset) in GT_Evaluation_E4\overlays for a visual
%               check, and the image size of every pair.                 ~1 h
%   'curves'  : success rate at thresholds 1..10 px for every method, from the
%               result files that already exist (no new runs).            ~1 min
%
% PROBLEM 1 (phase coherence): a TRUE two-signal phase coherence between the
% SAR and the optical image (Lancaster et al.), computed per correspondence:
%   For a putative match (p in SAR, q in optical) and each log-Gabor band k,
%       C_k(p,q) = | 1/N * sum_u exp( i*( phi^SAR_k(p+u) - phi^OPT_k(q+L*u) ) ) |
%   over a (2h+1)^2 window u (the sampling points), with L the linear part of the
%   rough similarity model of Stage 3 (no ground truth is used). A constant phase
%   offset between the modalities - including the pi shift of intensity reversal -
%   does not change C_k; a correct match gives a constant phase difference over the
%   window (C_k -> 1), a wrong match a random one (C_k -> 0).
%   'cmpc'    : on the SAME putative matches of the final method, compares how well
%               each score separates correct from wrong matches (AUC, 0.5 = chance):
%                 cmpc     - cross-modal phase coherence, bands averaged
%                 cmpcAmp  - same, bands weighted by their relative amplitude
%                 cmpcGT   - same, but window warped with the TRUE local geometry
%                            (analysis only: upper bound of the measure)
%                 ncc/absNcc - intensity NCC on the same warped windows (baseline)
%                 gamma, pc  - the per-image scores tested in E3 (reference)   ~1 h
%   'summary' : writes GT_Evaluation_E4\Summary_E4.xlsx
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));

cfg.baseDir   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir    = fullfile(cfg.baseDir, 'GT_Evaluation_E4');
cfg.gtDir     = fullfile(cfg.baseDir, 'GT_Evaluation');        % results of the paper (main_*, abl_*)
cfg.e3Dir     = fullfile(cfg.baseDir, 'GT_Evaluation_E3');
cfg.pairList1 = fullfile(cfg.gtDir, 'PairList.mat');
cfg.mode      = {'cmpc', 'curves', 'align', 'summary'};
cfg.seed = 2026; cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;
cfg.half = 7;                       % window half size -> 15 x 15 sampling points
cfg.full = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true);

if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
S1 = load(cfg.pairList1); P1 = S1.P; T120 = P1(strcmp({P1.split}, 'test'));

for mode = cellstr(cfg.mode)
  switch mode{1}
    case 'cmpc',    cmpcRun(T120, cfg);
    case 'align',   alignRun(T120, cfg);
    case 'curves',  curvesRun(cfg);
    case 'summary', summarizeE4(cfg);
  end
end

%% ========================================================================
function cmpcRun(S, cfg)
    od = fullfile(cfg.outDir, 'cmpc'); if ~exist(od,'dir'), mkdir(od); end
    prm = cfg.full; prm.returnCandidates = true;
    fprintf('\n=== cross-modal phase coherence (%d pairs) ===\n', numel(S));
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset',S(k).dataset,'name',S(k).name,'nPut',0,'nCorrect',0,'roughErr',NaN, ...
            'auc_cmpc',NaN,'auc_cmpcAmp',NaN,'auc_cmpcGT',NaN,'auc_ncc',NaN,'auc_absNcc',NaN, ...
            'auc_gamma',NaN,'auc_pc',NaN);
        try
            [Is, Io, Hgt] = loadPair(S(k), true);
            rng(cfg.seed + k, 'twister');                         % identical to Evaluate_GT / E3
            r = phaseCoherenceRegistration(Is, Io, prm);
            if isempty(r.putativePts1), error('no putative matches'); end
            p1 = r.putativePts1; p2 = r.putativePts2;
            y  = sqrt(sum((applyH(Hgt, p1) - p2).^2, 2)) < cfg.corrThresh;
            % filter responses of both images (same preprocessing as the method)
            a = prep(Is); b = prep(Io);
            [~,~,~,~,EOs] = computeStabilityPhaseCoherence(uint8(a*255), prm.nscale, prm.norient, prm.minWaveLength, prm.mult, prm.sigmaOnf, prm.tauW);
            [~,~,~,~,EOo] = computeStabilityPhaseCoherence(uint8(b*255), prm.nscale, prm.norient, prm.minWaveLength, prm.mult, prm.sigmaOnf, prm.tauW);
            % rough similarity model from the putative matches (as Stage 3, no ground truth)
            rng(cfg.seed + k, 'twister');
            L = eye(2);
            try
                tf0 = estgeotform2d(p1, p2, 'similarity', 'MaxDistance', 8, 'MaxNumTrials', 3000, 'Confidence', 99);
                A0 = tf0.A; L = A0(1:2,1:2);
                g = [p1(1:min(50,end),:)];                         % analysis only: error of the rough model
                m.roughErr = sqrt(mean(sum((transformPointsForward(tf0, g) - applyH(Hgt, g)).^2, 2)));
            catch
            end
            Lgt = Hgt(1:2,1:2);                                    % true local linear map (analysis only)
            [sc, scA, ncc] = crossCoherence(EOs, EOo, a, b, p1, p2, L,   cfg.half);
            scG             = crossCoherence(EOs, EOo, a, b, p1, p2, Lgt, cfg.half);
            sG = (sampleMap(r.PC_sar, p1) + sampleMap(r.PC_opt, p2)) / 2;
            [pcS, pcO] = kovesiMaps(a, b, prm);
            sP = (sampleMap(pcS, p1) + sampleMap(pcO, p2)) / 2;
            m.nPut = numel(y); m.nCorrect = nnz(y);
            m.auc_cmpc = aucScore(sc, y); m.auc_cmpcAmp = aucScore(scA, y); m.auc_cmpcGT = aucScore(scG, y);
            m.auc_ncc = aucScore(ncc, y); m.auc_absNcc = aucScore(abs(ncc), y);
            m.auc_gamma = aucScore(sG, y); m.auc_pc = aucScore(sP, y);
            m.labels = y; m.s_cmpc = sc; m.s_cmpcAmp = scA; m.s_cmpcGT = scG; m.s_ncc = ncc; m.s_gamma = sG; m.s_pc = sP;
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %-16s %-18s put=%4d ok=%3d  AUC cmpc=%.3f amp=%.3f GT=%.3f ncc=%.3f | gamma=%.3f pc=%.3f\n', ...
            m.dataset, m.name, m.nPut, m.nCorrect, m.auc_cmpc, m.auc_cmpcAmp, m.auc_cmpcGT, m.auc_ncc, m.auc_gamma, m.auc_pc);
    end
end

function [score, scoreAmp, ncc] = crossCoherence(EOs, EOo, Is, Io, p1, p2, L, h)
    % cross-modal phase coherence of each correspondence (see header)
    [gx, gy] = meshgrid(-h:h, -h:h); U = [gx(:) gy(:)]';            % 2 x N sampling offsets
    V = L * U;                                                      % offsets mapped into the optical image
    n = size(p1,1); N = size(U,2);
    XS = p1(:,1) + U(1,:); YS = p1(:,2) + U(2,:);                   % n x N
    XO = p2(:,1) + V(1,:); YO = p2(:,2) + V(2,:);
    K = numel(EOs); C = nan(n, K); A = nan(n, K);
    for kk = 1:K
        zs = interp2(real(EOs{kk}), XS, YS, 'linear', NaN) + 1i*interp2(imag(EOs{kk}), XS, YS, 'linear', NaN);
        zo = interp2(real(EOo{kk}), XO, YO, 'linear', NaN) + 1i*interp2(imag(EOo{kk}), XO, YO, 'linear', NaN);
        d  = (zs ./ (abs(zs) + eps)) .* conj(zo ./ (abs(zo) + eps));     % unit phasor of the phase difference
        valid = ~isnan(d); d(~valid) = 0; nv = sum(valid, 2);
        C(:,kk) = abs(sum(d, 2)) ./ max(nv, 1);
        C(nv < N/2, kk) = NaN;                                      % window mostly outside an image
        ms = mean(abs(EOs{kk}(:))); mo = mean(abs(EOo{kk}(:)));      % relative amplitude of the band
        A(:,kk) = (mean(abs(zs), 2, 'omitnan') / ms) .* (mean(abs(zo), 2, 'omitnan') / mo);
    end
    score = mean(C, 2, 'omitnan');
    Aw = A; Aw(isnan(C)) = 0; Cw = C; Cw(isnan(C)) = 0;
    scoreAmp = sum(Aw .* Cw, 2) ./ max(sum(Aw, 2), eps);
    % intensity NCC on the same windows (baseline)
    is = interp2(Is, XS, YS, 'linear', NaN); io = interp2(Io, XO, YO, 'linear', NaN);
    ncc = nan(n,1);
    for i = 1:n
        v = ~isnan(is(i,:)) & ~isnan(io(i,:));
        if nnz(v) > N/2, c = corrcoef(is(i,v), io(i,v)); ncc(i) = c(1,2); end
    end
end

%% ---------------- problem 2: dataset alignment --------------------------
function alignRun(S, cfg)
    od = fullfile(cfg.outDir, 'align'); if ~exist(od,'dir'), mkdir(od); end
    vd = fullfile(cfg.outDir, 'overlays'); if ~exist(vd,'dir'), mkdir(vd); end
    fprintf('\n=== alignment check of the UNWARPED pairs (%d) ===\n', numel(S));
    shown = containers.Map();
    for k = 1:numel(S)
        f = fullfile(od, sprintf('%s__%s.mat', S(k).dataset, S(k).name));
        [Is, Io] = loadPair(S(k), false);
        if ~isKey(shown, S(k).dataset), shown(S(k).dataset) = 0; end
        if shown(S(k).dataset) < 4                                       % checkerboard overlay
            imwrite(checker(Is, Io), fullfile(vd, sprintf('%s__%s.png', S(k).dataset, S(k).name)));
            shown(S(k).dataset) = shown(S(k).dataset) + 1;
        end
        if exist(f, 'file'), continue; end
        m = struct('dataset',S(k).dataset,'name',S(k).name,'h',size(Is,1),'w',size(Is,2), ...
                   'hOpt',size(Io,1),'wOpt',size(Io,2),'errIdentity',NaN,'nInl',0,'tx',NaN,'ty',NaN);
        try
            rng(cfg.seed + k, 'twister');
            r = phaseCoherenceRegistration(Is, Io, cfg.full);
            if ~isempty(r.tform) && r.success
                [gx, gy] = meshgrid(linspace(1,size(Io,2),cfg.nGrid), linspace(1,size(Io,1),cfg.nGrid));
                Q = [gx(:) gy(:)]; d = transformPointsForward(r.tform, Q) - Q;
                m.errIdentity = sqrt(mean(sum(d.^2, 2))); m.tx = mean(d(:,1)); m.ty = mean(d(:,2));
                m.nInl = size(r.matchedPts1, 1);
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', S(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %-16s %-18s %4dx%-4d  error vs identity = %7.2f px (inliers %d)\n', ...
            m.dataset, m.name, m.w, m.h, m.errIdentity, m.nInl);
    end
end

function C = checker(Is, Io)
    a = prep(Is); b = prep(Io);
    if ~isequal(size(a), size(b)), b = imresize(b, size(a)); end
    t = max(16, round(min(size(a)) / 8));
    [X, Y] = meshgrid(1:size(a,2), 1:size(a,1));
    mask = mod(floor(X/t) + floor(Y/t), 2) == 0;
    C = b; C(mask) = a(mask);
end

%% ---------------- problem 2: success-rate curves ------------------------
function curvesRun(cfg)
    th = 1:10; rows = {};
    runs = [listRuns(cfg.gtDir, 'main_'); listRuns(cfg.e3Dir, 'test_')];
    for i = 1:numel(runs)
        F = dir(fullfile(runs{i}, '*.mat')); if isempty(F), continue; end
        e = inf(numel(F), 1);
        for j = 1:numel(F)
            m = load(fullfile(F(j).folder, F(j).name), 'RMSE');
            if isfield(m, 'RMSE') && ~isnan(m.RMSE), e(j) = m.RMSE; end
        end
        T = table(e);
        [~, nm] = fileparts(runs{i});
        rows(end+1,:) = [{nm, height(T), median(e)}, num2cell(100 * mean(e(:) < th, 1))]; %#ok<AGROW>
    end
    C = cell2table(rows, 'VariableNames', [{'Run','N','MedianError'}, arrayfun(@(t) sprintf('SR_%dpx', t), th, 'uni', 0)]);
    disp(C); writetable(C, fullfile(cfg.outDir, 'curves.csv'));
end

function R = listRuns(d, prefix)
    D = dir(fullfile(d, [prefix '*'])); D = D([D.isdir]);
    R = fullfile(d, {D.name})';
end

%% ---------------- summary -------------------------------------------------
function summarizeE4(cfg)
    out = fullfile(cfg.outDir, 'Summary_E4.xlsx'); if exist(out,'file'), delete(out); end
    F = dir(fullfile(cfg.outDir, 'cmpc', '*.mat'));
    if ~isempty(F)
        names = {'cmpc','cmpcAmp','cmpcGT','ncc','gamma','pc'};
        C = cell(numel(F),1); pool = struct();
        for n = names, pool.(n{1}) = []; end; pool.y = [];
        for i = 1:numel(F)
            m = load(fullfile(F(i).folder, F(i).name));
            if isfield(m, 'labels')
                pool.y = [pool.y; m.labels(:)];
                for n = names, pool.(n{1}) = [pool.(n{1}); m.(['s_' n{1}])(:)]; end
            end
            C{i} = orderfields(rmfield(m, intersect(fieldnames(m), [{'labels'}, strcat('s_', names)])));
        end
        R = struct2table([C{:}]'); writetable(R, out, 'Sheet', 'cmpc_per_pair');
        rows = {};
        for n = [names, {'absNcc'}]
            col = R.(['auc_' n{1}]); v = ~isnan(col);
            if strcmp(n{1}, 'absNcc'), pooled = aucScore(abs(pool.ncc), pool.y); else, pooled = aucScore(pool.(n{1}), pool.y); end
            pc = NaN; if nnz(v) > 5, pc = signrank(col(v) - 0.5); end
            pg = NaN; vg = v & ~isnan(R.auc_gamma); if nnz(vg) > 5 && ~strcmp(n{1},'gamma'), pg = signrank(col(vg), R.auc_gamma(vg)); end
            pp = NaN; vp = v & ~isnan(R.auc_pc);    if nnz(vp) > 5 && ~strcmp(n{1},'pc'),    pp = signrank(col(vp), R.auc_pc(vp)); end
            rows(end+1,:) = {n{1}, nnz(v), median(col(v)), pooled, pc, pg, pp}; %#ok<AGROW>
        end
        Z = cell2table(rows, 'VariableNames', {'Score','Pairs','MedianAUC','PooledAUC','p_vs_chance','p_vs_gamma','p_vs_PC'});
        disp(Z); writetable(Z, out, 'Sheet', 'cmpc_summary');
        good = R.roughErr < 5;                                % pairs whose rough model is usable
        if any(good)
            fprintf('Pairs with rough-model error < 5 px: %d; median AUC cmpc = %.3f, cmpcGT = %.3f\n', ...
                nnz(good), median(R.auc_cmpc(good),'omitnan'), median(R.auc_cmpcGT(good),'omitnan'));
        end
    end
    A = loadRun(fullfile(cfg.outDir, 'align'));
    if ~isempty(A)
        writetable(A, out, 'Sheet', 'align_per_pair');
        G = groupsummary(A, 'dataset', {'median','mean'}, {'errIdentity','w','h'});
        disp(G); writetable(G, out, 'Sheet', 'align_per_dataset');
    end
    if exist(fullfile(cfg.outDir, 'curves.csv'), 'file')
        writetable(readtable(fullfile(cfg.outDir, 'curves.csv')), out, 'Sheet', 'success_curves');
    end
    fprintf('Saved %s\n', out);
end

%% ---------------- helpers --------------------------------------------------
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
