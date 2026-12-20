%% E23_cmpc_vs_mi.m  -  predicted differences between cross-modal phase coherence and MI,
%                        and progressive refinement on more pairs
% =========================================================================
% WHY: E22 showed that, at the 33 x 33 window, mutual information (MI) is as accurate as the
% cross-modal phase coherence (CMPC). The propositions of Section 2.7.4 predict where the two
% should differ. This script tests these predictions. The predictions are written to
% E23_predictions.txt BEFORE anything runs, and every result is reported, whichever way it goes.
% Nothing here changes the method; the method stays frozen.
%
% PREDICTIONS (fixed before running)
%  P1 Band-dependent intensity relation (consequence (ii) of Proposition 1). When only the fine
%     detail of the optical image is inverted (T3), the CMPC score at true correspondences drops
%     less than the MI and |NCC| scores, and the AUC (true vs wrong) of CMPC stays above that of MI.
%     Under T1 (inversion) and T2 (I^3, invertible), MI and CMPC both change little.
%  P2 Window size (Proposition 2 vs. the histogram bias of MI, about (bins-1)^2/(2N)). When the
%     window shrinks, the AUC (PART A) and SR3 (PART C) of MI decrease more than those of CMPC.
%  P3 Sub-pixel precision (Proposition 3: quadratic peak, so the parabola fit of Eqn. (30) is
%     exact). CMPC localizes a correspondence more precisely than MI: smaller localization error
%     (PART A) and smaller checkpoint RMSE on the pairs that both register (PART B).
%  P4 Progressive refinement. Removing it (variant A7) lowers SR3. Primary test: exact McNemar
%     on the pooled 120 test + 100 second-validation pairs (as for the earlier configuration).
%
% PARTS (cfg.mode)
%  'properties' : PART A, correspondence level, the 50 SEN1-2 pairs / 5000 points of E18
%                 (Table 13). CMPC, MI, |NCC|, NCC; windows 33, 25, 15; changes T0-T3;
%                 localization from a start point offset by up to 2 px.            ~1-2 h
%  'window'     : PART C, full pipeline on the 150 SEN1-2 pairs with window half-size
%                 h = 8 and 12 (h = 16 is E22); criteria none, |NCC|, MI, CMPC.    ~3 h
%  'refinement' : PART D, final method and variant A7 on the 100 second-validation pairs.  ~2 h
%  'summary'    : prints everything, incl. PART B (precision, from the saved E22 runs, no run).
% Resumable: press Run again and finished pairs are skipped. Parts can run on two PCs
% (copy GT_Evaluation_E23 together before 'summary').
%
% BEFORE RUNNING: functions_E must hold phaseCoherenceRegistrationE11.m,
% phaseCoherenceRegistrationE22.m, fineSimilarity.m, fineSimilarity2.m and
% computeStabilityPhaseCoherence.m (all already there from E18 and E22).
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E23');
cfg.e22Dir  = fullfile(cfg.baseDir, 'GT_Evaluation_E22');
cfg.mode    = {'properties', 'window', 'refinement', 'summary'};
cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;

final = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3,'fineMode','cmpc','fineHalf',16);
cfg.critModes = {'none', 'absncc', 'mi', 'cmpc'};
cfg.critNames = {'None (Stages 1-4 only)', '|NCC| of intensities', 'Mutual information', 'Cross-modal phase coherence'};
cfg.windows   = [8 12];                                  % PART C (h = 16 comes from E22)
% PART A (same pairs, points and seed as E18 / Table 13)
cfg.nPairs = 50; cfg.nPts = 100; cfg.R = 5; cfg.Rloc = 3; cfg.offMax = 2; cfg.seed = 2031;
cfg.propH     = [16 12 7];                               % windows 33 x 33, 25 x 25, 15 x 15
cfg.propModes = {'cmpc', 'mi', 'absncc', 'ncc'};
cfg.propNames = {'CMPC', 'MI', '|NCC|', 'NCC'};
cfg.T = {'T0 original', 'T1 reversal', 'T2 curve I^3', 'T3 detail reversed'};
% PART D
cfg.refFull = fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed');
cfg.refA7   = fullfile(cfg.e22Dir, 'abl_A7');

if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
writePredictions(cfg);
for mode = cfg.mode
    switch mode{1}
        case 'properties'
            runProperties(cfg);
        case 'window'
            [P, seed] = loadSet('SEN150', cfg);
            for h = cfg.windows
                prm = final; prm.fineModes = cfg.critModes; prm.fineHalf = h;
                runCrit(P, sprintf('crit_SEN150_h%d', h), seed, prm, cfg);
            end
        case 'refinement'
            [P, seed] = loadSet('val2', cfg);
            runSet(P, 'val2_FULL', seed, final, cfg);
            runSet(P, 'val2_A7',   seed, mergeStruct(final, struct('useReanchor', false)), cfg);
        case 'summary'
            summarize(cfg);
    end
end

%% ========================================================================
function writePredictions(cfg)
    f = fullfile(cfg.outDir, 'E23_predictions.txt');
    if exist(f, 'file'), return; end                     % written once, before the first run
    fid = fopen(f, 'w');
    fprintf(fid, 'E23 predictions, written %s, before any E23 result existed.\n', datestr(now));
    fprintf(fid, 'P1 T3 (fine detail inverted): CMPC score at true correspondences drops less than MI and |NCC|; AUC(CMPC) > AUC(MI).\n');
    fprintf(fid, 'P2 Smaller window: AUC (part A) and SR3 (part C) of MI decrease more than those of CMPC.\n');
    fprintf(fid, 'P3 CMPC localizes more precisely than MI: smaller localization error (part A), smaller RMSE on pairs both register (part B).\n');
    fprintf(fid, 'P4 Removing progressive refinement lowers SR3; primary test exact McNemar on pooled test120 + val2 (220 pairs).\n');
    fprintf(fid, 'All results are reported whichever way they go. Nothing changes the method.\n');
    fclose(fid);
end

function [P, seed] = loadSet(name, cfg)
    switch name
        case 'SEN150'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E12', 'PairListSEN.mat')); P = S.P; seed = 2030;
        case 'val2'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat')); P = S.P(:)'; seed = 2026;
    end
end

function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

%% ---------------- PART A: correspondence level -----------------------------
function runProperties(cfg)
    p = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55,'tauW',0.30);
    S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E12', 'PairListSEN.mat')); P = S.P;
    P = P(round(linspace(1, numel(P), min(cfg.nPairs, numel(P)))));     % the 50 pairs of E18
    od = fullfile(cfg.outDir, 'props'); if ~exist(od, 'dir'), mkdir(od); end
    nM = numel(cfg.propModes); nW = numel(cfg.propH); nT = numel(cfg.T);
    fprintf('\n=== PART A: properties (%d pairs) ===\n', numel(P));
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s.mat', P(k).name));
        if exist(f, 'file'), continue; end
        r = struct('name', P(k).name, 'ok', false); t0 = tic;
        try
            [Is, Io, Hgt] = loadPair(P(k));
            a = prep(Is); b0 = prep(Io); [rows, cols] = size(a);
            c = detectHarrisFeatures(im2uint8(a), 'MinQuality', 0.0001); pts = double(c.selectStrongest(5000).Location);
            q = applyH(Hgt, pts); mg = 16 + cfg.R + 3;
            in = pts(:,1) > mg & pts(:,1) < cols-mg & pts(:,2) > mg & pts(:,2) < rows-mg & ...
                 q(:,1) > mg & q(:,1) < cols-mg & q(:,2) > mg & q(:,2) < rows-mg;
            pts = pts(in,:); q = q(in,:);
            if size(pts,1) > cfg.nPts, s = round(linspace(1, size(pts,1), cfg.nPts)); pts = pts(s,:); q = q(s,:); end
            n = size(pts,1);
            % wrong correspondences exactly as in E18 (same seed)
            rng(cfg.seed + k, 'twister'); ang = 2*pi*rand(n,1); rad = 30 + 30*rand(n,1);
            qw = q + [cos(ang) sin(ang)] .* rad; qw(:,1) = min(max(qw(:,1), mg), cols-mg); qw(:,2) = min(max(qw(:,2), mg), rows-mg);
            % start points for localization: true position + offset up to 2 px (separate seed)
            rng(cfg.seed + 1000 + k, 'twister'); q0 = q + cfg.offMax * (2*rand(n,2) - 1);
            L = Hgt(1:2,1:2);
            [~,~,~,~,EOs] = computeStabilityPhaseCoherence(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            r.true = nan(nT, nM, nW, n); r.wrong = r.true; r.locErr = nan(2, nM, nW, n);
            for t = 1:nT
                b = changeOptical(b0, t);
                [~,~,~,~,EOo] = computeStabilityPhaseCoherence(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
                for j = 1:nM
                    md = cfg.propModes{j};
                    for w = 1:nW
                        h = cfg.propH(w);
                        r.true(t,j,w,:)  = fineSimilarity2(md, pts, q,  L, h, 0, a, b, [], [], EOs, EOo);
                        r.wrong(t,j,w,:) = fineSimilarity2(md, pts, qw, L, h, 0, a, b, [], [], EOs, EOo);
                        if t == 1 || t == 4                       % localization, T0 and T3
                            [Sl, Dl] = fineSimilarity2(md, pts, q0, L, h, cfg.Rloc, a, b, [], [], EOs, EOo);
                            r.locErr(1 + (t == 4), j, w, :) = localize(Sl, Dl, q0, q, cfg.Rloc);
                        end
                    end
                    if t == 1                                     % profile over shifts, 33 x 33
                        [Sc, D] = fineSimilarity2(md, pts, q, L, cfg.propH(1), cfg.R, a, b, [], [], EOs, EOo);
                        r.prof{j} = mean(Sc, 1, 'omitnan'); r.D = D;
                    end
                end
            end
            r.ok = true; r.n = n;
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        save(f, '-struct', 'r');
        fprintf('  pair %3d / %d  %-10s done  t=%.0fs\n', k, numel(P), P(k).name, toc(t0));
    end
end

function e = localize(S, D, q0, q, R)
    % Stage 5 step for one point: integer maximum within +-R, parabola fit (Eqn. (30)), error to truth
    n = size(S,1); w = 2*R + 1; e = nan(n,1);
    [~, jb] = max(S, [], 2); d = D(jb,:); sub = zeros(n,2);
    for i = 1:n
        if any(~isfinite(S(i,:))), continue; end
        if abs(d(i,1)) < R && abs(d(i,2)) < R
            [rr, cc] = ind2sub([w w], jb(i)); Sm = reshape(S(i,:), w, w);
            sub(i,1) = parab(Sm(rr, cc-1), Sm(rr, cc), Sm(rr, cc+1));
            sub(i,2) = parab(Sm(rr-1, cc), Sm(rr, cc), Sm(rr+1, cc));
        end
        e(i) = norm(q0(i,:) + d(i,:) + sub(i,:) - q(i,:));
    end
end

function o = parab(a, b, c)
    den = a - 2*b + c;
    if abs(den) < 1e-12, o = 0; else, o = max(-0.5, min(0.5, 0.5 * (a - c) / den)); end
end

%% ---------------- PART C / D: pipeline runs (as E22) -----------------------
function runSet(P, tag, seed, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name));
        if exist(f, 'file'), continue; end
        m = struct('NCM',0,'precision',0,'RMSE',NaN,'success',0,'success5',0,'nFinal',0,'time',NaN);
        try
            [Is, Io, Hgt] = loadPair(P(k));
            rng(seed + k, 'twister');
            t0 = tic; r = phaseCoherenceRegistrationE11(Is, Io, prm); m.time = toc(t0);
            m = gtMetrics(r, Hgt, size(Io(:,:,1)), cfg, m);
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        m.dataset = P(k).dataset; m.name = P(k).name;
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-14s NCM=%4d SR3=%d SR5=%d t=%.0fs\n', k, numel(P), m.name, m.NCM, m.success, m.success5, m.time);
    end
end

function runCrit(P, tag, seed, prm, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
    nm = numel(cfg.critModes);
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset', P(k).dataset, 'name', P(k).name, 'success', zeros(1,nm), ...
                   'success5', zeros(1,nm), 'RMSE', nan(1,nm), 'time', NaN);
        try
            [Is, Io, Hgt] = loadPair(P(k));
            rng(seed + k, 'twister');
            t0 = tic; r = phaseCoherenceRegistrationE22(Is, Io, prm); m.time = toc(t0);
            for j = 1:nm
                r2 = r; if isfield(r, 'fineT'), r2.tform = r.fineT{j}; end
                g = gtMetrics(r2, Hgt, size(Io(:,:,1)), cfg, struct());
                m.success(j) = g.success; m.success5(j) = g.success5; m.RMSE(j) = g.RMSE;
            end
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-14s SR3 none/|ncc|/mi/cmpc = %s  t=%.0fs\n', k, numel(P), m.name, sprintf('%d', m.success), m.time);
    end
end

function m = gtMetrics(r, Hgt, sz, cfg, m)
    m.RMSE = NaN; m.success = 0; m.success5 = 0;
    if isfield(r,'matchedPts1') && ~isempty(r.matchedPts1)
        e = sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2));
        m.nFinal = size(r.matchedPts1,1); m.NCM = nnz(e < cfg.corrThresh);
        m.precision = 100 * m.NCM / m.nFinal;
    end
    if isfield(r,'tform') && ~isempty(r.tform) && isfield(r,'success') && r.success
        [gx, gy] = meshgrid(linspace(1,sz(2),cfg.nGrid), linspace(1,sz(1),cfg.nGrid));
        Q = [gx(:) gy(:)];
        m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
        m.success = m.RMSE < cfg.srThresh; m.success5 = m.RMSE < 5;
    end
end

%% ---------------- summary --------------------------------------------------
function summarize(cfg)
    out = fullfile(cfg.outDir, 'Summary_E23.xlsx'); if exist(out, 'file'), delete(out); end
    % critModes order: 1 none, 2 |NCC|, 3 MI, 4 CMPC
    fprintf('\n%s\n', fileread(fullfile(cfg.outDir, 'E23_predictions.txt')));

    % ---------- PART A
    od = fullfile(cfg.outDir, 'props'); F = dir(fullfile(od, '*.mat'));
    if ~isempty(F)
        A = cellfun(@(x) load(fullfile(od, x)), {F.name}, 'UniformOutput', false);
        A = A(cellfun(@(s) s.ok, A)); A = [A{:}];
        tru = cat(4, A.true); wro = cat(4, A.wrong);              % T x mode x window x points
        nM = numel(cfg.propModes); nW = numel(cfg.propH);
        fprintf('PART A - %d pairs, %d correspondences\n', numel(A), sum([A.n]));
        fprintf('Mean score at true correspondences / AUC (true vs wrong)\n');
        rows = {};
        for w = 1:nW
            fprintf('\n  window %d x %d\n  %-20s', 2*cfg.propH(w)+1, 2*cfg.propH(w)+1, 'change'); fprintf('%20s', cfg.propNames{:}); fprintf('\n');
            for t = 1:numel(cfg.T)
                fprintf('  %-20s', cfg.T{t});
                for j = 1:nM
                    x = squeeze(tru(t,j,w,:)); y = squeeze(wro(t,j,w,:)); a = auc(x, y);
                    fprintf('%11.3f /%6.3f ', mean(x, 'omitnan'), a);
                    rows(end+1,:) = {2*cfg.propH(w)+1, cfg.T{t}, cfg.propNames{j}, mean(x,'omitnan'), a}; %#ok<AGROW>
                end
                fprintf('\n');
            end
        end
        writetable(cell2table(rows, 'VariableNames', {'Window','Change','Measure','MeanTrue','AUC'}), out, 'Sheet', 'A_scores');
        % P1: drop of the true score under T3, per pair (median over its points), CMPC vs MI and |NCC|, 33 x 33
        fprintf('\nP1 - change of the true score from T0 to T3, 33 x 33 (median over pairs), relative to the T0 score:\n');
        dr = nan(numel(A), nM);
        for k = 1:numel(A)
            for j = 1:nM
                x0 = squeeze(A(k).true(1,j,1,:)); x3 = squeeze(A(k).true(4,j,1,:));
                dr(k,j) = median((x3 - x0) ./ abs(median(x0, 'omitnan')), 'omitnan');
            end
        end
        for j = 1:nM, fprintf('  %-6s %+7.3f\n', cfg.propNames{j}, median(dr(:,j), 'omitnan')); end
        fprintf('  CMPC vs MI: p = %.4g, CMPC vs |NCC|: p = %.4g (Wilcoxon signed-rank over pairs)\n', ...
            signrank(dr(:,1), dr(:,2)), signrank(dr(:,1), dr(:,3)));
        % P3: localization error
        fprintf('\nP3 - localization from a start point up to %d px off (search +-%d px, parabola fit)\n', cfg.offMax, cfg.Rloc);
        fprintf('  per-pair median error (px), median over pairs; share of points within 1 px / 0.5 px\n');
        rows = {}; tn = {'T0', 'T3'};
        for tt = 1:2
            for w = 1:nW
                med = nan(numel(A), nM); w1 = med; w05 = med;
                for k = 1:numel(A)
                    for j = 1:nM
                        e = squeeze(A(k).locErr(tt,j,w,:));
                        med(k,j) = median(e, 'omitnan'); w1(k,j) = mean(e < 1); w05(k,j) = mean(e < 0.5);
                    end
                end
                fprintf('  %s, %2d x %-2d:', tn{tt}, 2*cfg.propH(w)+1, 2*cfg.propH(w)+1);
                for j = 1:nM, fprintf('  %s %.3f (%.2f/%.2f)', cfg.propNames{j}, median(med(:,j),'omitnan'), mean(w1(:,j)), mean(w05(:,j))); end
                fprintf('\n      CMPC vs MI: p = %.4g (CMPC smaller on %d of %d pairs);  CMPC vs |NCC|: p = %.4g\n', ...
                    signrank(med(:,1), med(:,2)), nnz(med(:,1) < med(:,2)), numel(A), signrank(med(:,1), med(:,3)));
                for j = 1:nM
                    rows(end+1,:) = {tn{tt}, 2*cfg.propH(w)+1, cfg.propNames{j}, median(med(:,j),'omitnan'), mean(w1(:,j)), mean(w05(:,j))}; %#ok<AGROW>
                end
            end
        end
        writetable(cell2table(rows, 'VariableNames', {'Change','Window','Measure','MedianError','Within1px','Within05px'}), out, 'Sheet', 'A_localization');
        % peak profiles (Fig. 6 with MI and |NCC|)
        D = A(1).D; R = cfg.R; xs = -R:R;
        fig = figure('Color', 'w', 'Position', [100 100 900 360]);
        for ax = 1:2
            subplot(1, 2, ax); hold on;
            for j = 1:nM
                pr = mean(cell2mat(arrayfun(@(s) s.prof{j}, A, 'UniformOutput', false)'), 1);
                if ax == 1, sel = D(:,2) == 0; else, sel = D(:,1) == 0; end
                v = pr(sel); v = (v - min(v)) / (max(v) - min(v) + eps);
                plot(xs, v, '-o', 'LineWidth', 1.4, 'DisplayName', cfg.propNames{j});
            end
            xlabel(sprintf('shift in %s (px)', char('x' + (ax-1)))); ylabel('mean score, scaled to [0, 1]');
            grid on; xline(0, ':'); if ax == 1, legend('Location', 'south'); end
        end
        exportgraphics(fig, fullfile(cfg.outDir, 'E23_peak_profiles.png'), 'Resolution', 200);
        S = struct(); for j = 1:nM, S.(matlab.lang.makeValidName(cfg.propNames{j})) = mean(cell2mat(arrayfun(@(s) s.prof{j}, A, 'UniformOutput', false)'), 1); end
        S.D = D; save(fullfile(cfg.outDir, 'E23_profiles.mat'), '-struct', 'S');
    else
        fprintf('PART A not run yet\n');
    end

    % ---------- PART B: precision of the registrations of E22 (no new run)
    fprintf('\nP3 - PART B: checkpoint RMSE on the pairs that both criteria register (E22 runs)\n');
    rows = {};
    for s = {'SEN150', 'test120'}
        T = loadRun(fullfile(cfg.e22Dir, ['crit_' s{1}])); if isempty(T), fprintf('  %s: E22 runs not found\n', s{1}); continue; end
        E = vertcat(T.RMSE); S3 = vertcat(T.success) > 0; S5 = vertcat(T.success5) > 0;
        for other = [3 2]                                           % mi, absncc
            for lev = 1:2
                if lev == 1, both = S3(:,4) & S3(:,other); lab = 'SR3'; else, both = S5(:,4) & S5(:,other); lab = 'SR5'; end
                x = E(both,4); y = E(both,other);
                p = NaN; if nnz(both) >= 5, p = signrank(x, y); end
                fprintf('  %-8s both within %s (%3d pairs): median RMSE CMPC %.3f, %s %.3f; CMPC smaller on %d; p = %.4g\n', ...
                    s{1}, lab(3), nnz(both), median(x), cfg.critNames{other}, median(y), nnz(x < y), p);
                rows(end+1,:) = {s{1}, cfg.critNames{other}, lab, nnz(both), median(x), median(y), nnz(x < y), p}; %#ok<AGROW>
            end
        end
    end
    if ~isempty(rows)
        writetable(cell2table(rows, 'VariableNames', {'Set','Other','Level','N','MedianRMSE_CMPC','MedianRMSE_other','CMPCsmaller','p'}), out, 'Sheet', 'B_precision');
    end

    % ---------- PART C: window size in the pipeline
    fprintf('\nP2 - PART C: SR3 (%%) on the 150 SEN1-2 pairs by window, same Stage 4 estimate per window\n');
    fprintf('  %-8s', 'window'); fprintf('%30s', cfg.critNames{:}); fprintf('%14s\n', 'p CMPC vs MI');
    rows = {};
    hs = [cfg.windows 16];
    for h = hs
        if h == 16, d = fullfile(cfg.e22Dir, 'crit_SEN150'); else, d = fullfile(cfg.outDir, sprintf('crit_SEN150_h%d', h)); end
        T = loadRun(d); if isempty(T), fprintf('  h = %d not run yet\n', h); continue; end
        S3 = vertcat(T.success) > 0; E = vertcat(T.RMSE);
        fprintf('  %2dx%-5d', 2*h+1, 2*h+1);
        for j = 1:4, fprintf('%22.1f (%5.2f)', 100*mean(S3(:,j)), median(E(:,j), 'omitnan')); end
        pc = mcnemarExact(S3(:,4), S3(:,3));
        fprintf('%14.4f   n=%d\n', pc, size(S3,1));
        rows(end+1,:) = {2*h+1, size(S3,1), 100*mean(S3(:,1)), 100*mean(S3(:,2)), 100*mean(S3(:,3)), 100*mean(S3(:,4)), pc}; %#ok<AGROW>
    end
    if ~isempty(rows)
        writetable(cell2table(rows, 'VariableNames', {'Window','N','SR3_none','SR3_absNCC','SR3_MI','SR3_CMPC','p_CMPC_vs_MI'}), out, 'Sheet', 'C_window');
    end
    fprintf('  (in brackets: median RMSE in px)\n');

    % ---------- PART D: progressive refinement
    fprintf('\nP4 - PART D: final method vs. A7 (no progressive refinement)\n');
    key = @(T) strcat(T.dataset, '/', T.name);
    sets = {'val2 (100)', fullfile(cfg.outDir, 'val2_FULL'), fullfile(cfg.outDir, 'val2_A7'); ...
            'test120 (120)', cfg.refFull, cfg.refA7};
    poolF = []; poolA = []; rows = {};
    for i = 1:size(sets,1)
        F = loadRun(sets{i,2}); V = loadRun(sets{i,3});
        if isempty(F) || isempty(V), fprintf('  %s not run yet\n', sets{i,1}); continue; end
        [~, ia, ib] = intersect(key(F), key(V)); f3 = F.success(ia) > 0; v3 = V.success(ib) > 0;
        f5 = F.success5(ia) > 0; v5 = V.success5(ib) > 0;
        p3 = mcnemarExact(f3, v3);
        fprintf('  %-14s n=%3d  SR3 %5.1f vs %5.1f  SR5 %5.1f vs %5.1f  NCM %6.1f vs %6.1f  CMR %5.1f vs %5.1f  FULL-only %d, A7-only %d, p(SR3) = %.4f\n', ...
            sets{i,1}, numel(ia), 100*mean(f3), 100*mean(v3), 100*mean(f5), 100*mean(v5), mean(F.NCM(ia)), mean(V.NCM(ib)), ...
            prec(F, ia), prec(V, ib), nnz(f3 & ~v3), nnz(~f3 & v3), p3);
        rows(end+1,:) = {sets{i,1}, numel(ia), 100*mean(f3), 100*mean(v3), 100*mean(f5), 100*mean(v5), nnz(f3 & ~v3), nnz(~f3 & v3), p3}; %#ok<AGROW>
        poolF = [poolF; f3]; poolA = [poolA; v3]; %#ok<AGROW>
    end
    if numel(poolF) > 120
        pp = mcnemarExact(poolF, poolA);
        fprintf('  POOLED (primary)  n=%d  SR3 %5.1f vs %5.1f  FULL-only %d, A7-only %d, exact McNemar p = %.4f\n', ...
            numel(poolF), 100*mean(poolF), 100*mean(poolA), nnz(poolF & ~poolA), nnz(~poolF & poolA), pp);
        rows(end+1,:) = {'pooled', numel(poolF), 100*mean(poolF), 100*mean(poolA), NaN, NaN, nnz(poolF & ~poolA), nnz(~poolF & poolA), pp};
    end
    if ~isempty(rows)
        writetable(cell2table(rows, 'VariableNames', {'Set','N','SR3_FULL','SR3_A7','SR5_FULL','SR5_A7','FULLonly','A7only','p_SR3'}), out, 'Sheet', 'D_refinement');
    end
    fprintf('\nSaved %s and E23_peak_profiles.png\nSend me everything printed above and the figure.\n', out);
end

%% ---------------- helpers --------------------------------------------------
function b = changeOptical(b0, t)
    switch t
        case 1, b = b0;
        case 2, b = 1 - b0;                                    % contrast reversal
        case 3, b = b0 .^ 3;                                   % strong non-linear (invertible) curve
        case 4, lp = imgaussfilt(b0, 4); b = lp - (b0 - lp);   % fine detail inverted, coarse kept
                b = (b - min(b(:))) / (max(b(:)) - min(b(:)) + eps);
    end
end
function a = auc(x, y)
    x = x(~isnan(x)); y = y(~isnan(y));
    if isempty(x) || isempty(y), a = NaN; return; end
    r = tiedrank([x; y]); a = (sum(r(1:numel(x))) - numel(x)*(numel(x)+1)/2) / (numel(x)*numel(y));
end
function I = prep(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    I = im2double(I);
    try, I = adapthisteq(I, 'ClipLimit', 0.02); catch, end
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
function c = prec(T, idx)
    c = NaN; if ismember('precision', T.Properties.VariableNames), c = mean(T.precision(idx), 'omitnan'); end
end
function p = mcnemarExact(a, b)
    n01 = nnz(a & ~b); n10 = nnz(~a & b); n = n01 + n10;
    if n == 0, p = 1; return; end
    p = min(1, 2 * binocdf(min(n01, n10), n, 0.5));
end
