%% E25_final_checks.m  -  last data checks before submission (professor round 4, Reviewer 5)
% =========================================================================
% WHY. The professor asked (24 Dec 2026) about (1) the risk in the tables (low values,
% zeros, CMR, p-values), (2) the risk points of Reviewer 5 (ablation variants that change
% two things, data independence, ground truth, SEN1-2 image size and overlap, metric
% definitions) and (3) the conditions of the propositions. This script answers the points
% that need data. THE METHOD IS FROZEN: nothing here changes a parameter or a component.
% Predictions and decision rules are written to E25_predictions.txt BEFORE the first run,
% and every result is reported, whichever way it goes.
%
% BEFORE RUNNING: functions_E must hold phaseCoherenceRegistrationE11.m,
% phaseCoherenceRegistrationE22.m, fineSimilarity.m, fineSimilarity2.m and
% computeStabilityPhaseCoherence.m (all there since E22/E23). Put this script in
% G:\Revision_Experiments and press Run. Output: ...\Datasets\GT_Evaluation_E25 only.
% Nothing else is changed. Resumable: press Run again and finished pairs are skipped.
%
% PARTS (cfg.mode, run in this order; about 15 h in total)
%  'audit'   : no new runs (~2 min). Table 7 and Table 12 p-values with discordant counts
%              (exact, mid-p and chi-square McNemar), and for every saved run on the 120
%              test pairs and on OSdataset: CMR per pair (as in the tables), pooled CMR,
%              CMR of registered pairs, returned correspondences, pairs without an
%              estimate, success at 1/2/3/5/7/10 px, RMSE over SR3 and over SR5 pairs.
%  'size'    : (~20 min) (a) is SEN1-2 (and every other set) 2x upsampled? Spectral test
%              with a down/up control. (b) Spatial overlap between all images used
%              (validation, test, second validation, E3 set, SEN150, fresh set) by phase
%              correlation, with synthetic-overlap controls. (c) Builds the fresh list.
%  'eqcheck' : (~20 min) conditions of Propositions 1-3. (a) synthetic: C at true points
%              when the optical image is a*W(I)+b (+ noise): rotation, scale, shear,
%              sub-pixel shift, polarity, additive and multiplicative noise. (b) 20 real
%              SEN150 pairs: single-point localization vs the conditioning of Sigma
%              (Eqn. 24), and the error of one affine fit over many refined points.
%  'align'   : (~2.5 h) misalignment of the ORIGINAL (unwarped) pairs: final method and
%              an independent area-based estimate (Mattes mutual information, translation,
%              imregtform), on the 120 test pairs and on the 150 SEN1-2 pairs.
%  'fresh'   : (~1.7 h) 150 NEW SEN1-2 pairs, disjoint by name AND by image content from
%              every pair used before; criteria none/|NCC|/MI/CMPC on the same Stage 4
%              estimate (as E22). Never used for any decision.
%  'split'   : (~3.7 h) variants A5 and A8 of Table 7 split into single changes, 120 test
%              pairs, same warps and seeds as the final method.
%  'sens'    : (~7 h) Fig. 5 repeated with the FINAL configuration on the 30 validation
%              pairs, same grids as the published Fig. 5.
%  'summary' : prints everything, writes Summary_E25.xlsx and Fig5_sensitivity_final.png.
% If you must stop early, the parts already finished are complete and usable.
% Everything printed is also written to GT_Evaluation_E25\E25_log.txt: send me that file.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'));
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E25');
cfg.senSar  = fullfile(cfg.baseDir, '4.SEN1-2', 'test', 'sar');
cfg.senOpt  = fullfile(cfg.baseDir, '4.SEN1-2', 'test', 'opt');
cfg.mode    = {'audit', 'size', 'eqcheck', 'align', 'fresh', 'split', 'sens', 'summary'};
cfg.corrThresh = 3; cfg.srThresh = 3; cfg.nGrid = 10;
cfg.rotDeg = 10; cfg.scale = [0.90 1.10]; cfg.shear = 0.05; cfg.transPx = 20;  % as all earlier sets
cfg.seedFresh = 2032; cfg.nFresh = 150; cfg.pcN = 256; cfg.eqN = 20; cfg.seedEq = 2033;

cfg.final = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3,'fineMode','cmpc','fineHalf',16);
cfg.critModes = {'none', 'absncc', 'mi', 'cmpc'};
cfg.critNames = {'None (Stages 1-4 only)', '|NCC| of intensities', 'Mutual information', 'Cross-modal phase coherence'};
% single changes that split A5 and A8 of Table 7 (everything else as the final method)
cfg.split = {
  'A5a', 'Uniform RANSAC sampling (weighted refit kept)',        struct('useConfidenceSampling', false);
  'A5b', 'Unweighted refit (confidence sampling kept)',          struct('useWeightedRefit', false);
  'A8a', 'No guards in the rough consensus (three candidates kept)', struct('roughGuard', false);
  'A8b', 'One candidate per keypoint (guards kept)',             struct('topK', 1)};
cfg.sens = sensSettings();

if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
diary(fullfile(cfg.outDir, 'E25_log.txt')); diary on;   % everything printed is also saved here
fprintf('E25 started %s\n', datestr(now));
writePredictions(cfg);
for mode = cfg.mode
    t0 = tic;
    switch mode{1}
        case 'audit'
            runAudit(cfg);
        case 'size'
            upsampleCheck(cfg);
            buildFreshList(cfg);
            overlapCheck(cfg);
        case 'eqcheck'
            eqSynthetic(cfg);
            eqReal(cfg);
        case 'align'
            for s = {'test120', 'SEN150'}
                [P, seed] = loadSet(s{1}, cfg);
                alignRun(P, ['align_' s{1}], seed, cfg);
            end
        case 'fresh'
            [P, seed] = loadSet('fresh', cfg);
            prm = cfg.final; prm.fineModes = cfg.critModes;
            runCrit(P, 'crit_fresh', seed, prm, cfg);
        case 'split'
            [P, seed] = loadSet('test120', cfg);
            for v = 1:size(cfg.split, 1)
                runSet(P, ['abl_' cfg.split{v,1}], seed, mergeStruct(cfg.final, cfg.split{v,3}), cfg);
            end
        case 'sens'
            [P, seed] = loadSet('val30', cfg);
            runSet(P, 'sens_FULL', seed, cfg.final, cfg);
            for v = 1:size(cfg.sens, 1)
                runSet(P, ['sens_' cfg.sens{v,1}], seed, mergeStruct(cfg.final, cfg.sens{v,4}), cfg);
            end
        case 'summary'
            summarize(cfg);
    end
    fprintf('--- part ''%s'' finished in %.1f min (%s) ---\n', mode{1}, toc(t0)/60, datestr(now));
end
diary off;

%% ========================================================================
%% SET-UP
%% ========================================================================
function S = sensSettings()
    % the grids of the published Fig. 5; the final value of each parameter is run as sens_FULL
    S = {};
    for v = [0.15 0.5 1.0],    S(end+1,:) = {tagOf('tauW', v), 'tauW', v, struct('tauW', v)}; end %#ok<AGROW>
    for v = [0 0.2 0.5 0.65 0.8 1.0], S(end+1,:) = {tagOf('alpha', v), 'alpha', v, struct('alpha', v, 'beta', 1 - v)}; end %#ok<AGROW>
    for v = [4 6 8 12],        S(end+1,:) = {tagOf('numEigs', v), 'numEigs', v, struct('numEigs', v)}; end %#ok<AGROW>
    for v = [15 45 60],        S(end+1,:) = {tagOf('specSpatialSigma', v), 'specSpatialSigma', v, struct('specSpatialSigma', v)}; end %#ok<AGROW>
    for v = [5 10 20 25],      S(end+1,:) = {tagOf('specMaxNeighbors', v), 'specMaxNeighbors', v, struct('specMaxNeighbors', v)}; end %#ok<AGROW>
    for v = [1.5 2 2.5 4],     S(end+1,:) = {tagOf('inlierThresh', v), 'inlierThresh', v, struct('inlierThresh', v)}; end %#ok<AGROW>
    for v = [3 4],             S(end+1,:) = {tagOf('expandRadius', v), 'expandRadius', v, struct('expandRadius', v)}; end %#ok<AGROW>
    G = {[6 4 3], [5 3 2]};
    for g = 1:numel(G), S(end+1,:) = {['gates_' sprintf('%d', G{g})], 'reanchorThresh', g, struct('reanchorThresh', G{g})}; end %#ok<AGROW>
end
function t = tagOf(name, v)
    t = [name '_' strrep(sprintf('%g', v), '.', 'p')];
end

function writePredictions(cfg)
    f = fullfile(cfg.outDir, 'E25_predictions.txt');
    if exist(f, 'file'), return; end                     % written once, before the first run
    fid = fopen(f, 'w');
    fprintf(fid, 'E25 predictions and decision rules, written %s, before any E25 result existed.\n', datestr(now));
    fprintf(fid, 'METHOD: frozen. No E25 result changes a parameter or a component.\n');
    fprintf(fid, 'size   : a set is called 2x upsampled if the median ratio rho = Ehf(I)/Ehf(up2(down2(I))) is below 1.5,\n');
    fprintf(fid, '         native if above 3, otherwise inconclusive (Ehf = share of spectral power at 0.25-0.5 cycles/px).\n');
    fprintf(fid, '         Nearest-neighbour upsampling if the share of equal 2x2 blocks exceeds 0.5.\n');
    fprintf(fid, 'overlap: two images overlap if their phase-correlation peak exceeds tau = 0.5 x median peak of synthetic\n');
    fprintf(fid, '         10%%-overlap controls (and at least 3 x the median peak of one image against all others). Every flagged pair is\n');
    fprintf(fid, '         reported; no earlier result is removed or recomputed.\n');
    fprintf(fid, 'align  : the offset of an original pair is counted only if the final method and the MI estimate agree within\n');
    fprintf(fid, '         1 px. The term exact ground truth is not used in the revised paper; the SEN1-2 reference is described\n');
    fprintf(fid, '         by the measured median and 90th percentile of these offsets.\n');
    fprintf(fid, 'fresh  : P1 (primary, single test, not adjusted): Stage 5 with CMPC raises SR3 over no fine alignment\n');
    fprintf(fid, '         (exact McNemar, two-sided, 0.05). P2: CMPC and MI do not differ significantly. P3: CMPC registers at\n');
    fprintf(fid, '         least as many pairs as |NCC|. P2 and P3 with Holm adjustment over the three comparisons with CMPC.\n');
    fprintf(fid, 'split  : no direction predicted. The four single-change variants are added to Table 7; Holm adjustment over\n');
    fprintf(fid, '         all 13 comparisons with FULL.\n');
    fprintf(fid, 'sens   : no parameter is changed whatever the result; Fig. 5 is replaced by the final-configuration sweeps.\n');
    fprintf(fid, 'All results are reported whichever way they go.\n');
    fclose(fid);
end

function [P, seed] = loadSet(name, cfg)
    switch name
        case 'test120'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat')); P = S.P(strcmp({S.P.split}, 'test')); seed = 2026;
        case 'val30'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat')); P = S.P(~strcmp({S.P.split}, 'test')); seed = 2026;
        case 'val2'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat')); P = S.P; seed = 2026;
        case 'large'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E3', 'PairList_large.mat')); P = S.P; seed = 2028;
        case 'SEN150'
            S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E12', 'PairListSEN.mat')); P = S.P; seed = 2030;
        case 'fresh'
            P = buildFreshList(cfg); seed = cfg.seedFresh;
    end
    P = P(:)';
end

function s = mergeStruct(a, b)
    s = a; f = fieldnames(b);
    for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

%% ========================================================================
%% PART 'audit'  -  p-values with discordant counts, metric definitions (no runs)
%% ========================================================================
function runAudit(cfg)
    out = fullfile(cfg.outDir, 'Audit_E25.xlsx'); if exist(out, 'file'), delete(out); end
    R = table7(cfg, true);
    if ~isempty(R), writetable(R, out, 'Sheet', 'table7'); end
    % Table 12: final method vs without Stage 5 on OSdataset
    A = loadRunR(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'os_Proposed'));
    B = loadRunR(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'os_Abl-noFine'));
    if ~isempty(A) && ~isempty(B)
        [~, ia, ib] = intersect(keyOf(A), keyOf(B));
        [p3, a3, b3, m3, c3] = mcn(A.success(ia), B.success(ib));
        [p5, a5, b5] = mcn(A.success5(ia), B.success5(ib));
        fprintf('\nTABLE 12, OSdataset (%d pairs): final %.1f / %.1f vs without Stage 5 %.1f / %.1f (SR3 / SR5)\n', numel(ia), ...
            100*mean(A.success(ia)), 100*mean(A.success5(ia)), 100*mean(B.success(ib)), 100*mean(B.success5(ib)));
        fprintf('  SR3: final-only %d, without-only %d, exact p = %.4f (mid-p %.4f, chi2-cc %.4f); SR5: %d / %d, p = %.4f\n', ...
            a3, b3, p3, m3, c3, a5, b5, p5);
    end
    M = metricAudit(cfg);
    if ~isempty(M), writetable(M, out, 'Sheet', 'metrics'); end
    fprintf('Saved %s\n', out);
end

function R = table7(cfg, verbose)
    F = loadRunR(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed'));
    R = table();
    if isempty(F), fprintf('FULL reference not found\n'); return; end
    e22 = fullfile(cfg.baseDir, 'GT_Evaluation_E22');
    L = {'A1', 'Coherence maxima instead of Harris keypoints',      fullfile(e22, 'abl_A1');
         'A2', 'Uniform instead of coherence weights',              fullfile(e22, 'abl_A2');
         'A3', 'MIM only (no spectral signature)',                  fullfile(e22, 'abl_A3');
         'A4', 'Spectral signature only (no MIM)',                  fullfile(e22, 'abl_A4');
         'A5', 'Plain RANSAC, unweighted refit',                    fullfile(e22, 'abl_A5');
         'A6', 'No guided expansion',                               fullfile(e22, 'abl_A6');
         'A7', 'No progressive descriptor refinement',              fullfile(e22, 'abl_A7');
         'A8', 'Single rough consensus (no guards, one candidate)', fullfile(e22, 'abl_A8');
         'A9', 'No fine alignment (Stage 5 removed)',               fullfile(cfg.baseDir, 'GT_Evaluation_E9', 'test_top3_guard')};
    for v = 1:size(cfg.split, 1)
        L(end+1,:) = {cfg.split{v,1}, cfg.split{v,2}, fullfile(cfg.outDir, ['abl_' cfg.split{v,1}])}; %#ok<AGROW>
    end
    rows = {};
    for v = 1:size(L, 1)
        T = loadRunR(L{v,3}); if isempty(T), continue; end
        [~, ia, ib] = intersect(keyOf(T), keyOf(F));
        [p3, nF3, nV3, pm3, pc3] = mcn(F.success(ib), T.success(ia));
        [p5, nF5, nV5] = mcn(F.success5(ib), T.success5(ia));
        pN = NaN; if ~strcmp(L{v,1}, 'A9'), pN = signrank(T.NCM(ia), F.NCM(ib)); end
        rows(end+1,:) = {L{v,1}, L{v,2}, numel(ia), 100*mean(T.success(ia)), 100*mean(T.success5(ia)), mean(T.NCM(ia)), ...
            mean(T.precision(ia), 'omitnan'), cmrPooled(T(ia,:)), nF3, nV3, p3, pm3, pc3, nF5, nV5, p5, pN}; %#ok<AGROW>
    end
    if isempty(rows), return; end
    R = cell2table(rows, 'VariableNames', {'Variant','Change','N','SR3','SR5','NCM','CMR_perPair','CMR_pooled', ...
        'FULLonly3','VARonly3','p3_exact','p3_midp','p3_chi2cc','FULLonly5','VARonly5','p5_exact','p_NCM'});
    R.Holm3 = holm(R.p3_exact);
    if verbose
        fprintf('\nTABLE 7 recount: FULL SR3 %.1f, SR5 %.1f, NCM %.1f, CMR %.1f (per pair) / %.1f (pooled), n = %d\n', ...
            100*mean(F.success), 100*mean(F.success5), mean(F.NCM), mean(F.precision, 'omitnan'), cmrPooled(F), height(F));
        fprintf('%-4s %-50s %5s %5s %6s %5s %5s | %3s %3s %8s %8s %8s %8s | %3s %3s %8s %8s\n', 'Var', 'Change', 'SR3', 'SR5', ...
            'NCM', 'CMR', 'CMRp', 'F+', 'V+', 'p_exact', 'p_midp', 'p_chi2', 'Holm', 'F+', 'V+', 'p5', 'p_NCM');
        for i = 1:height(R)
            fprintf('%-4s %-50s %5.1f %5.1f %6.1f %5.1f %5.1f | %3d %3d %8.4f %8.4f %8.4f %8.4f | %3d %3d %8.4f %8.4f\n', ...
                R.Variant{i}, R.Change{i}, R.SR3(i), R.SR5(i), R.NCM(i), R.CMR_perPair(i), R.CMR_pooled(i), R.FULLonly3(i), ...
                R.VARonly3(i), R.p3_exact(i), R.p3_midp(i), R.p3_chi2cc(i), R.Holm3(i), R.FULLonly5(i), R.VARonly5(i), R.p5_exact(i), R.p_NCM(i));
        end
        fprintf('F+ = pairs registered by FULL only, V+ = by the variant only. Exact p = 2*binocdf(min(F+,V+), F+ + V+, 0.5).\n');
        fprintf('Holm over the %d comparisons listed.\n', height(R));
    end
end

function M = metricAudit(cfg)
    roots = {'GT_Evaluation', 'GT_Evaluation_E9', 'GT_Evaluation_E10', 'GT_Evaluation_E22'};
    refT = loadRunR(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed'));
    refO = loadRunR(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'os_Proposed'));
    th = [1 2 3 5 7 10]; rows = {};
    for r = 1:numel(roots)
        D = dir(fullfile(cfg.baseDir, roots{r})); D = D([D.isdir] & ~startsWith({D.name}, '.'));
        for k = 1:numel(D)
            if numel(dir(fullfile(D(k).folder, D(k).name, '*.mat'))) < 100, continue; end
            T = loadRunR(fullfile(D(k).folder, D(k).name)); if isempty(T), continue; end
            sname = '';
            [~, ia] = intersect(keyOf(T), keyOf(refT));
            if numel(ia) >= 100, sname = 'test120'; T = T(ia,:);
            elseif ~isempty(refO)
                [~, ia] = intersect(keyOf(T), keyOf(refO));
                if numel(ia) >= 400, sname = 'os424'; T = T(ia,:); end
            end
            if isempty(sname), continue; end
            e = T.RMSE; e(isnan(e)) = Inf; s3 = e < 3; s5 = e < 5;
            nf = T.nFinal;
            miss = isnan(nf) & T.precision > 0; nf(miss) = 100 * T.NCM(miss) ./ T.precision(miss);   % recover if not stored
            sr = arrayfun(@(t) 100*mean(e < t), th);
            rows(end+1,:) = [{sname, [roots{r} '\' D(k).name], height(T), 100*mean(T.success > 0)}, num2cell(sr), ...
                {nnz(isinf(e)), nnz(nf == 0), mean(nf, 'omitnan'), mean(T.NCM), mean(T.precision, 'omitnan'), ...
                100*sum(T.NCM)/max(sum(nf, 'omitnan'), 1), mean(T.precision(s3), 'omitnan'), mean(T.precision(nf > 0), 'omitnan'), ...
                mean(e(s3)), mean(e(s5)), median(T.RMSE, 'omitnan')}]; %#ok<AGROW>
        end
    end
    M = table();
    if isempty(rows), return; end
    M = cell2table(rows, 'VariableNames', [{'Set','Run','N','SR3_stored'}, arrayfun(@(t) sprintf('SR_%gpx', t), th, 'UniformOutput', false), ...
        {'NoEstimate','NoCorrespondence','Returned','NCM','CMR_perPair','CMR_pooled','CMR_registered','CMR_withOutput', ...
         'RMSE_overSR3','RMSE_overSR5','MedianRMSE_withEstimate'}]);
    M = sortrows(M, {'Set', 'SR_3px'}, {'ascend', 'descend'});
    fprintf('\nMETRIC AUDIT (every saved run on the 120 test pairs and on OSdataset)\n');
    fprintf('%-7s %-46s %4s %5s | %5s %5s %5s %5s %5s %5s | %4s %4s %7s %7s %6s %6s %6s %6s | %5s %5s\n', 'Set', 'Run', 'N', 'SR3s', ...
        'SR1', 'SR2', 'SR3', 'SR5', 'SR7', 'SR10', 'noE', 'noC', 'Return', 'NCM', 'CMRpp', 'CMRpo', 'CMRreg', 'CMRout', 'RMSE3', 'RMSE5');
    for i = 1:height(M)
        fprintf('%-7s %-46s %4d %5.1f | %5.1f %5.1f %5.1f %5.1f %5.1f %5.1f | %4d %4d %7.1f %7.1f %6.1f %6.1f %6.1f %6.1f | %5.2f %5.2f\n', ...
            M.Set{i}, M.Run{i}, M.N(i), M.SR3_stored(i), M.SR_1px(i), M.SR_2px(i), M.SR_3px(i), M.SR_5px(i), M.SR_7px(i), M.SR_10px(i), ...
            M.NoEstimate(i), M.NoCorrespondence(i), M.Returned(i), M.NCM(i), M.CMR_perPair(i), M.CMR_pooled(i), ...
            M.CMR_registered(i), M.CMR_withOutput(i), M.RMSE_overSR3(i), M.RMSE_overSR5(i));
    end
    fprintf('CMRpp = mean over pairs of NCM/returned (pairs without output count 0, as in the tables); CMRpo = sum NCM / sum returned;\n');
    fprintf('CMRreg = mean over SR3 pairs; CMRout = mean over pairs with output; noE = pairs without estimate; noC = pairs without correspondences.\n');
end

function c = cmrPooled(T)
    nf = T.nFinal; miss = isnan(nf) & T.precision > 0; nf(miss) = 100 * T.NCM(miss) ./ T.precision(miss);
    c = 100 * sum(T.NCM) / max(sum(nf, 'omitnan'), 1);
end

%% ========================================================================
%% PART 'size'  -  upsampling test, overlap test, fresh list
%% ========================================================================
function upsampleCheck(cfg)
    f = fullfile(cfg.outDir, 'size_upsampling.mat');
    if exist(f, 'file'), return; end
    S = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat')); P = S.P(:)';
    ds = unique({P.dataset});
    lists = {};
    for d = 1:numel(ds), lists(end+1,:) = {ds{d}, P(strcmp({P.dataset}, ds{d}))}; end %#ok<AGROW>
    fo = fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'PairListOS.mat');
    if exist(fo, 'file'), So = load(fo); lists(end+1,:) = {'OSdataset', So.P(1:min(30, numel(So.P)))}; end
    rows = {};
    fprintf('\n=== upsampling test ===\n');
    for d = 1:size(lists, 1)
        Q = lists{d,2};
        for mo = {'opt', 'sar'}
            E = nan(numel(Q),1); Rh = E; NN = E; sz = zeros(numel(Q),2);
            for k = 1:numel(Q)
                try
                    I = grayD(imread(Q(k).(mo{1}))); [h, w] = size(I); sz(k,:) = [h w];
                    c = imresize(imresize(I, 0.5, 'bicubic'), [h w], 'bicubic');
                    E(k) = hfShare(I); Rh(k) = E(k) / max(hfShare(c), 1e-12); NN(k) = nnFrac(I);
                catch ME
                    fprintf('  [ERR] %s: %s\n', Q(k).name, ME.message);
                end
            end
            rho = median(Rh, 'omitnan');
            if rho < 1.5, cls = '2x UPSAMPLED'; elseif rho > 3, cls = 'native'; else, cls = 'inconclusive'; end
            if median(NN, 'omitnan') > 0.5, cls = [cls ' (nearest-neighbour blocks)']; end
            usz = unique(sz(all(sz > 0, 2), :), 'rows');
            szs = strjoin(arrayfun(@(i) sprintf('%dx%d', usz(i,1), usz(i,2)), 1:size(usz,1), 'UniformOutput', false), ', ');
            rows(end+1,:) = {lists{d,1}, mo{1}, numel(Q), szs, median(E, 'omitnan'), rho, pct(Rh, 10), pct(Rh, 90), median(NN, 'omitnan'), cls}; %#ok<AGROW>
            fprintf('  %-16s %-3s n=%2d size %-10s Ehf %.4f  rho median %.2f (10-90%%: %.2f-%.2f)  NN %.2f  -> %s\n', lists{d,1}, mo{1}, ...
                numel(Q), szs, median(E, 'omitnan'), rho, pct(Rh, 10), pct(Rh, 90), median(NN, 'omitnan'), cls);
        end
    end
    U = cell2table(rows, 'VariableNames', {'Dataset','Modality','N','Size','Ehf','rho','rho_p10','rho_p90','NNblocks','Class'});
    save(f, 'U');
end

function e = hfShare(I)
    % share of the spectral power at 0.25-0.5 cycles/px among 0.02-0.5 cycles/px (Hann window)
    I = I - mean(I(:)); [h, w] = size(I);
    W = hannw(h) * hannw(w)';
    F = fftshift(abs(fft2(I .* W)).^2);
    [fx, fy] = meshgrid(((0:w-1) - floor(w/2)) / w, ((0:h-1) - floor(h/2)) / h);
    r = hypot(fx, fy);
    e = sum(F(r > 0.25 & r <= 0.5)) / sum(F(r > 0.02 & r <= 0.5));
end
function w = hannw(n)
    w = 0.5 - 0.5 * cos(2*pi*(0:n-1)' / (n-1));
end
function f = nnFrac(I)
    % largest share (over the four 2x2 phases) of 2x2 blocks with four equal pixels
    q = round(I * 255); f = 0;
    for oy = 0:1
        for ox = 0:1
            B = q(1+oy:end, 1+ox:end); hh = 2*floor(size(B,1)/2); ww = 2*floor(size(B,2)/2); B = B(1:hh, 1:ww);
            a = B(1:2:end,1:2:end); b = B(1:2:end,2:2:end); c = B(2:2:end,1:2:end); d = B(2:2:end,2:2:end);
            f = max(f, mean(a(:) == b(:) & a(:) == c(:) & a(:) == d(:)));
        end
    end
end
function I = grayD(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    I = im2double(I);
end

function z = pcSpec(I, N)
    % whitened, Tukey-windowed spectrum for phase correlation at N x N, restricted to
    % 0.01-0.30 cycles/px (suppresses compression blocks, speckle and upsampling residue);
    % scaled so that an image correlated with itself gives a peak of exactly 1
    I = grayD(I); if ~isequal(size(I), [N N]), I = imresize(I, [N N]); end
    W = tukeyw(N, 0.1) * tukeyw(N, 0.1)';
    z = fft2((I - mean(I(:))) .* W); z = z ./ (abs(z) + eps);
    f = [0:ceil(N/2)-1, -floor(N/2):-1] / N; [fx, fy] = meshgrid(f, f); r = hypot(fx, fy);
    msk = r > 0.01 & r < 0.30;
    z = single(z .* msk * sqrt(N^2 / nnz(msk)));
end
function w = tukeyw(n, r)
    x = (0:n-1)' / (n-1); w = ones(n,1);
    i1 = x < r/2; i2 = x > 1 - r/2;
    w(i1) = 0.5 * (1 + cos(2*pi/r * (x(i1) - r/2)));
    w(i2) = 0.5 * (1 + cos(2*pi/r * (x(i2) - 1 + r/2)));
end
function [pk, dx, dy] = pcPeaks(z, Z)
    % phase-correlation peak of spectrum z against every page of Z
    N = size(Z,1); m = size(Z,3); pk = zeros(m,1); dx = pk; dy = pk;
    if m == 0, return; end
    Rr = real(ifft2(z .* conj(Z)));
    [pk, idx] = max(reshape(Rr, N*N, m), [], 1); pk = double(pk(:));
    [iy, ix] = ind2sub([N N], idx(:)); dy = iy - 1; dx = ix - 1;
    dy(dy > N/2) = dy(dy > N/2) - N; dx(dx > N/2) = dx(dx > N/2) - N;
end
function [tau, ctl] = pcThreshold(Ilist, N, zAll)
    % synthetic overlap controls from unrelated images: a shares a strip of width frac*N with b
    fr = [0.10 0.25 0.50]; ctl = nan(numel(Ilist)-1, numel(fr));
    for i = 1:numel(Ilist)-1
        a = Ilist{i}; b = Ilist{i+1};
        for j = 1:numel(fr)
            s = round((1 - fr(j)) * N); b2 = b; b2(:, 1:N-s) = a(:, s+1:N);
            ctl(i,j) = pcPeaks(pcSpec(a, N), pcSpec(b2, N));
        end
    end
    base = 0;
    if nargin > 2 && size(zAll,3) > 2
        pk = pcPeaks(zAll(:,:,1), zAll(:,:,2:end)); base = 3 * median(pk);
    end
    tau = max(0.5 * median(ctl(:,1)), base);
end

function P = buildFreshList(cfg)
    f = fullfile(cfg.outDir, 'PairListFresh.mat');
    if exist(f, 'file'), S = load(f); P = S.P; return; end
    N = cfg.pcN;
    sf = listImgs(cfg.senSar); of = listImgs(cfg.senOpt);
    [~, sn] = cellfun(@fileparts, {sf.name}, 'UniformOutput', false);
    [~, on] = cellfun(@fileparts, {of.name}, 'UniformOutput', false);
    [common, is, io] = intersect(sn, on, 'stable');
    U = usedSEN(cfg);                                         % every SEN1-2 pair used before
    fprintf('\n=== fresh SEN1-2 list: %d pairs in the test folder, %d used before ===\n', numel(common), numel(U.name));
    Zu = complex(zeros(N, N, numel(U.opt), 'single')); Il = cell(min(21, numel(U.opt)), 1);
    for k = 1:numel(U.opt)
        I = imread(U.opt{k}); Zu(:,:,k) = pcSpec(I, N);
        if k <= numel(Il), Il{k} = imresize(grayD(I), [N N]); end
    end
    tau = pcThreshold(Il, N, Zu);
    cand = find(~ismember(common, U.name));
    rng(cfg.seedFresh, 'twister'); cand = cand(randperm(numel(cand)));
    acc = []; Za = complex(zeros(N, N, 0, 'single')); rej = 0;
    for c = cand(:)'
        z = pcSpec(imread(fullfile(of(io(c)).folder, of(io(c)).name)), N);
        pk = max([0; pcPeaks(z, Zu); pcPeaks(z, Za)]);
        if pk >= tau, rej = rej + 1; continue; end
        acc(end+1) = c; Za(:,:,end+1) = z; %#ok<AGROW>
        if numel(acc) == cfg.nFresh, break; end
    end
    rng(cfg.seedFresh + 1, 'twister');
    P = struct('dataset',{},'name',{},'sar',{},'opt',{},'split',{},'A',{});
    for j = 1:numel(acc)
        q = acc(j);
        P(j).dataset = '4.SEN1-2'; P(j).name = common{q};
        P(j).sar = fullfile(sf(is(q)).folder, sf(is(q)).name);
        P(j).opt = fullfile(of(io(q)).folder, of(io(q)).name);
        P(j).split = 'fresh'; P(j).A = randomAffine(cfg);
    end
    fprintf('  %d fresh pairs accepted, %d candidates rejected because they overlap a used image (tau = %.3f)\n', numel(P), rej, tau);
    save(f, 'P', 'tau', 'rej');
end

function U = usedSEN(cfg)
    files = {fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'), fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat'), ...
             fullfile(cfg.baseDir, 'GT_Evaluation_E3', 'PairList_large.mat'), fullfile(cfg.baseDir, 'GT_Evaluation_E12', 'PairListSEN.mat')};
    U.name = {}; U.opt = {};
    for i = 1:numel(files)
        if ~exist(files{i}, 'file'), continue; end
        S = load(files{i}); Q = S.P(strcmp({S.P.dataset}, '4.SEN1-2'));
        U.name = [U.name, {Q.name}]; U.opt = [U.opt, {Q.opt}];
    end
    [U.name, iu] = unique(U.name, 'stable'); U.opt = U.opt(iu);
end

function overlapCheck(cfg)
    f = fullfile(cfg.outDir, 'size_overlap.mat');
    if exist(f, 'file'), return; end
    N = cfg.pcN;
    src = {'GT_Evaluation\PairList.mat', 'GT_Evaluation_Val2\PairList2.mat', 'GT_Evaluation_E3\PairList_large.mat', ...
           'GT_Evaluation_E12\PairListSEN.mat', 'GT_Evaluation_E25\PairListFresh.mat'};
    lab = {'', 'val2', 'large', 'SEN150', 'fresh'};
    A = struct('dataset', {}, 'set', {}, 'name', {}, 'opt', {});
    for i = 1:numel(src)
        fn = fullfile(cfg.baseDir, src{i}); if ~exist(fn, 'file'), continue; end
        S = load(fn); Q = S.P(:)';
        for k = 1:numel(Q)
            s = lab{i}; if isempty(s), s = Q(k).split; end
            A(end+1) = struct('dataset', Q(k).dataset, 'set', s, 'name', Q(k).name, 'opt', Q(k).opt); %#ok<AGROW>
        end
    end
    ds = unique({A.dataset}); Fl = {}; Cs = {}; Ctl = {};
    fprintf('\n=== spatial overlap (phase correlation of the optical images, %d x %d) ===\n', N, N);
    for d = 1:numel(ds)
        B = A(strcmp({A.dataset}, ds{d})); [~, iu] = unique({B.opt}, 'stable'); B = B(iu); m = numel(B);
        Z = complex(zeros(N, N, m, 'single')); Il = cell(min(21, m), 1); sc = ones(m,1);
        for k = 1:m
            I = imread(B(k).opt); sc(k) = size(I,2) / N; Z(:,:,k) = pcSpec(I, N);
            if k <= numel(Il), Il{k} = imresize(grayD(I), [N N]); end
        end
        [tau, ctl] = pcThreshold(Il, N, Z);
        allPk = []; nFl = 0;
        for i = 1:m-1
            [pk, dx, dy] = pcPeaks(Z(:,:,i), Z(:,:,i+1:m)); allPk = [allPk; pk]; %#ok<AGROW>
            for j = find(pk >= tau)'
                jj = i + j; nFl = nFl + 1;
                Fl(end+1,:) = {ds{d}, B(i).set, B(i).name, B(jj).set, B(jj).name, pk(j), dx(j)*sc(i), dy(j)*sc(i), ...
                    (1 - abs(dx(j))/N) * (1 - abs(dy(j))/N)}; %#ok<AGROW>
            end
        end
        Ctl(end+1,:) = {ds{d}, m, median(ctl(:,1)), median(ctl(:,2)), median(ctl(:,3)), median(allPk), pct(allPk, 99.9), max(allPk), tau, nFl}; %#ok<AGROW>
        fprintf('  %-16s %3d images, %6d comparisons; controls 10/25/50%% overlap: %.3f / %.3f / %.3f; all pairs median %.4f, 99.9%% %.4f, max %.3f; tau %.3f -> %d flagged\n', ...
            ds{d}, m, numel(allPk), median(ctl(:,1)), median(ctl(:,2)), median(ctl(:,3)), median(allPk), pct(allPk, 99.9), max(allPk), tau, nFl);
        sets = unique({B.set});
        for a = 1:numel(sets)
            for b = a:numel(sets)
                if isempty(Fl), n = 0; else
                    w = strcmp(Fl(:,1), ds{d}) & ((strcmp(Fl(:,2), sets{a}) & strcmp(Fl(:,4), sets{b})) | (strcmp(Fl(:,2), sets{b}) & strcmp(Fl(:,4), sets{a})));
                    n = nnz(w);
                end
                Cs(end+1,:) = {ds{d}, sets{a}, sets{b}, nnz(strcmp({B.set}, sets{a})), nnz(strcmp({B.set}, sets{b})), n}; %#ok<AGROW>
            end
        end
    end
    if isempty(Fl), Fl = cell(0, 9); end
    Flag = cell2table(Fl, 'VariableNames', {'Dataset','Set1','Name1','Set2','Name2','Peak','dx','dy','OverlapFraction'});
    Cross = cell2table(Cs, 'VariableNames', {'Dataset','SetA','SetB','nA','nB','OverlappingPairs'});
    Controls = cell2table(Ctl, 'VariableNames', {'Dataset','Images','Ctrl10','Ctrl25','Ctrl50','MedianPeak','P999Peak','MaxPeak','Tau','Flagged'});
    save(f, 'Flag', 'Cross', 'Controls');
    if height(Flag) > 0, saveOverlapMontage(cfg, Flag, A); end
end

function saveOverlapMontage(cfg, Flag, A)
    % optical images of the (up to) 8 strongest flagged pairs, side by side, for a visual check
    [~, o] = sort(Flag.Peak, 'descend'); o = o(1:min(8, numel(o))); tiles = {};
    for i = o'
        p1 = A(strcmp({A.name}, Flag.Name1{i}) & strcmp({A.dataset}, Flag.Dataset{i})); p2 = A(strcmp({A.name}, Flag.Name2{i}) & strcmp({A.dataset}, Flag.Dataset{i}));
        if isempty(p1) || isempty(p2), continue; end
        a = imresize(grayD(imread(p1(1).opt)), [200 200]); b = imresize(grayD(imread(p2(1).opt)), [200 200]);
        tiles{end+1} = [a, ones(200, 6), b]; %#ok<AGROW>
    end
    if isempty(tiles), return; end
    M = []; for i = 1:numel(tiles), M = [M; tiles{i}; ones(6, size(tiles{i},2))]; end %#ok<AGROW>
    imwrite(M, fullfile(cfg.outDir, 'overlap_top_pairs.png'));
end

%% ========================================================================
%% PART 'eqcheck'  -  conditions of Propositions 1-3
%% ========================================================================
function eqSynthetic(cfg)
    f = fullfile(cfg.outDir, 'eq_synthetic.mat');
    if exist(f, 'file'), return; end
    p = cfg.final; [P, ~] = loadSet('SEN150', cfg); P = P(round(linspace(1, numel(P), cfg.eqN)));
    C = eqConditions();
    nC = size(C, 1); Ct = cell(nC, 1); Cw = cell(nC, 1); dPol = zeros(nC, 1); chk = NaN;
    fprintf('\n=== Proposition 1: synthetic optical image a*W(I)+b (+noise), %d images ===\n', numel(P));
    for k = 1:numel(P)
        t0 = tic;
        I = prep(imread(P(k).opt)); [h, w] = size(I); c = [(w+1)/2; (h+1)/2];
        EOI = lgEO(I, p);
        if k == 1                                            % the local filter bank must equal the method's
            [~,~,~,~,EOm] = computeStabilityPhaseCoherence(I, p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            chk = max(cellfun(@(a, b) max(abs(a(:) - b(:))) / max(abs(b(:))), EOI(:), EOm(:)));
        end
        g = detectHarrisFeatures(im2uint8(I), 'MinQuality', 0.0001); pts = double(g.selectStrongest(3000).Location);
        pts = pts(hypot(pts(:,1) - c(1), pts(:,2) - c(2)) < 0.33 * min(h, w), :);
        if size(pts,1) > 100, pts = pts(round(linspace(1, size(pts,1), 100)), :); end
        rng(cfg.seedEq + k, 'twister'); ang = 2*pi*rand(size(pts,1),1); rad = 30 + 30*rand(size(pts,1),1);
        off = [cos(ang) sin(ang)] .* rad;
        for j = 1:nC
            [L, t, a, b, sig, looks] = deal(C{j,2}, C{j,3}, C{j,4}, C{j,5}, C{j,6}, C{j,7});
            A = [L, c - L*c + t; 0 0 1];                     % SAR point p -> optical point q = A*p
            J0 = imwarp(I, affinetform2d(A), 'cubic', 'OutputView', imref2d([h w]), 'FillValues', 0);
            rng(cfg.seedEq + 100*k + j, 'twister');
            if looks > 0
                J = a * J0 .* gamrnd(looks, 1/looks, size(J0)) + b;
            else
                J = a * J0 + b + sig * std(I(:)) * randn(size(J0));
            end
            q = (L * pts' + A(1:2,3))'; qw = q + off;
            qw(:,1) = min(max(qw(:,1), 25), w-25); qw(:,2) = min(max(qw(:,2), 25), h-25);
            EOJ = lgEO(J, p);
            Ct{j}(:,k) = padTo(fineSimilarity2('cmpc', pts, q,  L, 16, 0, I, J, [], [], EOI, EOJ), 100);
            Cw{j}(:,k) = padTo(fineSimilarity2('cmpc', pts, qw, L, 16, 0, I, J, [], [], EOI, EOJ), 100);
            if C{j,8}                                        % polarity check: same condition with -a
                rng(cfg.seedEq + 100*k + j, 'twister');
                if looks > 0, J2 = -a * J0 .* gamrnd(looks, 1/looks, size(J0)) + b; else, J2 = -a * J0 + b + sig * std(I(:)) * randn(size(J0)); end
                c2 = fineSimilarity2('cmpc', pts, q, L, 16, 0, I, J2, [], [], EOI, lgEO(J2, p));
                dPol(j) = max(dPol(j), max(abs(c2 - Ct{j}(1:numel(c2),k))));
            end
        end
        fprintf('  image %2d / %d done (%.0f s)\n', k, numel(P), toc(t0));
    end
    rows = cell(nC, 8);
    for j = 1:nC
        x = Ct{j}(:); y = Cw{j}(:); x = x(~isnan(x)); y = y(~isnan(y));
        rows(j,:) = {C{j,1}, mean(x), pct(x, 10), min(x), mean(y), aucMW(x, y), dPol(j), numel(x)};
    end
    Syn = cell2table(rows, 'VariableNames', {'Condition','MeanC_true','P10_true','Min_true','MeanC_wrong','AUC','MaxPolarityDiff','N'});
    save(f, 'Syn', 'chk');
end

function C = eqConditions()
    % name, L, t, a, b, sigma (x std(I), additive), speckle looks (0 = none), polarity check
    R = @(d) [cosd(d) -sind(d); sind(d) cosd(d)]; E = eye(2); z = [0; 0];
    C = {'identity (a=-1.7, b=0.3)',  E,               z,         -1.7, 0.3, 0, 0, true;
         'sub-pixel shift (0.5, 0.3)', E,               [0.5;0.3], -1.7, 0.3, 0, 0, true;
         'rotation 2.5 deg',          R(2.5),           z,         -1.7, 0.3, 0, 0, true;
         'rotation 5 deg',            R(5),             z,         -1.7, 0.3, 0, 0, true;
         'rotation 7.5 deg',          R(7.5),           z,         -1.7, 0.3, 0, 0, true;
         'rotation 10 deg',           R(10),            z,         -1.7, 0.3, 0, 0, true;
         'scale 0.90',                0.90*E,           z,         -1.7, 0.3, 0, 0, true;
         'scale 0.95',                0.95*E,           z,         -1.7, 0.3, 0, 0, true;
         'scale 1.05',                1.05*E,           z,         -1.7, 0.3, 0, 0, true;
         'scale 1.10',                1.10*E,           z,         -1.7, 0.3, 0, 0, true;
         'shear 0.05',                [1 0.05; 0 1],    z,         -1.7, 0.3, 0, 0, true;
         'rot 10 + scale 1.1 + shear 0.05', 1.1*R(10)*[1 0.05; 0 1], [0.5;0.3], -1.7, 0.3, 0, 0, true};
    for s = [0.25 0.5 1 2 4]                                 % noise curve, a = 1 (SNR = 1/s)
        C(end+1,:) = {sprintf('additive noise sigma=%.2f std, a=1', s), E, z, 1, 0, s, 0, false}; %#ok<AGROW>
    end
    for a = [-2 -1 -0.5 0.5 1 2]                             % fixed noise power: C depends on |a|
        C(end+1,:) = {sprintf('fixed noise sigma=0.5 std, a=%+.1f', a), E, z, a, 0.3, 0.5, 0, false}; %#ok<AGROW>
    end
    for a = [-2 -1 -0.5 0.5 1 2]                             % fixed SNR: noise scaled with |a|
        C(end+1,:) = {sprintf('fixed SNR sigma=0.5|a| std, a=%+.1f', a), E, z, a, 0.3, 0.5*abs(a), 0, false}; %#ok<AGROW>
    end
    for a = [-2 -1 -0.5 0.5 1 2]                             % multiplicative speckle, 4 looks
        C(end+1,:) = {sprintf('speckle 4 looks, a=%+.1f', a), E, z, a, 0.3, 0, 4, false}; %#ok<AGROW>
    end
end

function v = padTo(x, n)
    v = nan(n,1); v(1:min(n, numel(x))) = x(1:min(n, numel(x)));
end

function eqReal(cfg)
    f = fullfile(cfg.outDir, 'eq_real.mat');
    if exist(f, 'file'), return; end
    p = cfg.final; [P, ~] = loadSet('SEN150', cfg); P = P(round(linspace(1, numel(P), cfg.eqN)));
    h = 16; R = 3; X = []; Fit = nan(numel(P), 5);
    fprintf('\n=== Propositions 2-3 on real pairs: single points vs one affine fit (%d SEN1-2 pairs) ===\n', numel(P));
    for k = 1:numel(P)
        t0 = tic;
        try
            [Is, Io, Hgt] = loadPair(P(k)); a = prep(Is); b = prep(Io); [rows, cols] = size(a);
            [~,~,~,~,EOs] = computeStabilityPhaseCoherence(uint8(a*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            [~,~,~,~,EOo] = computeStabilityPhaseCoherence(uint8(b*255), p.nscale, p.norient, p.minWaveLength, p.mult, p.sigmaOnf, p.tauW);
            g = detectHarrisFeatures(im2uint8(a), 'MinQuality', 0.0001); pts = double(g.selectStrongest(5000).Location);
            q = applyH(Hgt, pts); mg = h + R + 6;
            in = pts(:,1) > mg & pts(:,1) < cols-mg & pts(:,2) > mg & pts(:,2) < rows-mg & q(:,1) > mg & q(:,1) < cols-mg & q(:,2) > mg & q(:,2) < rows-mg;
            pts = pts(in,:); q = q(in,:);
            if size(pts,1) > 300, s = round(linspace(1, size(pts,1), 300)); pts = pts(s,:); q = q(s,:); end
            % start = a slightly wrong affine estimate (as after Stage 4): translation 1-2.5 px, rotation 0.3 deg, scale 0.3 %
            rng(cfg.seedEq + 500 + k, 'twister');
            c = [(cols+1)/2; (rows+1)/2]; th = deg2rad(0.6*rand - 0.3); s = 1 + 0.006*rand - 0.003; r0 = 1 + 1.5*rand; ph = 2*pi*rand;
            Lp = s * [cos(th) -sin(th); sin(th) cos(th)]; Pt = [Lp, c - Lp*c + r0*[cos(ph); sin(ph)]; 0 0 1];
            Hp = Pt * Hgt; q0 = applyH(Hp, pts);
            [S, D] = fineSimilarity2('cmpc', pts, q0, Hp(1:2,1:2), h, R, a, b, [], [], EOs, EOo);
            [e, qloc, ok, cpk] = localizeAll(S, D, q0, q, R);
            lam = sigmaMinEig(EOo, q, h);
            X = [X; k*ones(numel(e),1), e, ok, cpk, lam]; %#ok<AGROW>
            % one affine fit over all refined points (Eqn. 32-33), as Stage 5
            [gx, gy] = meshgrid(linspace(1, cols, 10), linspace(1, rows, 10)); Qg = [gx(:) gy(:)];
            rmse0 = sqrt(mean(sum((applyH(Hp, Qg) - applyH(Hgt, Qg)).^2, 2)));
            rmse1 = NaN; nInl = 0;
            if nnz(ok) >= 20
                [~, inl] = estimateGeometricTransform2D(pts(ok,:), qloc(ok,:), 'affine', 'MaxDistance', 1.5, 'MaxNumTrials', 2000, 'Confidence', 99.9);
                nInl = nnz(inl); pk = pts(ok,:); qk = qloc(ok,:);
                if nInl >= 20
                    T = fitgeotform2d(pk(inl,:), qk(inl,:), 'affine');
                    rmse1 = sqrt(mean(sum((transformPointsForward(T, Qg) - applyH(Hgt, Qg)).^2, 2)));
                end
            end
            Fit(k,:) = [rmse0, rmse1, nnz(ok), nInl, median(e(ok))];
            fprintf('  pair %2d / %d: start RMSE %.2f px -> fit RMSE %.2f px; single points within 1 px %.0f %% (%d valid, %d inliers)  %.0f s\n', ...
                k, numel(P), rmse0, rmse1, 100*mean(e(ok) <= 1), nnz(ok), nInl, toc(t0));
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
    end
    save(f, 'X', 'Fit');
end

function [e, qloc, ok, cpk] = localizeAll(S, D, q0, q, R)
    % Stage 5 step per point: integer maximum within +-R, border maxima discarded, parabola (Eqn. 30)
    n = size(S,1); w = 2*R + 1; e = nan(n,1); qloc = q0; ok = false(n,1);
    [cpk, jb] = max(S, [], 2); d = D(jb,:);
    for i = 1:n
        if any(~isfinite(S(i,:))) || abs(d(i,1)) >= R || abs(d(i,2)) >= R, continue; end
        [rr, cc] = ind2sub([w w], jb(i)); Sm = reshape(S(i,:), w, w);
        sub = [parab(Sm(rr, cc-1), Sm(rr, cc), Sm(rr, cc+1)), parab(Sm(rr-1, cc), Sm(rr, cc), Sm(rr+1, cc))];
        qloc(i,:) = q0(i,:) + d(i,:) + sub; e(i) = norm(qloc(i,:) - q(i,:)); ok(i) = true;
    end
end
function o = parab(a, b, c)
    den = a - 2*b + c;
    if abs(den) < 1e-12, o = 0; else, o = max(-0.5, min(0.5, 0.5 * (a - c) / den)); end
end

function lam = sigmaMinEig(EO, q, h)
    % smallest eigenvalue of Sigma (Eqn. 24): band mean of the covariance of the local frequency
    % (phase gradient, rad/px) over a (2h+1)^2 window centred at q (axis-aligned approximation)
    K = numel(EO); [rows, cols] = size(EO{1}); k1 = ones(2*h+1, 1) / (2*h+1);
    bx = @(X) conv2(k1, k1', X, 'same');                    % separable window mean
    Sxx = zeros(rows, cols); Syy = Sxx; Sxy = Sxx;
    for k = 1:K
        Pz = EO{k} ./ (abs(EO{k}) + eps); [Gx, Gy] = gradient(Pz);
        ox = imag(conj(Pz) .* Gx); oy = imag(conj(Pz) .* Gy);
        mx = bx(ox); my = bx(oy);
        Sxx = Sxx + bx(ox.^2) - mx.^2;
        Syy = Syy + bx(oy.^2) - my.^2;
        Sxy = Sxy + bx(ox.*oy) - mx.*my;
    end
    Sxx = Sxx / K; Syy = Syy / K; Sxy = Sxy / K;
    L = (Sxx + Syy)/2 - sqrt(((Sxx - Syy)/2).^2 + Sxy.^2);
    x = min(max(round(q(:,1)), 1), cols); y = min(max(round(q(:,2)), 1), rows);
    lam = L(sub2ind([rows cols], y, x));
end

function EO = lgEO(img, p)
    % log-Gabor responses, copied from computeStabilityPhaseCoherence (same filter bank)
    img = double(img); [rows, cols] = size(img);
    [u1, u2] = meshgrid(((1:cols)-(fix(cols/2)+1))/(cols-mod(cols,2)), ((1:rows)-(fix(rows/2)+1))/(rows-mod(rows,2)));
    radius = sqrt(u1.^2 + u2.^2); radius(1,1) = 1;
    theta = atan2(-u2, u1);
    imagefft = fft2(img);
    lp = 1.0 ./ (1.0 + (radius ./ 0.5).^(2*15));
    EO = cell(p.nscale, p.norient);
    for o = 1:p.norient
        angl = (o-1) * pi / p.norient;
        ds = sin(theta)*cos(angl) - cos(theta)*sin(angl);
        dc = cos(theta)*cos(angl) + sin(theta)*sin(angl);
        dtheta = abs(atan2(ds, dc));
        spread = exp((-dtheta.^2) / (2*(pi/p.norient/1.5)^2));
        for s = 1:p.nscale
            fo = 1.0 / (p.minWaveLength * p.mult^(s-1));
            logGabor = exp((-(log(radius/fo)).^2) / (2*log(p.sigmaOnf)^2)); logGabor(1,1) = 0;
            EO{s,o} = ifft2(imagefft .* fftshift(logGabor .* spread .* lp));
        end
    end
end

function a = aucMW(x, y)
    x = x(~isnan(x)); y = y(~isnan(y));
    if isempty(x) || isempty(y), a = NaN; return; end
    r = tiedrank([x; y]); a = (sum(r(1:numel(x))) - numel(x)*(numel(x)+1)/2) / (numel(x)*numel(y));
end

%% ========================================================================
%% PART 'align'  -  misalignment of the original pairs (two independent estimates)
%% ========================================================================
function alignRun(P, tag, seed, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s: %d ORIGINAL (unwarped) pairs, final method + mutual information ===\n', tag, numel(P));
    [opt, met] = imregconfig('multimodal');
    opt.InitialRadius = 1e-3; opt.Epsilon = 1.5e-6; opt.GrowthFactor = 1.01; opt.MaximumIterations = 300;
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name));
        if exist(f, 'file'), continue; end
        m = struct('dataset', P(k).dataset, 'name', P(k).name, 'tx_fin', NaN, 'ty_fin', NaN, 'err_fin', NaN, 'ok_fin', 0, ...
                   'tx_mi', NaN, 'ty_mi', NaN, 'ok_mi', 0, 'time', NaN);
        try
            Is = imread(P(k).sar); Io = imread(P(k).opt); [h, w, ~] = size(Is);
            if ~isequal(size(Io,1:2), [h w]), Io = imresize(Io, [h w]); end
            rng(seed + k, 'twister'); t0 = tic;
            r = phaseCoherenceRegistrationE11(Is, Io, cfg.final); m.time = toc(t0);
            [gx, gy] = meshgrid(linspace(1, w, cfg.nGrid), linspace(1, h, cfg.nGrid)); Q = [gx(:) gy(:)];
            if isfield(r, 'tform') && ~isempty(r.tform) && r.success
                d = transformPointsForward(r.tform, Q) - Q;
                m.err_fin = sqrt(mean(sum(d.^2, 2))); m.tx_fin = mean(d(:,1)); m.ty_fin = mean(d(:,2));
                m.ok_fin = double(m.err_fin < 15);
            end
            a = medfilt2(grayD(Is), [3 3]); b = grayD(Io);      % SAR moving, optical fixed: t maps SAR -> optical
            tf = imregtform(a, b, 'translation', opt, met, 'PyramidLevels', 3);
            if isprop(tf, 'Translation'), t = tf.Translation; else, t = tf.T(3, 1:2); end
            m.tx_mi = t(1); m.ty_mi = t(2); m.ok_mi = double(all(isfinite(t)) && norm(t) < 15);
        catch ME
            fprintf('  [ERR] %s: %s\n', P(k).name, ME.message);
        end
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-16s %-14s final (%6.2f, %6.2f) err %6.2f | MI (%6.2f, %6.2f)\n', k, numel(P), m.dataset, m.name, ...
            m.tx_fin, m.ty_fin, m.err_fin, m.tx_mi, m.ty_mi);
    end
end

%% ========================================================================
%% PIPELINE RUNS (identical to E22)
%% ========================================================================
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

%% ========================================================================
%% SUMMARY
%% ========================================================================
function summarize(cfg)
    out = fullfile(cfg.outDir, 'Summary_E25.xlsx'); if exist(out, 'file'), delete(out); end
    fprintf('\n\n================ E25 SUMMARY ================\n');
    % --- Table 7 with the split variants
    R = table7(cfg, true); if ~isempty(R), writetable(R, out, 'Sheet', 'table7'); end
    % --- size
    f = fullfile(cfg.outDir, 'size_upsampling.mat');
    if exist(f, 'file'), S = load(f); fprintf('\nUPSAMPLING TEST\n'); disp(S.U); writetable(S.U, out, 'Sheet', 'upsampling'); end
    f = fullfile(cfg.outDir, 'size_overlap.mat');
    if exist(f, 'file')
        S = load(f); fprintf('\nOVERLAP: controls and thresholds\n'); disp(S.Controls);
        fprintf('OVERLAP between sets (pairs of images above tau)\n'); disp(S.Cross(S.Cross.OverlappingPairs > 0 | ~strcmp(S.Cross.SetA, S.Cross.SetB), :));
        if height(S.Flag) > 0
            [~, o] = sort(S.Flag.Peak, 'descend'); fprintf('Strongest flagged pairs (all are in the xlsx):\n'); disp(S.Flag(o(1:min(30, numel(o))), :));
        end
        writetable(S.Controls, out, 'Sheet', 'overlap_controls'); writetable(S.Cross, out, 'Sheet', 'overlap_sets');
        if height(S.Flag) > 0, writetable(S.Flag, out, 'Sheet', 'overlap_pairs'); end
    end
    f = fullfile(cfg.outDir, 'PairListFresh.mat');
    if exist(f, 'file'), S = load(f); fprintf('\nFresh SEN1-2 list: %d pairs, %d candidates rejected for overlap (tau %.3f)\n', numel(S.P), S.rej, S.tau); end
    % --- eqcheck
    f = fullfile(cfg.outDir, 'eq_synthetic.mat');
    if exist(f, 'file')
        S = load(f); fprintf('\nPROPOSITION 1, synthetic (local filter bank vs method: max rel. difference %.2e)\n', S.chk);
        disp(S.Syn); writetable(S.Syn, out, 'Sheet', 'eq_synthetic');
    end
    f = fullfile(cfg.outDir, 'eq_real.mat');
    if exist(f, 'file')
        S = load(f); X = S.X; v = X(:,3) > 0; e = X(v,2); lam = X(v,5); cpk = X(v,4);
        fprintf('\nREAL PAIRS (%d points, %d with an interior maximum): single point within 1 px %.1f %%, median error %.2f px, mean C at maximum %.3f\n', ...
            size(X,1), nnz(v), 100*mean(e <= 1), median(e), mean(cpk));
        tq = [pct(lam, 100/3), pct(lam, 200/3)]; grp = 1 + (lam > tq(1)) + (lam > tq(2)); rr = {};
        for gI = 1:3
            w = grp == gI;
            fprintf('  lambda_min tertile %d (%.4f-%.4f rad^2/px^2): n=%d, within 1 px %.1f %%, median error %.2f px, mean C %.3f\n', gI, ...
                min(lam(w)), max(lam(w)), nnz(w), 100*mean(e(w) <= 1), median(e(w)), mean(cpk(w)));
            rr(end+1,:) = {gI, min(lam(w)), max(lam(w)), nnz(w), 100*mean(e(w) <= 1), median(e(w)), mean(cpk(w))}; %#ok<AGROW>
        end
        fprintf('  border maxima (discarded): %.1f %% of points\n', 100*mean(~v));
        F = S.Fit; okF = ~isnan(F(:,2));
        fprintf('  one affine fit per pair: start RMSE median %.2f px -> refined fit median %.2f px (%d of %d pairs fitted); fit < 1 px in %d pairs, better than start in %d\n', ...
            median(F(:,1), 'omitnan'), median(F(okF,2)), nnz(okF), size(F,1), nnz(F(okF,2) < 1), nnz(F(okF,2) < F(okF,1)));
        writetable(cell2table(rr, 'VariableNames', {'Tertile','LamMin','LamMax','N','Within1px','MedianErr','MeanC'}), out, 'Sheet', 'eq_real_lambda');
        writetable(array2table(F, 'VariableNames', {'StartRMSE','FitRMSE','ValidPoints','Inliers','MedianPointErr'}), out, 'Sheet', 'eq_real_fit');
    end
    % --- align
    rowsA = {};
    for s = {'test120', 'SEN150'}
        T = loadAlign(fullfile(cfg.outDir, ['align_' s{1}])); if isempty(T), continue; end
        ds = unique(T.dataset);
        fprintf('\nORIGINAL-PAIR MISALIGNMENT, %s\n', s{1});
        fprintf('%-16s %3s | %5s %6s | %5s %6s | %5s %6s %6s %5s %5s %5s %7s %7s\n', 'Dataset', 'n', 'nFin', 'medFin', 'nMI', 'medMI', 'agree', 'medOff', 'p90', '>1px', '>2px', '>3px', 'med tx', 'med ty');
        for d = 1:numel(ds)
            w = strcmp(T.dataset, ds{d}); A = T(w,:);
            oF = A.ok_fin > 0; oM = A.ok_mi > 0;
            ag = oF & oM & hypot(A.tx_fin - A.tx_mi, A.ty_fin - A.ty_mi) < 1;
            tx = (A.tx_fin + A.tx_mi)/2; ty = (A.ty_fin + A.ty_mi)/2; off = hypot(tx, ty);
            r = {s{1}, ds{d}, height(A), nnz(oF), median(hypot(A.tx_fin(oF), A.ty_fin(oF))), nnz(oM), median(hypot(A.tx_mi(oM), A.ty_mi(oM))), ...
                 nnz(ag), median(off(ag)), pct(off(ag), 90), 100*mean(off(ag) > 1), 100*mean(off(ag) > 2), 100*mean(off(ag) > 3), median(tx(ag)), median(ty(ag))};
            rowsA(end+1,:) = r; %#ok<AGROW>
            fprintf('%-16s %3d | %5d %6.2f | %5d %6.2f | %5d %6.2f %6.2f %5.0f %5.0f %5.0f %7.2f %7.2f\n', r{2:end});
        end
    end
    if ~isempty(rowsA)
        writetable(cell2table(rowsA, 'VariableNames', {'Set','Dataset','N','nFinal','medFinal','nMI','medMI','nAgree','medOffset','p90Offset', ...
            'pct_gt1px','pct_gt2px','pct_gt3px','med_tx','med_ty'}), out, 'Sheet', 'align');
        fprintf('Offsets in pixels of the image grid; agree = final method and MI within 1 px.\n');
    end
    A = loadAlign(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'align_Proposed'));
    if ~isempty(A) && ismember('errIdentity', A.Properties.VariableNames)
        ok = A.errIdentity < 30;
        fprintf('OSdataset (E10, final method on 100 unwarped pairs): median offset %.2f px, n = %d\n', median(hypot(A.tx(ok), A.ty(ok)), 'omitnan'), nnz(ok));
    end
    % --- fresh
    T = loadRun(fullfile(cfg.outDir, 'crit_fresh'));
    if ~isempty(T)
        S3 = vertcat(T.success) > 0; S5 = vertcat(T.success5) > 0; E = vertcat(T.RMSE);
        jc = find(strcmp(cfg.critModes, 'cmpc')); j0 = find(strcmp(cfg.critModes, 'none'));
        fprintf('\nFRESH SEN1-2 SET (%d pairs, never used for any decision): criteria on the same Stage 4 estimate\n', size(S3,1));
        fprintf('%-30s %6s %6s %9s | %-24s %-24s\n', 'Criterion', 'SR3', 'SR5', 'med.RMSE', 'vs none (own+/none+, p)', 'vs CMPC (CMPC+/own+, p)');
        rows = {}; pc = nan(numel(cfg.critModes),1);
        for j = 1:numel(cfg.critModes)
            [p0, a0, b0] = mcn(S3(:,j), S3(:,j0)); [pc(j), ac, bc] = mcn(S3(:,jc), S3(:,j));
            fprintf('%-30s %6.1f %6.1f %9.2f | %3d / %3d  p = %.4f      | %3d / %3d  p = %.4f\n', cfg.critNames{j}, 100*mean(S3(:,j)), 100*mean(S5(:,j)), ...
                median(E(:,j), 'omitnan'), a0, b0, p0, ac, bc, pc(j));
            rows(end+1,:) = {cfg.critNames{j}, size(S3,1), 100*mean(S3(:,j)), 100*mean(S5(:,j)), median(E(:,j), 'omitnan'), a0, b0, p0, ac, bc, pc(j)}; %#ok<AGROW>
        end
        o = setdiff(1:numel(cfg.critModes), jc); hq = holm(pc(o));
        fprintf('Holm over the three comparisons with CMPC: %s\n', strjoin(arrayfun(@(i) sprintf('%s %.4f', cfg.critModes{o(i)}, hq(i)), 1:numel(o), 'UniformOutput', false), ', '));
        writetable(cell2table(rows, 'VariableNames', {'Criterion','N','SR3','SR5','MedianRMSE','OwnOnly_vsNone','NoneOnly','p_vsNone','CMPConly','OwnOnly_vsCMPC','p_vsCMPC'}), out, 'Sheet', 'fresh');
    end
    % --- sens
    F = loadRunR(fullfile(cfg.outDir, 'sens_FULL'));
    if ~isempty(F)
        rows = {'FULL', 'final', NaN, height(F), 100*mean(F.success), 100*mean(F.success5), NaN};
        for v = 1:size(cfg.sens, 1)
            T = loadRunR(fullfile(cfg.outDir, ['sens_' cfg.sens{v,1}])); if isempty(T), continue; end
            [~, ia, ib] = intersect(keyOf(T), keyOf(F));
            rows(end+1,:) = {cfg.sens{v,1}, cfg.sens{v,2}, cfg.sens{v,3}, numel(ia), 100*mean(T.success(ia)), 100*mean(T.success5(ia)), mcn(T.success(ia), F.success(ib))}; %#ok<AGROW>
        end
        Sv = cell2table(rows, 'VariableNames', {'Setting','Parameter','Value','N','SR3','SR5','p_vsFULL'});
        fprintf('\nSENSITIVITY, final configuration, 30 validation pairs (one pair = 3.3 points)\n'); disp(Sv);
        writetable(Sv, out, 'Sheet', 'sensitivity');
        drawFig5(cfg, Sv);
    end
    fprintf('\nSaved %s\nSend me everything printed above (and overlap_top_pairs.png, Fig5_sensitivity_final.png if they exist).\n', out);
end

function drawFig5(cfg, Sv)
    prm = {'tauW', '\tau_w (Eq. 2)', 0.30; 'alpha', '\alpha (Eq. 5)', 0.35; 'numEigs', 'K (Eq. 4)', 10; ...
           'specSpatialSigma', '\sigma_s (Eq. 3)', 30; 'specMaxNeighbors', 'max. neighbours', 15; ...
           'inlierThresh', '\epsilon (px)', 3; 'expandRadius', 'expansion radius (px)', 2; 'reanchorThresh', 'gates (px, Eq. 9)', NaN};
    full = Sv(strcmp(Sv.Setting, 'FULL'), :);
    fig = figure('Units', 'centimeters', 'Position', [2 2 18 10.5], 'Color', 'w');
    tl = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
    c3 = [0.17 0.42 0.69]; c5 = [0.45 0.62 0.81]; ymax = 10 * ceil(max([Sv.SR5; 10]) / 10) + 5;
    for i = 1:size(prm, 1)
        ax = nexttile(tl); hold(ax, 'on');
        w = strcmp(Sv.Parameter, prm{i,1});
        if strcmp(prm{i,1}, 'reanchorThresh')
            x = [1 2 3]; s3 = [Sv.SR3(w & Sv.Value == 1), full.SR3, Sv.SR3(w & Sv.Value == 2)];
            s5 = [Sv.SR5(w & Sv.Value == 1), full.SR5, Sv.SR5(w & Sv.Value == 2)];
            if numel(s3) < 3, continue; end
            set(ax, 'XTick', 1:3, 'XTickLabel', {'6-4-3', '8-5-3', '5-3-2'}); xlim(ax, [0.7 3.3]);
        else
            x = [Sv.Value(w); prm{i,3}]; s3 = [Sv.SR3(w); full.SR3]; s5 = [Sv.SR5(w); full.SR5];
            [x, o] = sort(x); s3 = s3(o); s5 = s5(o);
        end
        h3 = plot(ax, x, s3, '-o', 'Color', c3, 'MarkerFaceColor', c3, 'MarkerSize', 4, 'LineWidth', 1);
        h5 = plot(ax, x, s5, '--s', 'Color', c5, 'MarkerSize', 5, 'LineWidth', 1);
        ylim(ax, [0 ymax]); box(ax, 'off');
        xlabel(ax, prm{i,2}, 'Interpreter', 'tex');
        if mod(i, 4) == 1, ylabel(ax, 'Success rate (%)'); end
        set(ax, 'FontName', 'Times New Roman', 'FontSize', 9, 'TickDir', 'out');
    end
    lg = legend([h3 h5], {'< 3 px', '< 5 px'}, 'Orientation', 'horizontal', 'FontName', 'Times New Roman', 'FontSize', 9);
    lg.Layout.Tile = 'south'; lg.Box = 'off';
    exportgraphics(fig, fullfile(cfg.outDir, 'Fig5_sensitivity_final.png'), 'Resolution', 600);
    exportgraphics(fig, fullfile(cfg.outDir, 'Fig5_sensitivity_final.pdf'), 'ContentType', 'vector');
end

%% ========================================================================
%% HELPERS
%% ========================================================================
function [Is, Io, Hgt] = loadPair(p)
    Is = imread(p.sar); Io = imread(p.opt);
    [h, w, ~] = size(Is);
    if ~isequal(size(Io,1:2), [h w]), Io = imresize(Io, [h w]); end
    C  = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * p.A / C;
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
function A = randomAffine(cfg)
    r  = deg2rad((2*rand-1) * cfg.rotDeg); s = cfg.scale(1) + rand * diff(cfg.scale);
    sh = (2*rand-1) * cfg.shear; t = (2*rand(2,1)-1) * cfg.transPx;
    A  = [s*cos(r), -s*sin(r) + sh, t(1);  s*sin(r), s*cos(r), t(2);  0 0 1];
end
function F = listImgs(p)
    F = [dir(fullfile(p,'*.png')); dir(fullfile(p,'*.jpg')); dir(fullfile(p,'*.tif')); dir(fullfile(p,'*.bmp'))];
    [~, o] = sort(lower({F.name})); F = F(o);
end
function k = keyOf(T)
    k = strcat(T.dataset, '/', T.name);
end

function T = loadRun(folder)
    % uniform result files (written by this script or E22)
    F = dir(fullfile(folder, '*.mat')); T = table();
    if isempty(F), return; end
    C = cell(numel(F), 1);
    for i = 1:numel(F), C{i} = orderfields(load(fullfile(F(i).folder, F(i).name))); end
    try, T = struct2table([C{:}]'); catch, T = table(); end
end

function T = loadRunR(folder)
    % robust loader for result files of any earlier experiment (scalar fields only)
    f = {'dataset','name','success','success5','NCM','precision','nFinal','RMSE','time'};
    T = table(); F = dir(fullfile(folder, '*.mat'));
    if isempty(F), return; end
    C = cell(numel(F), numel(f)); ok = false(numel(F), 1);
    for i = 1:numel(F)
        try, m = load(fullfile(F(i).folder, F(i).name)); catch, continue; end
        if ~isfield(m, 'name') || ~isfield(m, 'success') || numel(m.success) ~= 1, continue; end
        ok(i) = true;
        for j = 1:numel(f)
            if isfield(m, f{j}) && ~isempty(m.(f{j})), v = m.(f{j}); else, v = NaN; end
            if j <= 2
                if ~ischar(v) && ~isstring(v), v = ''; end
                v = char(v);
            else
                if numel(v) ~= 1 || ~(isnumeric(v) || islogical(v)), v = NaN; end
                v = double(v);
            end
            C{i,j} = v;
        end
    end
    C = C(ok, :); if isempty(C), return; end
    T = cell2table(C, 'VariableNames', f);
    for j = 3:numel(f), if iscell(T.(f{j})), T.(f{j}) = cell2mat(T.(f{j})); end, end
    if ~iscell(T.dataset), T.dataset = cellstr(T.dataset); end
    if ~iscell(T.name), T.name = cellstr(T.name); end
end

function T = loadAlign(folder)
    F = dir(fullfile(folder, '*.mat')); T = table();
    if isempty(F), return; end
    C = cell(numel(F), 1);
    for i = 1:numel(F), C{i} = orderfields(load(fullfile(F(i).folder, F(i).name))); end
    try, T = struct2table([C{:}]'); catch, T = table(); return; end
    if ~iscell(T.dataset), T.dataset = cellstr(T.dataset); end
end

function [p, nA, nB, pmid, pcc] = mcn(a, b)
    % exact two-sided McNemar test; nA = successes of a only, nB = of b only; also mid-p and chi-square (continuity corr.)
    a = a(:) > 0; b = b(:) > 0; nA = nnz(a & ~b); nB = nnz(~a & b); n = nA + nB;
    if n == 0, p = 1; pmid = 1; pcc = 1; return; end
    k = min(nA, nB);
    p = min(1, 2 * binocdf(k, n, 0.5));
    pmid = min(1, 2 * (binocdf(k - 1, n, 0.5) + 0.5 * binopdf(k, n, 0.5)));
    pcc = 1 - chi2cdf(max(abs(nA - nB) - 1, 0)^2 / n, 1);
end

function v = pct(x, p)
    x = x(~isnan(x)); if isempty(x), v = NaN; else, v = prctile(x, p); end
end

function q = holm(p)
    p = p(:); q = nan(size(p)); v = find(~isnan(p)); m = numel(v);
    [ps, o] = sort(p(v)); run = 0;
    for i = 1:m, run = max(run, min(1, (m - i + 1) * ps(i))); q(v(o(i))) = run; end
end
