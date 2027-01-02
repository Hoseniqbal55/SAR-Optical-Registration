%% E27_final_experiments.m  -  experiments requested by the professor (29 Dec 2026)
% =========================================================================
% BEFORE RUNNING: copy phaseCoherenceRegistrationE27.m into G:\Revision_Experiments\functions_E
% and this script + E27_pairs_3MOS.csv into G:\Revision_Experiments. Press Run.
% Resumable: press Run again and finished pairs are skipped.
%
% FIXED BEFORE ANY RESULT (written to E27_protocol.txt by the first step):
%  - New test set: 300 pairs of 3MOS, 15 from the OFFICIAL TEST SPLIT of each of its 20
%    satellite/scene groups, drawn with a fixed seed (E27_pairs_3MOS.csv). Pairs used earlier
%    are excluded. Every pair is reported. Warps: same ranges as in the paper.
%  - The method is the frozen final method. No parameter is changed.
%  - Estimators selected on the 130 validation pairs (E26): RIFT, RIFT2, MS-HLMO: guarded
%    consensus; OS-SIFT: ratio-test matches + guarded consensus; HOPC: common RANSAC.
%
% STEPS (cfg.mode)
%  'export'    ~10 min  pairs for Colab: export_E27.zip (300) and export_VAL.zip (130)
%  'new'       ~6 h     proposed method + 5 conventional baselines on the 300 new pairs
%  'test120'   ~4 h     the 5 baselines again on the 120 test pairs, corrected code
%  'ablation'  ~2 h     strict ablation of the guards: same loop, 20000 trials, same refit
%  'oscrit'    ~6 h     none / |NCC| / MI / CMPC on the 424 OSdataset pairs (Table 11)
%  'osbase'    ~18 h    RIFT, RIFT2, OS-SIFT, MS-HLMO on OSdataset, corrected (Table 12)
%  'summary'   1 min    prints and saves E27_report.txt (works on whatever is finished)
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all'); rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
cfg.mode    = {'export', 'new', 'summary', 'test120', 'ablation', 'summary', 'oscrit', 'summary', 'osbase', 'summary'};
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.root3   = 'G:\PHD STUDY\02.Datasets\Registration\3MOS';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E27');
cfg.corrThresh = 3; cfg.nGrid = 10;
D = struct( ...
  'RIFT',    'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main', ...
  'RIFT2',   'G:\Comparisons_Pilot_Test\Datasets\All codes\8. RIFT2\RIFT2-multimodal-matching-rotation-master', ...
  'OSSIFT',  'G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main', ...
  'MSHLMO',  'G:\Comparisons_Pilot_Test\Datasets\All codes\4.MS-HLMO\MS-HLMO_registration-v1.0-main\MS-HLMO_registration-v1.0', ...
  'HOPC',    'G:\Comparisons_Pilot_Test\Datasets\All codes\10. HOPC\HOPC-main');
% name, wrapper, matches used, estimator (selected in E26)
cfg.base = {'RIFT', @runRIFTWrapper, 'putativePts', @guardedRansac; 'RIFT2', @runRIFT2Wrapper, 'putativePts', @guardedRansac; ...
            'OS-SIFT', @runOSSIFTWrapper, 'ratioPts', @guardedRansac; 'MS-HLMO', @runMSHLMOWrapper, 'putativePts', @guardedRansac; ...
            'HOPC', @runHOPCWrapper, 'putativePts', @commonRansac};
cfg.final = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3,'fineMode','cmpc','fineHalf',16);
cfg.abl = {'G0K3', struct('guardDegen', false, 'guardOne', false); ...
           'G0K1', struct('guardDegen', false, 'guardOne', false, 'topK', 1)};
cfg.crit = {'none', 'absncc', 'mi', 'cmpc'};

need = {'phaseCoherenceRegistrationE27', 'phaseCoherenceRegistrationE22', 'fineSimilarity2', 'guardedRansac'};
for i = 1:numel(need), if isempty(which(need{i})), error('%s.m is not in functions_E or baselines.', need{i}); end, end
if ~contains(fileread(which('runOSSIFTWrapper')), 'CORRECTED VERSION (E26'), error('The old runOSSIFTWrapper.m is still in the baselines folder.'); end
if ~exist('E27_pairs_3MOS.csv', 'file'), error('E27_pairs_3MOS.csv is not in G:/Revision_Experiments.'); end
if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
L.new  = load3mos(cfg);
S = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'));
L.t120 = slim(S.P(strcmp({S.P.split}, 'test')));
S2 = load(fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat'));
L.val  = [slim(S.P(strcmp({S.P.split}, 'val'))), slim(S2.P)];
S = load(fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'PairListOS.mat')); L.os = slim(S.P);
fprintf('%d new pairs, %d test pairs, %d validation pairs, %d OSdataset pairs\n', numel(L.new), numel(L.t120), numel(L.val), numel(L.os));
protocol(cfg);

for mode = cfg.mode
    fprintf('\n################ %s  (%s)\n', mode{1}, char(datetime('now')));
    switch mode{1}
        case 'export'
            exportSet(L.new, 'export_E27', cfg); exportSet(L.val, 'export_VAL', cfg);
        case 'new'
            runMethod(L.new, 'new_Proposed', 2040, @(a,b) phaseCoherenceRegistrationE11(a, b, cfg.final), cfg);
            runBase(L.new, 'new_', 2040, cfg.base, cfg, D);
        case 'test120'
            runBase(L.t120, 't120_', 2026, cfg.base, cfg, D);
        case 'ablation'
            for v = 1:size(cfg.abl, 1)
                p = merge(cfg.final, cfg.abl{v,2});
                runMethod(L.t120, ['abl_' cfg.abl{v,1}], 2026, @(a,b) phaseCoherenceRegistrationE27(a, b, p), cfg);
            end
        case 'oscrit'
            runCrit(L.os, 'oscrit', 2028, cfg);
        case 'osbase'
            runBase(L.os, 'os_', 2028, cfg.base(1:4,:), cfg, D);
        case 'summary'
            summarize(L, cfg);
    end
end
fprintf('\nFINISHED. Send me E27_report.txt and E27_results.mat from %s\n', cfg.outDir);

%% ======================== data ============================================
function P = load3mos(cfg)
    T = readtable('E27_pairs_3MOS.csv', 'TextType', 'char', 'Delimiter', ',');
    P = struct('dataset', {}, 'name', {}, 'sar', {}, 'opt', {}, 'A', {}, 'group', {});
    for k = 1:height(T)
        P(k).dataset = '3MOS'; P(k).name = T.name{k};
        P(k).sar = fullfile(cfg.root3, T.sar{k}); P(k).opt = fullfile(cfg.root3, T.opt{k});
        P(k).A = [T.a11(k) T.a12(k) T.a13(k); T.a21(k) T.a22(k) T.a23(k); 0 0 1];
        P(k).group = [T.satellite{k} '-' T.scene{k}];
        if ~exist(P(k).sar, 'file') || ~exist(P(k).opt, 'file'), error('Image not found: %s', P(k).sar); end
    end
end

function Q = slim(P)
    Q = struct('dataset', {}, 'name', {}, 'sar', {}, 'opt', {}, 'A', {}, 'group', {});
    for k = 1:numel(P)
        Q(k).dataset = P(k).dataset; Q(k).name = P(k).name; Q(k).sar = P(k).sar; Q(k).opt = P(k).opt;
        Q(k).A = P(k).A; Q(k).group = regexprep(P(k).dataset, '^\d+\.', '');
    end
end

function [I1, Io, Hgt] = loadPair(p)
    Is = imread(p.sar); Io = imread(p.opt); [h, w, ~] = size(Is);
    if ~isequal(size(Io, 1:2), [h w]), Io = imresize(Io, [h w]); end
    C = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * p.A / C;
    I1 = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    Hgt = inv(Ac);
end

function exportSet(P, tag, cfg)
    if exist(fullfile(cfg.outDir, [tag '.zip']), 'file'), fprintf('%s.zip exists\n', tag); return; end
    ed = fullfile(cfg.outDir, tag); if ~exist(ed, 'dir'), mkdir(ed); end
    fid = fopen(fullfile(ed, 'list.csv'), 'w'); fprintf(fid, 'id,sar,opt\n');
    for k = 1:numel(P)
        [Is, Io] = loadPair(P(k)); id = sprintf('%s__%s', P(k).dataset, P(k).name);
        imwrite(Is, fullfile(ed, [id '_sar.png'])); imwrite(Io, fullfile(ed, [id '_opt.png']));
        fprintf(fid, '%s,%s,%s\n', id, [id '_sar.png'], [id '_opt.png']);
    end
    fclose(fid);
    zip(fullfile(cfg.outDir, [tag '.zip']), ed);
    fprintf('Written: %s\n', fullfile(cfg.outDir, [tag '.zip']));
end

function protocol(cfg)
    f = fullfile(cfg.outDir, 'E27_protocol.txt'); if exist(f, 'file'), return; end
    fid = fopen(f, 'w');
    fprintf(fid, ['Recorded %s, before any result of E27.\n', ...
      '1. New set: E27_pairs_3MOS.csv, 300 pairs, 15 per satellite/scene group (20 groups) of the official 3MOS test split.\n', ...
      '   All pairs and groups are reported, whatever the result.\n', ...
      '2. Proposed method: frozen final method (E11 code, parameters of Table 2).\n', ...
      '3. Estimator of each baseline: selected in E26 on 130 validation pairs.\n', ...
      '4. Main outcomes: SR3 and SR5 on the 300 pairs, exact McNemar tests against the proposed method, Holm adjusted.\n', ...
      '5. Secondary: SR10, median RMSE over ALL pairs (failure = Inf), results per scene and per satellite.\n', ...
      '6. Ablation: guards x candidates (2 x 2) with the same loop, 20000 trials and the same refit.\n', ...
      '7. OSdataset: CMPC against none, |NCC| and MI in Stage 5, exact McNemar tests on SR3 and SR5.\n'], char(datetime('now')));
    fclose(fid);
end

%% ======================== runs ============================================
function runMethod(P, tag, seed, fcn, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name)); if exist(f, 'file'), continue; end
        m = emptyM(P(k));
        try
            [Is, Io, Hgt] = loadPair(P(k)); rng(seed + k, 'twister');
            t0 = tic; r = fcn(Is, Io); m.time = toc(t0); m = gtMetrics(r, Hgt, size(Io), cfg, m);
        catch ME, m.msg = ME.message; end
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-16s NCM %4d RMSE %7.2f t %5.1f s %s\n', k, numel(P), m.name, m.NCM, m.RMSE, m.time, m.msg);
    end
end

function runBase(P, prefix, seed, B, cfg, D)
    for v = 1:size(B, 1)
        tag = [prefix B{v,1}]; od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
        md = fullfile(cfg.outDir, ['matches_' tag]); if ~exist(md, 'dir'), mkdir(md); end
        fprintf('\n=== %s (%d pairs) ===\n', tag, numel(P));
        setPath(B{v,1}, D);                                    % 1) matches, code of the baseline on the path
        for k = 1:numel(P)
            f = fullfile(md, sprintf('%s__%s.mat', P(k).dataset, P(k).name)); if exist(f, 'file'), continue; end
            q = struct('m1', [], 'm2', [], 'time', NaN, 'msg', '');
            try
                [Is, Io] = loadPair(P(k)); rng(seed + k, 'twister');
                t0 = tic; r = B{v,2}(Is, Io, struct()); q.time = toc(t0);
                q.m1 = double(r.([B{v,3} '1'])); q.m2 = double(r.([B{v,3} '2']));
            catch ME, q.msg = ME.message; end
            save(f, '-struct', 'q');
            fprintf('  %4d/%d %-16s %5d matches %5.1f s %s\n', k, numel(P), P(k).name, size(q.m1,1), q.time, q.msg);
        end
        setPath('', D);                                        % 2) estimation, clean path
        for k = 1:numel(P)
            f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name)); if exist(f, 'file'), continue; end
            q = load(fullfile(md, sprintf('%s__%s.mat', P(k).dataset, P(k).name))); m = emptyM(P(k)); m.msg = q.msg;
            try
                [~, Io, Hgt] = loadPair(P(k)); rng(seed + k, 'twister');
                t0 = tic; r = B{v,4}(q.m1, q.m2); m.time = q.time + toc(t0); m = gtMetrics(r, Hgt, size(Io), cfg, m);
            catch ME, m.msg = ME.message; end
            save(f, '-struct', 'm');
        end
    end
end

function runCrit(P, tag, seed, cfg)
    od = fullfile(cfg.outDir, tag); if ~exist(od, 'dir'), mkdir(od); end
    prm = cfg.final; prm.fineModes = cfg.crit; nm = numel(cfg.crit);
    for k = 1:numel(P)
        f = fullfile(od, sprintf('%s__%s.mat', P(k).dataset, P(k).name)); if exist(f, 'file'), continue; end
        m = struct('dataset', P(k).dataset, 'name', P(k).name, 'RMSE', inf(1, nm), 'time', NaN, 'msg', '');
        try
            [Is, Io, Hgt] = loadPair(P(k)); rng(seed + k, 'twister');
            t0 = tic; r = phaseCoherenceRegistrationE22(Is, Io, prm); m.time = toc(t0);
            for j = 1:nm
                r2 = r; if isfield(r, 'fineT'), r2.tform = r.fineT{j}; end
                g = gtMetrics(r2, Hgt, size(Io), cfg, emptyM(P(k))); m.RMSE(j) = g.RMSE;
            end
        catch ME, m.msg = ME.message; end
        save(f, '-struct', 'm');
        fprintf('  %4d/%d %-10s RMSE none/|ncc|/mi/cmpc = %s t %5.1f s %s\n', k, numel(P), m.name, sprintf('%6.2f ', m.RMSE), m.time, m.msg);
    end
end

function m = emptyM(p)
    m = struct('dataset', p.dataset, 'name', p.name, 'NCM', 0, 'nFinal', 0, 'precision', 0, 'RMSE', inf, 'time', NaN, 'msg', '');
end

function m = gtMetrics(r, Hgt, sz, cfg, m)
    if isfield(r, 'matchedPts1') && ~isempty(r.matchedPts1)
        e = sqrt(sum((applyH(Hgt, r.matchedPts1) - r.matchedPts2).^2, 2));
        m.nFinal = numel(e); m.NCM = nnz(e < cfg.corrThresh); m.precision = 100 * m.NCM / m.nFinal;
    end
    if isfield(r, 'tform') && ~isempty(r.tform) && isfield(r, 'success') && r.success
        [gx, gy] = meshgrid(linspace(1, sz(2), cfg.nGrid), linspace(1, sz(1), cfg.nGrid)); Q = [gx(:) gy(:)];
        m.RMSE = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
    end
end

function Y = applyH(H, X)
    Z = H * [double(X)'; ones(1, size(X,1))]; Y = (Z(1:2,:) ./ Z(3,:))';
end

function s = merge(a, b)
    s = a; f = fieldnames(b); for i = 1:numel(f), s.(f{i}) = b.(f{i}); end
end

function setPath(name, D)
    f = fieldnames(D);
    for i = 1:numel(f), if exist(D.(f{i}), 'dir'), rmpath(genpath(D.(f{i}))); end, end
    key = strrep(name, '-', '');
    if ~isempty(key)
        if ~exist(D.(key), 'dir'), error('Code folder of %s not found: %s', name, D.(key)); end
        addpath(genpath(D.(key)));
    end
    addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
end

%% ======================== summary =========================================
function summarize(L, cfg)
    fid = fopen(fullfile(cfg.outDir, 'E27_report.txt'), 'w'); R = struct();
    names = cfg.base(:,1)';
    [E, R.new] = collect(L.new, 'new_', [{'Proposed'} names], cfg, '');
    mainTable(fid, 'NEW 3MOS TEST SET', E, [{'Proposed'} names], R.new);
    g = {L.new.group}; sat = regexprep(g, '-.*', ''); sc = regexprep(g, '.*-', '');
    groupTable(fid, 'per scene', E, [{'Proposed'} names], sc);
    groupTable(fid, 'per satellite', E, [{'Proposed'} names], sat);
    groupTable(fid, 'per satellite and scene', E, [{'Proposed'} names], g);
    [E, R.t120] = collect(L.t120, 't120_', [{'Proposed'} names], cfg, fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed'));
    mainTable(fid, '120 TEST PAIRS, CORRECTED BASELINES', E, [{'Proposed'} names], R.t120);
    groupTable(fid, 'per dataset', E, [{'Proposed'} names], {L.t120.group});
    va = [{'Proposed'} cfg.abl(:,1)'];
    [E, R.abl] = collect(L.t120, 'abl_', va, cfg, fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'test120_Proposed'));
    E(:,end+1) = readRun(L.t120, fullfile(cfg.baseDir, 'GT_Evaluation_E25', 'abl_A8b'));
    mainTable(fid, 'STRICT ABLATION (G0 = no guards, K3/K1 = candidates; G1K1 = run A8b of E25)', E, [va {'G1K1'}], []);
    [E, R.os] = collect(L.os, 'os_', [{'Proposed'} names(1:4)], cfg, fullfile(cfg.baseDir, 'GT_Evaluation_E10', 'os_Proposed'));
    mainTable(fid, 'OSDATASET, CORRECTED BASELINES', E, [{'Proposed'} names(1:4)], R.os);
    C = nan(numel(L.os), 4);
    for k = 1:numel(L.os)
        f = fullfile(cfg.outDir, 'oscrit', sprintf('%s__%s.mat', L.os(k).dataset, L.os(k).name));
        if exist(f, 'file'), m = load(f); C(k,:) = m.RMSE; end
    end
    R.oscrit = C;
    mainTable(fid, 'STAGE 5 CRITERIA ON OSDATASET (reference: CMPC)', C(:, [4 1 2 3]), {'CMPC', 'none', '|NCC|', 'MI'}, []);
    fclose(fid); save(fullfile(cfg.outDir, 'E27_results.mat'), 'R');
end

function [E, X] = collect(P, prefix, names, cfg, refDir)
    E = nan(numel(P), numel(names)); X = struct('names', {names}, 'pairs', {{P.name}}, 'group', {{P.group}});
    X.NCM = E; X.nFinal = E; X.time = E;
    for v = 1:numel(names)
        d = fullfile(cfg.outDir, [prefix names{v}]); if v == 1 && ~isempty(refDir), d = refDir; end
        [E(:,v), X.NCM(:,v), X.nFinal(:,v), X.time(:,v)] = readRun(P, d);
    end
    X.RMSE = E;
end

function [e, n, nf, t] = readRun(P, d)
    e = nan(numel(P), 1); n = e; nf = e; t = e;                % NaN = not run yet, Inf = failed
    for k = 1:numel(P)
        f = fullfile(d, sprintf('%s__%s.mat', P(k).dataset, P(k).name)); if ~exist(f, 'file'), continue; end
        m = load(f); e(k) = m.RMSE; if isnan(e(k)), e(k) = inf; end
        n(k) = m.NCM; t(k) = m.time; if isfield(m, 'nFinal'), nf(k) = m.nFinal; end
    end
end

function mainTable(fid, ttl, E, names, X)
    if all(isnan(E(:,2:end)), 'all'), return; end
    out(fid, '\n================ %s ================\n', ttl);
    out(fid, '%-10s %5s %6s %6s %6s %9s %8s %8s %8s  %-20s %s\n', 'method', 'N', 'SR3', 'SR5', 'SR10', 'medRMSE', 'NCM', 'CMR', 'time', 'SR3 ref/other, p', 'SR5 ref/other, p');
    for v = 1:numel(names)
        ok = ~isnan(E(:,v)); if ~any(ok), continue; end
        e = E(ok,v); a = [NaN NaN NaN];
        if ~isempty(X), n = X.NCM(ok,v); f = X.nFinal(ok,v); a = [mean(n) mean(100*n./max(f,1)) mean(X.time(ok,v), 'omitnan')]; end
        s = {'', ''};
        if v > 1
            b = ok & ~isnan(E(:,1)); th = [3 5];
            for j = 1:2
                r = E(b,1) < th(j); o = E(b,v) < th(j); s{j} = sprintf('%d/%d p=%.4g', nnz(r & ~o), nnz(~r & o), mcn(r, o));
            end
        end
        out(fid, '%-10s %5d %6.1f %6.1f %6.1f %9.2f %8.1f %8.1f %8.1f  %-20s %s\n', names{v}, numel(e), 100*mean(e<3), 100*mean(e<5), 100*mean(e<10), median(e), a, s{:});
    end
end

function groupTable(fid, ttl, E, names, g)
    if all(isnan(E(:,2:end)), 'all'), return; end
    u = unique(g, 'stable'); out(fid, '\n--- %s, SR3/SR5/SR10 (%%) ---\n%-18s %4s', ttl, 'group', 'N'); out(fid, '%16s', names{:}); out(fid, '\n');
    for i = 1:numel(u)
        w = strcmp(g(:), u{i}); out(fid, '%-18s %4d', u{i}, nnz(w));
        for v = 1:numel(names)
            e = E(w & ~isnan(E(:,v)), v);
            if isempty(e), out(fid, '%16s', '-'); else, out(fid, '%16s', sprintf('%.0f/%.0f/%.0f', 100*mean(e<3), 100*mean(e<5), 100*mean(e<10))); end
        end
        out(fid, '\n');
    end
end

function p = mcn(a, b)
    n01 = nnz(a & ~b); n10 = nnz(~a & b); n = n01 + n10;
    if n == 0, p = 1; else, p = min(1, 2 * binocdf(min(n01, n10), n, 0.5)); end
end

function out(fid, varargin)
    s = sprintf(varargin{:}); fprintf('%s', s); fprintf(fid, '%s', s);
end
