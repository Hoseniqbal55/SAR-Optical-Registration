%% E26_recheck_baselines.m  -  check of the baseline implementations (professor, 28 Dec 2026)
% =========================================================================
% NO TEST PAIR IS USED IN THIS SCRIPT. It uses only the 30 + 100 validation pairs.
%
% BEFORE RUNNING
%   1) copy runOSSIFTWrapper.m (corrected) and guardedRansac.m into
%      G:\Revision_Experiments\baselines  (replace the old runOSSIFTWrapper.m)
%   2) put this script into G:\Revision_Experiments and press Run.
% Output: ...\Datasets\GT_Evaluation_E26. Nothing else is changed. Resumable: press Run
% again and finished pairs are skipped.
%
% MODES (run in this order)
%   'inventory'  (~5 min)  lists the candidate datasets (folders, number and size of the
%                images, ground-truth files) and copies one example image per folder into
%                E26_samples.zip.
%   'direction'  (~25 min) 10 validation pairs. For every conventional baseline the correct
%                matches (< 5 px) are counted for the lists as returned, with the SAR/optical
%                lists swapped, with x/y swapped, and with both swapped. The correct order must
%                win. The same is done for a SELF-TEST: the optical image against its own warped
%                copy. A correct implementation must work there; if it works there and fails on
%                SAR-optical pairs, the failure is due to the modality, not to the code.
%   'matches'    (~2.5 h)  putative matches of the five baselines on the 130 validation pairs.
%   'estimators' (~20 min) SR3/SR5 on these pairs with (A) the common affine RANSAC of the
%                paper and (B) the guarded consensus of the proposed method.
%                RULE FIXED BEFORE THE RUN: each baseline later uses the estimator with the
%                higher SR5 on the 130 validation pairs (tie: higher SR3; tie again: A).
% When it has finished, send me E26_report.txt and E26_samples.zip (both in GT_Evaluation_E26).
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all'); rng('default');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
cfg.baseDir = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
cfg.outDir  = fullfile(cfg.baseDir, 'GT_Evaluation_E26');
cfg.mode    = {'inventory', 'direction', 'matches', 'estimators'};
cfg.nGrid = 10; cfg.corrThresh = 3; cfg.seed = 2026;
D = struct( ...
  'RIFT',    'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main', ...
  'RIFT2',   'G:\Comparisons_Pilot_Test\Datasets\All codes\8. RIFT2\RIFT2-multimodal-matching-rotation-master', ...
  'OSSIFT',  'G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main', ...
  'MSHLMO',  'G:\Comparisons_Pilot_Test\Datasets\All codes\4.MS-HLMO\MS-HLMO_registration-v1.0-main\MS-HLMO_registration-v1.0', ...
  'HOPC',    'G:\Comparisons_Pilot_Test\Datasets\All codes\10. HOPC\HOPC-main');
cfg.methods = {'RIFT', @runRIFTWrapper; 'RIFT2', @runRIFT2Wrapper; 'OS-SIFT', @runOSSIFTWrapper; ...
               'MS-HLMO', @runMSHLMOWrapper; 'HOPC', @runHOPCWrapper};
cfg.candidates = { ...
  'G:\Comparisons_Pilot_Test\Datasets\2.QXSLAB_SAROPT', 'G:\Comparisons_Pilot_Test\Datasets\6.ALOS', ...
  'G:\Comparisons_Pilot_Test\Datasets\9.RCM', 'G:\Comparisons_Pilot_Test\Datasets\10.SEN', ...
  'G:\Me downloaded Dataset\Datasets\Datasets\4SARSets', 'G:\Me downloaded Dataset\Datasets\Datasets\Ground_truth', ...
  'G:\PHD STUDY\02.Datasets\Registration\3MOS', 'G:\PHD STUDY\02.Datasets\Registration\SOPatch\Image'};

if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
if isempty(which('guardedRansac')), error('Copy guardedRansac.m into the baselines folder first.'); end
if ~contains(fileread(which('runOSSIFTWrapper')), 'CORRECTED VERSION (E26')
    error('The old runOSSIFTWrapper.m is still in the baselines folder. Replace it with the new file.');
end
V = loadValidation(cfg);
fprintf('%d validation pairs\n', numel(V));

for mode = cfg.mode
    cfg.report = fullfile(cfg.outDir, ['part_' mode{1} '.txt']);      % one text file per step, joined at the end
    if strcmp(mode{1}, 'inventory') && exist(fullfile(cfg.outDir, 'E26_samples.zip'), 'file'), continue; end
    if exist(cfg.report, 'file'), delete(cfg.report); end
    switch mode{1}
        case 'inventory',  inventory(cfg);
        case 'direction',  direction(V, cfg, D);
        case 'matches',    computeMatches(V, cfg, D);
        case 'estimators', compareEstimators(V, cfg, D);
    end
end
fid = fopen(fullfile(cfg.outDir, 'E26_report.txt'), 'w');
for mode = {'direction', 'estimators', 'inventory'}
    f = fullfile(cfg.outDir, ['part_' mode{1} '.txt']); if exist(f, 'file'), fprintf(fid, '%s\n', fileread(f)); end
end
fclose(fid);
fprintf('\nFINISHED. Send me these two files from %s :\n   E26_report.txt\n   E26_samples.zip\n', cfg.outDir);

%% ======================== validation pairs ================================
function V = loadValidation(cfg)
    S1 = load(fullfile(cfg.baseDir, 'GT_Evaluation', 'PairList.mat'));
    S2 = load(fullfile(cfg.baseDir, 'GT_Evaluation_Val2', 'PairList2.mat'));
    A = S1.P(strcmp({S1.P.split}, 'val')); B = S2.P;
    V = struct('dataset', {}, 'name', {}, 'sar', {}, 'opt', {}, 'A', {});
    for L = {A, B}
        for k = 1:numel(L{1})
            p = L{1}(k);
            V(end+1) = struct('dataset', p.dataset, 'name', p.name, 'sar', p.sar, 'opt', p.opt, 'A', p.A); %#ok<AGROW>
        end
    end
    T = S1.P(strcmp({S1.P.split}, 'test'));                  % safety check: no test pair may be used
    if any(ismember({V.sar}, {T.sar})), error('A test pair is in the validation list. Stop and tell me.'); end
end

%% ======================== mode: inventory =================================
function inventory(cfg)
    sd = fullfile(cfg.outDir, 'samples'); if ~exist(sd, 'dir'), mkdir(sd); end
    say(cfg, '\n================ INVENTORY OF THE CANDIDATE DATASETS ================\n');
    nCopied = 0;
    for c = 1:numel(cfg.candidates)
        root = cfg.candidates{c};
        say(cfg, '\n### %s\n', root);
        if ~exist(root, 'dir'), say(cfg, '   folder not found\n'); continue; end
        fprintf('   (scanning ...)\n');
        F = dir(fullfile(root, '**', '*')); F = F(~[F.isdir]);
        if isempty(F), say(cfg, '   empty\n'); continue; end
        [~, ~, ext] = cellfun(@fileparts, {F.name}, 'UniformOutput', false); ext = lower(ext);
        fol = {F.folder}; uf = unique(fol, 'stable');
        say(cfg, '   %d files in %d folders\n', numel(F), numel(uf));
        for u = 1:min(numel(uf), 60)
            w = find(strcmp(fol, uf{u})); e = ext(w); ue = unique(e); s = '';
            for q = 1:numel(ue), s = [s sprintf('%s x%d  ', ue{q}, nnz(strcmp(e, ue{q})))]; end %#ok<AGROW>
            isIm = ismember(e, {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'});
            info = ''; first = F(w(1)).name;
            if any(isIm)
                j = w(find(isIm, 1)); first = F(j).name; f = fullfile(F(j).folder, F(j).name);
                try, I = imfinfo(f); info = sprintf('%dx%d %s', I(1).Width, I(1).Height, I(1).ColorType); catch, info = 'unreadable'; end
            else
                f = fullfile(F(w(1)).folder, first);
            end
            say(cfg, '   %-60s %-24s first: %-28s %s\n', strrep(uf{u}, root, '.'), s, first, info);
            FI = dir(f);
            if nCopied < 120 && ~isempty(FI) && FI(1).bytes < 5e6
                nCopied = nCopied + 1; [~, b, x] = fileparts(f);
                try, copyfile(f, fullfile(sd, sprintf('c%d_f%02d_%s%s', c, u, regexprep(b, '[^\w-]', '_'), x))); catch, end
            end
        end
        if numel(uf) > 60, say(cfg, '   ... %d more folders\n', numel(uf) - 60); end
        if contains(root, 'Ground_truth') || contains(root, '4SARSets')   % a few complete examples
            isS = contains(fullfile({F.folder}, {F.name}), 'SAR', 'IgnoreCase', true); ord = [find(isS) find(~isS)];
            for j = ord(1:min(8, numel(F)))
                f = fullfile(F(j).folder, F(j).name);
                if F(j).bytes < 5e6
                    try, copyfile(f, fullfile(sd, sprintf('c%d_ex%d_%s', c, j, regexprep(F(j).name, '[^\w.-]', '_')))); catch, end
                end
            end
        end
    end
    try, zip(fullfile(cfg.outDir, 'E26_samples.zip'), sd); catch ME, say(cfg, 'zip failed: %s\n', ME.message); end
end

%% ======================== mode: direction =================================
function direction(V, cfg, D)
    ds = unique({V.dataset}, 'stable'); idx = [];
    for d = 1:numel(ds), idx = [idx find(strcmp({V.dataset}, ds{d}), 2)]; end %#ok<AGROW>
    od = fullfile(cfg.outDir, 'direction'); if ~exist(od, 'dir'), mkdir(od); end
    types = {'SAR-optical', 'self-test'};
    N = zeros(size(cfg.methods,1), 2, 5); R3 = zeros(size(cfg.methods,1), 2);
    for v = 1:size(cfg.methods, 1)
        nm = cfg.methods{v,1};
        for ty = 1:2
            for k = 1:numel(idx)
                p = V(idx(k)); f = fullfile(od, sprintf('%s_%d_%s__%s.mat', nm, ty, p.dataset, p.name));
                if ~exist(f, 'file')
                    [Is, Io, Hgt] = loadPair(p, ty == 2); a = []; b = []; msg = '';
                    setPath(nm, D); rng(cfg.seed + k, 'twister');
                    try, r = cfg.methods{v,2}(Is, Io, struct()); a = r.putativePts1; b = r.putativePts2;
                    catch ME, msg = ME.message; end
                    setPath('', D); rng(cfg.seed + k, 'twister');
                    rA = commonRansac(double(a), double(b)); e = ckpt(rA, Hgt, size(Io), cfg);
                    n = [size(a,1), 0, 0, 0, 0];
                    if ~isempty(a)
                        n(2:5) = [nc(Hgt, a, b, 5), nc(Hgt, b, a, 5), nc(Hgt, a(:,[2 1]), b(:,[2 1]), 5), nc(Hgt, b(:,[2 1]), a(:,[2 1]), 5)];
                    end
                    save(f, 'n', 'e', 'msg');
                end
                S = load(f); N(v,ty,:) = squeeze(N(v,ty,:)) + S.n'; R3(v,ty) = R3(v,ty) + (S.e < 5);
                fprintf('  %-8s %-12s %-14s matches %4d | correct: as returned %4d, swapped lists %4d  %s\n', nm, types{ty}, p.name, S.n(1), S.n(2), S.n(3), S.msg);
            end
        end
    end
    say(cfg, '\n================ DIRECTION CHECK, %d validation pairs, sums over the pairs ================\n', numel(idx));
    say(cfg, '%-9s %-12s %9s %12s %12s %9s %9s %10s  %s\n', 'method', 'images', 'matches', 'as returned', 'lists swap', 'x/y swap', 'both', 'SR5 pairs', 'verdict');
    for v = 1:size(cfg.methods, 1)
        for ty = 1:2
            n = squeeze(N(v,ty,:))'; [c, w] = sort(n(2:5), 'descend');
            if c(1) < 10 || c(1) < 2*c(2), t = 'undecided (no order clearly better)';
            elseif w(1) == 1, t = 'order OK';
            else, t = 'ORDER WRONG - tell me'; end
            say(cfg, '%-9s %-12s %9d %12d %12d %9d %9d %7d/%-2d  %s\n', cfg.methods{v,1}, types{ty}, n, R3(v,ty), numel(idx), t);
        end
    end
end

%% ======================== mode: matches ===================================
function computeMatches(V, cfg, D)
    for v = 1:size(cfg.methods, 1)
        nm = cfg.methods{v,1}; od = fullfile(cfg.outDir, ['matches_' nm]); if ~exist(od, 'dir'), mkdir(od); end
        fprintf('\n=== putative matches: %s ===\n', nm); setPath(nm, D);
        for k = 1:numel(V)
            f = fullfile(od, sprintf('%s__%s.mat', V(k).dataset, V(k).name)); if exist(f, 'file'), continue; end
            m = struct('m1', [], 'm2', [], 'q1', [], 'q2', [], 'time', NaN, 'msg', '');
            try
                [Is, Io] = loadPair(V(k), false); rng(cfg.seed + k, 'twister');
                t0 = tic; r = cfg.methods{v,2}(Is, Io, struct()); m.time = toc(t0);
                m.m1 = r.putativePts1; m.m2 = r.putativePts2;
                if isfield(r, 'ratioPts1'), m.q1 = r.ratioPts1; m.q2 = r.ratioPts2; end
            catch ME, m.msg = ME.message; end
            save(f, '-struct', 'm');
            fprintf('  %3d/%d %-20s %5d matches %6.1f s %s\n', k, numel(V), V(k).name, size(m.m1,1), m.time, m.msg);
        end
    end
    setPath('', D);
end

%% ======================== mode: estimators ================================
function compareEstimators(V, cfg, D)
    setPath('', D);                                            % no baseline folder on the path
    say(cfg, '\n================ ESTIMATORS ON THE %d VALIDATION PAIRS ================\n', numel(V));
    say(cfg, 'A = common affine RANSAC (paper), B = guarded consensus of the proposed method\n');
    say(cfg, 'Rule fixed before the run: higher SR5, then higher SR3, then A.\n\n');
    say(cfg, '%-9s %-22s %7s %7s %7s %9s %9s  %s\n', 'method', 'matches + estimator', 'SR3', 'SR5', 'SR10', 'NCM', 'errors', 'SR5 per dataset');
    ds = unique({V.dataset}, 'stable'); od = fullfile(cfg.outDir, 'estimators'); if ~exist(od, 'dir'), mkdir(od); end
    for v = 1:size(cfg.methods, 1)
        nm = cfg.methods{v,1};
        opt = {'putative + A', 'm', @commonRansac; 'putative + B', 'm', @guardedRansac};
        if strcmp(nm, 'OS-SIFT'), opt(3:4,:) = {'ratio test + A', 'q', @commonRansac; 'ratio test + B', 'q', @guardedRansac}; end
        res = zeros(size(opt,1), 2);
        for o = 1:size(opt, 1)
            fo = fullfile(od, sprintf('%s_%d.mat', nm, o));
            if exist(fo, 'file'), S = load(fo); E = S.E; C = S.C; bad = S.bad; else
                E = inf(numel(V), 1); C = zeros(numel(V), 1); bad = 0;
                for k = 1:numel(V)
                    M = load(fullfile(cfg.outDir, ['matches_' nm], sprintf('%s__%s.mat', V(k).dataset, V(k).name)));
                    if ~isempty(M.msg), bad = bad + 1; end
                    [~, Io, Hgt] = loadPair(V(k), false); rng(cfg.seed + k, 'twister');
                    r = opt{o,3}(double(M.([opt{o,2} '1'])), double(M.([opt{o,2} '2'])));
                    E(k) = ckpt(r, Hgt, size(Io), cfg); C(k) = nc(Hgt, r.matchedPts1, r.matchedPts2, 3);
                    if mod(k, 10) == 0, fprintf('  %s, %s: %d/%d\n', nm, opt{o,1}, k, numel(V)); end
                end
                save(fo, 'E', 'C', 'bad');
            end
            s = '';
            for d = 1:numel(ds), w = strcmp({V.dataset}, ds{d}); s = [s sprintf('%s %.0f  ', regexprep(ds{d}, '^\d+\.', ''), 100*mean(E(w) < 5))]; end %#ok<AGROW>
            res(o,:) = [mean(E < 5), mean(E < 3)];
            say(cfg, '%-9s %-22s %7.1f %7.1f %7.1f %9.1f %9d  %s\n', nm, opt{o,1}, 100*mean(E<3), 100*mean(E<5), 100*mean(E<10), mean(C), bad, s);
        end
        [~, ord] = sortrows([-res, (1:size(res,1))']);
        say(cfg, '%-9s -> selected by the rule: %s\n\n', nm, opt{ord(1),1});
    end
end

%% ======================== helpers =========================================
function [I1, Io, Hgt] = loadPair(p, selfTest)
    % the same warp as in the paper; selfTest = the optical image against its own warped copy
    Is = imread(p.sar); Io = imread(p.opt); [h, w, ~] = size(Is);
    if ~isequal(size(Io, 1:2), [h w]), Io = imresize(Io, [h w]); end
    if selfTest, Is = Io; end
    C = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * p.A / C;
    I1 = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    Hgt = inv(Ac);                                             % warped image -> optical image
end

function e = ckpt(r, Hgt, sz, cfg)
    e = inf; if isempty(r.tform) || ~r.success, return; end
    [gx, gy] = meshgrid(linspace(1, sz(2), cfg.nGrid), linspace(1, sz(1), cfg.nGrid)); Q = [gx(:) gy(:)];
    e = sqrt(mean(sum((transformPointsForward(r.tform, Q) - applyH(Hgt, Q)).^2, 2)));
end

function n = nc(H, a, b, thr)
    n = 0; if isempty(a), return; end
    n = nnz(sqrt(sum((applyH(H, double(a)) - double(b)).^2, 2)) < thr);
end

function Y = applyH(H, X)
    Z = H * [X'; ones(1, size(X,1))]; Y = (Z(1:2,:) ./ Z(3,:))';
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

function say(cfg, varargin)
    s = sprintf(varargin{:}); fprintf('%s', s);
    fid = fopen(cfg.report, 'a'); fprintf(fid, '%s', s); fclose(fid);
end
