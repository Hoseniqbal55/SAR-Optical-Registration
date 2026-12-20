%% E2_ransac_iterations.m  -  Experiment E2 (contribution 3: confidence-guided sampling)
% Question: does confidence-guided (Boltzmann) sampling reach the model in FEWER ITERATIONS than
% uniform sampling? The method itself is NOT changed: for every test pair, the final method (V20)
% is run once to obtain its Stage-3 candidate set; then the SAME RANSAC function is run 10 times
% with the confidence weights and 10 times with uniform weights (identical seeds), recording the best
% inlier count after every iteration.
% Measure: iterations until a model with at least 90 % of the largest consensus found for that pair
% is reached (2001 = not reached within the 2000-iteration budget).
% Rule fixed IN ADVANCE: contribution (3) is claimed as an efficiency gain only if confidence-guided
% sampling needs significantly fewer iterations (paired Wilcoxon signed-rank test, p < 0.05) on the
% successfully registered test pairs.
% Run from the repository folder:  >> E2_ransac_iterations      (about 2-3 hours)
clear; close all; restoredefaultpath; cd(fileparts(fileparts(mfilename('fullpath')))); addpath('functions', 'baselines');
GT = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets\GT_Evaluation';
S0 = load(fullfile(GT, 'PairList.mat')); P = S0.P; S = P(strcmp({P.split}, 'test'));
prm = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55,'coherenceMode','eq32','tauW',0.30, ...
             'lambdaPC',0.5,'inlierThresh',3.0,'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2, ...
             'useHarris',true,'returnCandidates',true);
rp  = struct('transformType','affine','maxDistance',3.0,'maxIterations',2000,'T_init',0.5,'T_final',0.1,'recordTrace',true);
nSeed = 10; nMax = 2000;
T = table('Size',[numel(S) 8], 'VariableTypes',{'string','string','double','double','double','double','double','logical'}, ...
          'VariableNames',{'dataset','name','nCand','refInliers','itConf','itUnif','gtError','success'});
for k = 1:numel(S)
    Is = imread(S(k).sar); Io = imread(S(k).opt);
    [h, w, ~] = size(Is); C = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * S(k).A / C;
    Isw = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0); Hgt = inv(Ac);
    rng(2026 + k, 'twister');                                   % identical to Evaluate_GT
    r = phaseCoherenceRegistration(Isw, Io, prm);
    T.dataset(k) = S(k).dataset; T.name(k) = S(k).name;
    T.itConf(k) = NaN; T.itUnif(k) = NaN; T.refInliers(k) = 0; T.gtError(k) = NaN; T.success(k) = false;
    % ground-truth error of the method's final transformation (same checkpoints as the evaluation)
    if isfield(r,'tform') && ~isempty(r.tform)
        [gx, gy] = meshgrid(linspace(1,w,10), linspace(1,h,10)); G = [gx(:) gy(:)];
        Ggt = G * Hgt(1:2,1:2)' + Hgt(1:2,3)';
        T.gtError(k) = sqrt(mean(sum((transformPointsForward(r.tform, G) - Ggt).^2, 2)));
        T.success(k) = T.gtError(k) < 3;
    end
    if ~isfield(r,'cand') || size(r.cand.p1,1) < 10, fprintf('%3d %-16s %-14s no candidate set\n', k, S(k).dataset, S(k).name); continue; end
    p1 = r.cand.p1; p2 = r.cand.p2; cf = r.cand.conf(:); n = size(p1,1); T.nCand(k) = n;
    trC = zeros(nSeed, nMax); trU = zeros(nSeed, nMax);
    for s = 1:nSeed
        rng(100000*k + s, 'twister'); [~,~,st] = progressiveConfidenceRANSAC(p1, p2, cf, rp);        trC(s,:) = st.trace;
        rng(100000*k + s, 'twister'); [~,~,st] = progressiveConfidenceRANSAC(p1, p2, ones(n,1), rp); trU(s,:) = st.trace;   % uniform sampling
    end
    ref = max([trC(:); trU(:)]); T.refInliers(k) = ref;
    if ref < 10, continue; end
    tgt = ceil(0.9 * ref);
    reach = @(tr) arrayfun(@(i) firstOr(find(tr(i,:) >= tgt, 1), nMax + 1), 1:size(tr,1));
    T.itConf(k) = median(reach(trC)); T.itUnif(k) = median(reach(trU));
    fprintf('%3d %-16s %-14s cand=%4d ref=%4d  conf=%6.0f  uniform=%6.0f  gtErr=%6.2f\n', k, S(k).dataset, S(k).name, n, ref, T.itConf(k), T.itUnif(k), T.gtError(k));
end
writetable(T, 'E2_ransac_iterations.csv'); save('E2_ransac_iterations.mat', 'T');

%% summary
for grp = ["all pairs with a consensus of >= 10", "successfully registered pairs (< 3 px)"]
    if startsWith(grp, "all"), v = ~isnan(T.itConf); else, v = ~isnan(T.itConf) & T.success; end
    c = T.itConf(v); u = T.itUnif(v);
    fprintf('\n%s: n = %d\n', grp, nnz(v));
    fprintf('  median iterations  confidence-guided %.0f   uniform %.0f   (reduction %.0f %%)\n', median(c), median(u), 100*(1 - median(c)/median(u)));
    fprintf('  confidence-guided faster on %d of %d pairs, slower on %d\n', nnz(c < u), numel(c), nnz(c > u));
    if numel(c) >= 6, fprintf('  Wilcoxon signed-rank p = %.4g\n', signrank(c, u)); end
end
disp('Saved E2_ransac_iterations.csv / .mat');

function v = firstOr(x, d)
    if isempty(x), v = d; else, v = x; end
end
