function [results] = phaseCoherenceRegistrationE22(imgSAR, imgOPT, params)
% PHASECOHERENCEREGISTRATIONE22 = phaseCoherenceRegistrationE19 + two more fine-alignment criteria (E22):
%     'absncc' : absolute value of the NCC of the intensities (polarity-free NCC)
%     'mi'     : mutual information of the intensities (16 x 16 joint histogram per window)
%   computed by fineSimilarity2.m. All other behaviour is identical to E19 / E11.
% PHASECOHERENCEREGISTRATIONE19 = phaseCoherenceRegistrationE11 + several fine-alignment
% criteria computed on the SAME rough result (E19 ablation). With params.fineModes unset
% it is identical to phaseCoherenceRegistrationE11.
%   fineModes : cell array, e.g. {'none','ncc','pck','gamma','cmpc'}. For each entry the
%               fine alignment is applied to the same rough transform and keypoints:
%     'none'  : rough transform only
%     'ncc'   : NCC of the intensities
%     'pck'   : NCC of Kovesi phase-congruency maps (computed here for this purpose)
%     'gamma' : NCC of the per-image stability coherence maps (gamma, submitted paper)
%     'cmpc'  : cross-modal phase coherence (final method)
%   results.fineT{j} = transform for fineModes{j} (rough transform if fine alignment fails),
%   results.fineInl(j) = inliers of the refit (0 = kept the rough transform).
% PHASECOHERENCEREGISTRATIONE11 = phaseCoherenceRegistrationE9 + fineScaleMin (E11).
%   fineMode 'swcmpc' : stability-weighted cross-modal phase coherence (Eq. 2 weights of
%                  both images applied to the phase difference), see fineSimilarity.m
%   fineScaleMin : for fineMode 'cmpc'/'swcmpc', only log-Gabor scales >= fineScaleMin are used
%                  (1 = all scales, as in E9). Coarser scales are less affected by speckle.
% PHASECOHERENCEREGISTRATIONE9  = phaseCoherenceRegistrationE8 + fine alignment (E9).
%   With the defaults it is identical to the final method.
%   E9 options (applied after the final transform has been estimated):
%     fineMode   : 'none' (default) | 'cmpc' | 'ncc' | 'pc'
%                  For up to fineN SAR keypoints, the optical position predicted by
%                  the final transform is shifted on an integer grid of +-fineRadius
%                  px (sub-pixel by parabola fit) to the maximum of a similarity
%                  between the SAR window and the optical window (window warped by
%                  the linear part of the transform). An affine model is then fitted
%                  to the shifted points (RANSAC, fineThresh px) and replaces the
%                  final transform if it has >= 20 inliers.
%                  'cmpc' : cross-modal phase coherence (phase coherence BETWEEN the
%                           SAR and optical images, all log-Gabor bands)
%                  'ncc'  : normalised cross-correlation of the intensities
%                  'pc'   : normalised cross-correlation of the phase-congruency maps
%     fineHalf (8), fineRadius (3), fineThresh (1.5), fineN (300): fixed in advance.
% PHASECOHERENCEREGISTRATIONE8  = phaseCoherenceRegistrationE7 + guarded rough RANSAC (E8).
%   With the defaults it is identical to the final method.
%   E8 option:
%     roughGuard : true = the rough similarity model is estimated by a RANSAC that
%                  (a) rejects degenerate samples (the two sampled matches must be
%                      >= 5 px apart in both images, scale within roughScale),
%                  (b) counts support ONE-TO-ONE (number of distinct SAR and distinct
%                      optical keypoints among the inliers), so that one optical
%                      keypoint proposed as candidate by many SAR keypoints ("hub")
%                      cannot create a false model,
%                  (c) refits on a one-to-one inlier set.
%     roughScale : allowed scale of the rough model, default [0.5 2] (generic, not
%                  derived from the synthetic transforms).
% PHASECOHERENCEREGISTRATIONE7  = phaseCoherenceRegistrationE6 + stronger rough estimation (E7).
%   With the defaults below it is identical to the final method.
%   E7 options (all for the rough model of Stage 2):
%     roughTrials  : maximum RANSAC trials of the rough model (default 3000)
%     roughConf    : RANSAC confidence of the rough model (default 99)
%     roughSubsets : [] (default) = one RANSAC on all descriptor matches.
%                    e.g. [300 1000 Inf] = progressive sampling: RANSAC is run on the
%                    300, 1000 and all matches with the smallest descriptor distance;
%                    every model is scored on ALL matches and the best one is kept.
%     computeCM    : false skips the cross-modal coherence scores of E6 (faster).
% PHASECOHERENCEREGISTRATIONE6  = phaseCoherenceRegistrationCM + multi-hypothesis options (E6).
%   With numStarts = 1 and topK = 1 (defaults) it is identical to the final method.
%   E6 options:
%     numStarts : number of geometric hypotheses. With hypMode 'seq' each new start
%                 runs the rough RANSAC only on descriptor matches that were NOT
%                 inliers of an earlier hypothesis (sequential RANSAC), so the
%                 hypotheses are different models, not repeats of the same one.
%     topK      : each SAR keypoint also proposes its 2nd..topK-th nearest optical
%                 descriptor (more correct matches enter, but also more outliers).
%   Every successful hypothesis is returned in results.hyp (tform, matched points,
%   descriptor support, cross-modal phase coherence of the model), so that the
%   selection rule (support vs coherence) can be compared on identical hypotheses.
%   results.cmScore = cross-modal phase coherence of the returned model.
%
%   Original header (CM version):
%   Identical to phaseCoherenceRegistration (functions_E) when params.cmMode = 'off'
%   (default). The disabled V17 Step 11 (useCoherenceRefinement, default false) is
%   not included. New options (revision round 2):
%     cmMode : 'off'    - final method, unchanged
%              'conf'   - correspondence confidence (sampling + weighted refit of
%                         Stage 3) = cross-modal phase coherence instead of the
%                         per-image coherence weights
%              'select' - Stage 4 uses only the descriptor-level correspondences
%                         with the highest cross-modal coherence (fraction cmKeep)
%              'both'   - 'conf' and 'select'
%     cmHalf : window half size (default 7 -> 15 x 15 sampling points)
%     cmKeep : fraction of descriptor-level correspondences kept in 'select'

tic;

if nargin < 3, params = struct(); end
nscale        = getParam(params, 'nscale', 4);
norient       = getParam(params, 'norient', 6);
minWaveLength = getParam(params, 'minWaveLength', 3);
mult          = getParam(params, 'mult', 2.1);
sigmaOnf      = getParam(params, 'sigmaOnf', 0.55);
coherenceMode = getParam(params, 'coherenceMode', 'fused');  % 'fused'|'eq32'|'kovesi'
lambdaPC      = getParam(params, 'lambdaPC', 0.5);
tauW          = getParam(params, 'tauW', 0.30);
inlierThresh  = getParam(params, 'inlierThresh', 2.5);
alpha         = getParam(params, 'alpha', 0.35);
beta          = getParam(params, 'beta', 0.65);
verbose       = getParam(params, 'verbose', true);
cornerThresh  = getParam(params, 'cornerThresh', 0.0002);
ratioThresh   = getParam(params, 'ratioThresh', 0.88);
specPatch     = getParam(params, 'specPatchSize', 64);
specK         = getParam(params, 'specMaxNeighbors', 15);
specSigma     = getParam(params, 'specSpatialSigma', 30);
numEigs       = getParam(params, 'numEigs', 10);
T_init        = getParam(params, 'T_init', 0.5);
T_final       = getParam(params, 'T_final', 0.1);
maxIterR      = getParam(params, 'maxIterations', 2000);
roughThresh   = getParam(params, 'roughThresh', 8);
expandRadius  = getParam(params, 'expandRadius', 4);
maxExpand     = getParam(params, 'maxExpand', 300);
useGuidedExpansion = getParam(params, 'useGuidedExpansion', true);
numStarts      = getParam(params, 'numStarts', 1);
useReanchor    = getParam(params, 'useReanchor', true);
reanchorThresh = getParam(params, 'reanchorThresh', [8 5 3]);
reanchorRobust = getParam(params, 'reanchorRobust', false);
reanchorMin    = getParam(params, 'reanchorMin', 8);
roughModel     = getParam(params, 'roughModel', 'similarity');
reanchorCheck  = getParam(params, 'reanchorCheck', true);
useStabilityWeights   = getParam(params, 'useStabilityWeights', true);
useSpectralComponent  = getParam(params, 'useSpectralComponent', true);
useMIMComponent       = getParam(params, 'useMIMComponent', true);
useConfidenceSampling = getParam(params, 'useConfidenceSampling', true);
cohFilterPct     = getParam(params, 'cohFilterPct', 0);
returnCandidates = getParam(params, 'returnCandidates', false);
useWeightedRefit = getParam(params, 'useWeightedRefit', true);
useHarris        = getParam(params, 'useHarris', false);
% --- revision round 2: cross-modal phase coherence ---
cmMode = getParam(params, 'cmMode', 'off');
cmHalf = getParam(params, 'cmHalf', 7);
cmKeep = getParam(params, 'cmKeep', 0.5);
topK    = getParam(params, 'topK', 1);
hypMode = getParam(params, 'hypMode', 'seq');
roughTrials  = getParam(params, 'roughTrials', 3000);
roughConf    = getParam(params, 'roughConf', 99);
roughSubsets = getParam(params, 'roughSubsets', []);
computeCM    = getParam(params, 'computeCM', true);
roughGuard   = getParam(params, 'roughGuard', false);
roughScale   = getParam(params, 'roughScale', [0.5 2]);
fineMode     = getParam(params, 'fineMode', 'none');
fineHalf     = getParam(params, 'fineHalf', 8);
fineRadius   = getParam(params, 'fineRadius', 3);
fineThresh   = getParam(params, 'fineThresh', 1.5);
fineN        = getParam(params, 'fineN', 300);
fineScaleMin = getParam(params, 'fineScaleMin', 1);
hyp = struct('tform',{},'m1',{},'m2',{},'sup',{},'cm',{});
cmConf   = any(strcmp(cmMode, {'conf','both'}));
cmSelect = any(strcmp(cmMode, {'select','both'}));

results = struct('putativePts1',[],'putativePts2',[],'kp1',[],'kp2',[],'NCM',0,'RMSE',Inf,'CMR',0,'Repeatability',0,'success',false,...
    'matchedPts1',[],'matchedPts2',[],'allMatches',0,'N_s',0,'N_t',0,...
    'Time',0,'PC_sar',[],'PC_opt',[],'tform',[],'hyp',[],'cmScore',NaN);

%% Preprocess
if size(imgSAR,3)==3, imgSAR_gray=rgb2gray(imgSAR); else, imgSAR_gray=imgSAR; end
if size(imgOPT,3)==3, imgOPT_gray=rgb2gray(imgOPT); else, imgOPT_gray=imgOPT; end
imgSAR_gray = im2double(imgSAR_gray);
imgOPT_gray = im2double(imgOPT_gray);
[rows, cols] = size(imgSAR_gray);

if min(rows, cols) >= 512
    patchRadius = 48; maxKp = 3500; borderMargin = 50;
elseif min(rows, cols) >= 400
    patchRadius = 40; maxKp = 2800; borderMargin = 40;
else
    patchRadius = 32; maxKp = 2200; borderMargin = 35;
end

if verbose, fprintf('  Image: %dx%d\n', cols, rows); end

try
    imgSAR_enh = adapthisteq(imgSAR_gray, 'ClipLimit', 0.02);
    imgOPT_enh = adapthisteq(imgOPT_gray, 'ClipLimit', 0.02);
catch
    imgSAR_enh = imgSAR_gray; imgOPT_enh = imgOPT_gray;
end

%% STEP 1: phase maps
try
    switch lower(coherenceMode)
        case 'kovesi'
            [PC_sar,~,M_sar,m_sar,EO_sar] = computePhaseCongruency(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
            [PC_opt,~,M_opt,m_opt,EO_opt] = computePhaseCongruency(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
            PC_sar = PC_sar / (max(PC_sar(:)) + 1e-10);
            PC_opt = PC_opt / (max(PC_opt(:)) + 1e-10);
        case 'eq32'
            [PC_sar,~,M_sar,m_sar,EO_sar] = computeStabilityPhaseCoherence(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf, tauW);
            [PC_opt,~,M_opt,m_opt,EO_opt] = computeStabilityPhaseCoherence(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf, tauW);
        otherwise
            [PCk_sar,~,Mk_sar,mk_sar,EO_sar] = computePhaseCongruency(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
            [PCk_opt,~,Mk_opt,mk_opt,EO_opt] = computePhaseCongruency(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
            [G_sar,~,Mg_sar,mg_sar]   = computeStabilityPhaseCoherence(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf, tauW);
            [G_opt,~,Mg_opt,mg_opt]   = computeStabilityPhaseCoherence(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf, tauW);
            PCk_sar = PCk_sar / (max(PCk_sar(:)) + 1e-10);
            PCk_opt = PCk_opt / (max(PCk_opt(:)) + 1e-10);
            PC_sar = (1 - lambdaPC) * PCk_sar + lambdaPC * G_sar;
            PC_opt = (1 - lambdaPC) * PCk_opt + lambdaPC * G_opt;
            M_sar  = (1 - lambdaPC) * (Mk_sar / (max(Mk_sar(:)) + 1e-10)) + lambdaPC * Mg_sar;
            M_opt  = (1 - lambdaPC) * (Mk_opt / (max(Mk_opt(:)) + 1e-10)) + lambdaPC * Mg_opt;
            m_sar  = (1 - lambdaPC) * (mk_sar / (max(mk_sar(:)) + 1e-10)) + lambdaPC * mg_sar;
            m_opt  = (1 - lambdaPC) * (mk_opt / (max(mk_opt(:)) + 1e-10)) + lambdaPC * mg_opt;
    end
catch ME
    if verbose, fprintf('  PC Error: %s\n', ME.message); end
    results.Time = toc; return;
end
results.PC_sar = PC_sar; results.PC_opt = PC_opt;

%% STEP 2: keypoints
if useHarris
    cs = detectHarrisFeatures(im2uint8(imgSAR_enh), 'MinQuality', 0.0001);
    co = detectHarrisFeatures(im2uint8(imgOPT_enh), 'MinQuality', 0.0001);
    nDet = maxKp;
    if cohFilterPct > 0, nDet = round(maxKp / (1 - cohFilterPct/100)); end
    kp_sar = cs.selectStrongest(nDet).Location;
    kp_opt = co.selectStrongest(nDet).Location;
else
    kpParams = struct('cornerThresh', cornerThresh, 'nmsRadius', 2, ...
        'maxKeypoints', maxKp, 'borderMargin', borderMargin);
    [kp_sar, ~] = detectPhaseKeypoints(PC_sar, M_sar, m_sar, kpParams);
    [kp_opt, ~] = detectPhaseKeypoints(PC_opt, M_opt, m_opt, kpParams);
end

N_s = size(kp_sar,1); N_t = size(kp_opt,1);
results.kp1 = kp_sar; results.kp2 = kp_opt;
results.N_s = N_s; results.N_t = N_t;
if verbose, fprintf('  Keypoints: SAR=%d, OPT=%d\n', N_s, N_t); end
if N_s < 50 || N_t < 50, results.Time = toc; return; end

%% STEP 3: keypoint weights
pcW_sar = zeros(N_s, 1);
for i = 1:N_s
    px = max(1, min(cols, round(kp_sar(i,1))));
    py = max(1, min(rows, round(kp_sar(i,2))));
    pcW_sar(i) = PC_sar(py, px);
end
pcW_opt = zeros(N_t, 1);
for i = 1:N_t
    px = max(1, min(cols, round(kp_opt(i,1))));
    py = max(1, min(rows, round(kp_opt(i,2))));
    pcW_opt(i) = PC_opt(py, px);
end

if cohFilterPct > 0
    keepS = pcW_sar >= prctile(pcW_sar, cohFilterPct);
    keepO = pcW_opt >= prctile(pcW_opt, cohFilterPct);
    kp_sar = kp_sar(keepS,:); pcW_sar = pcW_sar(keepS);
    kp_opt = kp_opt(keepO,:); pcW_opt = pcW_opt(keepO);
    N_s = size(kp_sar,1); N_t = size(kp_opt,1);
    results.kp1 = kp_sar; results.kp2 = kp_opt; results.N_s = N_s; results.N_t = N_t;
    if N_s < 50 || N_t < 50, results.Time = toc; return; end
end

if ~useStabilityWeights
    pcW_sar = ones(N_s, 1);
    pcW_opt = ones(N_t, 1);
end

%% STEP 4: hybrid descriptor
mimParams = struct('patchRadius', patchRadius, 'numRings', 6, 'numSectors', 6);
[desc_mim_sar, ~] = buildMIMDescriptor(EO_sar, kp_sar, mimParams);
[desc_mim_opt, ~] = buildMIMDescriptor(EO_opt, kp_opt, mimParams);

specParams = struct('patchSize', specPatch, 'numEigs', numEigs, 'maxNeighbors', specK, 'spatialSigma', specSigma);
[desc_spec_sar, ~] = extractSpectralDescriptor(EO_sar, kp_sar, PC_sar, specParams);
[desc_spec_opt, ~] = extractSpectralDescriptor(EO_opt, kp_opt, PC_opt, specParams);

desc_mim_sar  = desc_mim_sar  ./ (sqrt(sum(desc_mim_sar.^2, 2)) + 1e-10);
desc_mim_opt  = desc_mim_opt  ./ (sqrt(sum(desc_mim_opt.^2, 2)) + 1e-10);
desc_spec_sar = desc_spec_sar ./ (sqrt(sum(desc_spec_sar.^2, 2)) + 1e-10);
desc_spec_opt = desc_spec_opt ./ (sqrt(sum(desc_spec_opt.^2, 2)) + 1e-10);

a = alpha; b = beta;
if ~useSpectralComponent, a = 0; end
if ~useMIMComponent,      b = 0; end
if a == 0 && b == 0, b = 1.0; end

if a == 0
    desc_sar = b * desc_mim_sar;
    desc_opt = b * desc_mim_opt;
elseif b == 0
    desc_sar = a * desc_spec_sar;
    desc_opt = a * desc_spec_opt;
else
    desc_sar = [a * desc_spec_sar, b * desc_mim_sar];
    desc_opt = [a * desc_spec_opt, b * desc_mim_opt];
end

desc_sar = desc_sar ./ (sqrt(sum(desc_sar.^2, 2)) + 1e-10);
desc_opt = desc_opt ./ (sqrt(sum(desc_opt.^2, 2)) + 1e-10);

validS = ~any(isnan(desc_sar),2) & sum(desc_sar.^2,2) > 0.01;
validO = ~any(isnan(desc_opt),2) & sum(desc_opt.^2,2) > 0.01;
desc_sar = desc_sar(validS,:); kp_sar = kp_sar(validS,:); pcW_sar = pcW_sar(validS);
desc_opt = desc_opt(validO,:); kp_opt = kp_opt(validO,:); pcW_opt = pcW_opt(validO);

n1 = size(desc_sar,1); n2 = size(desc_opt,1);
if verbose, fprintf('  Valid descriptors: SAR=%d, OPT=%d (alpha=%.2f beta=%.2f)\n', n1, n2, a, b); end
if n1 < 50 || n2 < 50, results.Time = toc; return; end

%% STEP 5: matching
distMat = pdist2(desc_sar, desc_opt, 'euclidean');
[~, nn1to2] = min(distMat, [], 2);
[~, nn2to1] = min(distMat, [], 1);

descPairs = zeros(n1, 2); pCount = 0;
for i = 1:n1
    j = nn1to2(i);
    if nn2to1(j) == i
        pCount = pCount + 1;
        descPairs(pCount,:) = [i, j];
    end
end
for i = 1:n1
    if any(descPairs(1:pCount,1) == i), continue; end
    [sd, sj] = sort(distMat(i,:));
    if length(sd) >= 2 && sd(2) > 1e-10 && sd(1)/sd(2) < ratioThresh
        pCount = pCount + 1;
        descPairs(pCount,:) = [i, sj(1)];
    end
end
descPairs = descPairs(1:pCount,:);
if topK > 1                                                    % E6: k nearest candidates per SAR keypoint
    [~, ord] = sort(distMat, 2);
    kk = min(topK, n2);
    extra = [repelem((1:n1)', kk, 1), reshape(ord(:,1:kk)', [], 1)];
    descPairs = unique([descPairs; extra], 'rows', 'stable');
    pCount = size(descPairs, 1);
end
dPair = distMat(sub2ind(size(distMat), descPairs(:,1), descPairs(:,2)));   % E7: descriptor distance per match

if verbose, fprintf('  Hybrid matches: %d\n', pCount); end
if pCount < 8, results.allMatches = pCount; results.Time = toc; return; end

results0 = results; bestRes = []; bestSup = -1;
availMask = true(pCount,1);                                % E6: matches still free for a new hypothesis
for st = 1:numStarts
    idxA = find(availMask);
    if numel(idxA) < 8, break; end
    results = results0;
    %% STEP 6: rough model
    pts_s_desc = kp_sar(descPairs(:,1),:);
    pts_o_desc = kp_opt(descPairs(:,2),:);
    results.putativePts1 = pts_s_desc; results.putativePts2 = pts_o_desc;
    tform_rough = []; roughInlierMask = false(pCount,1);
    try
        if roughGuard                                          % E8: guarded, one-to-one rough RANSAC
            [tform_rough, inA] = guardedSimilarityRansac(pts_s_desc(idxA,:), pts_o_desc(idxA,:), ...
                roughThresh, roughTrials, roughScale);
            if ~isempty(tform_rough), roughInlierMask(idxA(inA)) = true; end
        elseif isempty(roughSubsets)
            [tform_rough, mA] = estimateGeometricTransform2D(...
                pts_s_desc(idxA,:), pts_o_desc(idxA,:), roughModel, 'MaxDistance', roughThresh, ...
                'MaxNumTrials', roughTrials, 'Confidence', roughConf);
            roughInlierMask = false(pCount,1); roughInlierMask(idxA(mA)) = true;
        else                                                   % E7: progressive sampling by descriptor distance
            [~, ordD] = sort(dPair(idxA), 'ascend'); bestRough = -1;
            for nS = roughSubsets
                sub = idxA(ordD(1:min(nS, numel(idxA))));
                if numel(sub) < 8, continue; end
                try
                    tf = estimateGeometricTransform2D(pts_s_desc(sub,:), pts_o_desc(sub,:), roughModel, ...
                        'MaxDistance', roughThresh, 'MaxNumTrials', roughTrials, 'Confidence', roughConf);
                    eA = sqrt(sum((transformPointsForward(tf, pts_s_desc(idxA,:)) - pts_o_desc(idxA,:)).^2, 2));
                    inA = eA < roughThresh;
                    if nnz(inA) > bestRough
                        bestRough = nnz(inA); tform_rough = tf;
                        roughInlierMask = false(pCount,1); roughInlierMask(idxA(inA)) = true;
                    end
                catch
                end
            end
        end
    catch
    end
    if ~roughGuard && (isempty(tform_rough) || sum(roughInlierMask) < 6)
        try
            [tform_rough, mA] = estimateGeometricTransform2D(...
                pts_s_desc(idxA,:), pts_o_desc(idxA,:), 'affine', 'MaxDistance', roughThresh*1.5, ...
                'MaxNumTrials', 3000);
            roughInlierMask = false(pCount,1); roughInlierMask(idxA(mA)) = true;
        catch
        end
    end
    if isempty(tform_rough), results.allMatches = pCount; break; end
    if strcmp(hypMode, 'seq'), availMask(roughInlierMask) = false; end
    Lrough = linearPart(tform_rough);                          % local geometry for the coherence windows

    verifiedPairs = descPairs(roughInlierMask,:);
    numVerified = size(verifiedPairs,1);
    if verbose, fprintf('  Rough RANSAC inliers: %d\n', numVerified); end

    %% STEP 7: guided expansion
    if ~useGuidedExpansion, maxExpand = 0; end
    usedS = false(n1,1); usedO = false(n2,1);
    for k = 1:numVerified
        usedS(verifiedPairs(k,1)) = true;
        usedO(verifiedPairs(k,2)) = true;
    end
    pred = transformPointsForward(tform_rough, kp_sar);

    unusedS = find(~usedS);
    [~, sortIdx] = sort(pcW_sar(unusedS), 'descend');
    unusedS = unusedS(sortIdx);

    expandCount = 0;
    guidedPairs = zeros(maxExpand, 2);
    for k = 1:length(unusedS)
        if expandCount >= maxExpand, break; end
        i = unusedS(k);
        d = sqrt(sum((kp_opt - pred(i,:)).^2, 2));
        d(usedO) = inf;
        [md, j] = min(d);
        if md < expandRadius
            expandCount = expandCount + 1;
            guidedPairs(expandCount,:) = [i, j];
            usedS(i) = true; usedO(j) = true;
        end
    end
    guidedPairs = guidedPairs(1:expandCount,:);
    if verbose, fprintf('  Guided expansion: +%d\n', expandCount); end

    %% STEP 8: candidate set
    allPairs = [verifiedPairs; guidedPairs];
    [~, uIdx] = unique(allPairs, 'rows', 'stable'); allPairs = allPairs(uIdx,:);
    [~, uOpt] = unique(allPairs(:,2), 'stable'); allPairs = allPairs(uOpt,:);
    numTotal = size(allPairs,1);
    if verbose, fprintf('  Total candidates: %d\n', numTotal); end
    if numTotal < 10, results.allMatches = numTotal; continue; end

    pts_s_all = kp_sar(allPairs(:,1),:);
    pts_o_all = kp_opt(allPairs(:,2),:);

    conf = (pcW_sar(allPairs(:,1)) + pcW_opt(allPairs(:,2))) / 2;
    if cmConf                                                  % cross-modal phase coherence as confidence
        conf = crossModalCoherence(EO_sar, EO_opt, pts_s_all, pts_o_all, Lrough, cmHalf);
    end
    if returnCandidates, results.cand = struct('p1', pts_s_all, 'p2', pts_o_all, 'conf', conf); end

    %% STEP 9: RANSAC
    bestTf = []; bestN = 0; bestInl = false(numTotal,1);
    if useConfidenceSampling
        try
            ransacP = struct('transformType','affine','maxDistance',inlierThresh,...
                'maxIterations',maxIterR,'T_init',T_init,'T_final',T_final);
            [tf1, inl1] = progressiveConfidenceRANSAC(pts_s_all, pts_o_all, conf, ransacP);
            if sum(inl1) > bestN, bestN = sum(inl1); bestTf = tf1; bestInl = inl1; end
        catch
        end
        if bestN < 10
            try
                [tf2, inl2] = estimateGeometricTransform2D(pts_s_all, pts_o_all,...
                    'affine','MaxDistance',inlierThresh,'MaxNumTrials',2000,'Confidence',99.9);
                if sum(inl2) > bestN, bestN = sum(inl2); bestTf = tf2; bestInl = inl2; end
            catch
            end
        end
    else
        try
            [tf2, inl2] = estimateGeometricTransform2D(pts_s_all, pts_o_all,...
                'affine','MaxDistance',inlierThresh,'MaxNumTrials',2000,'Confidence',99.9);
            if sum(inl2) > bestN, bestN = sum(inl2); bestTf = tf2; bestInl = inl2; end
        catch
        end
        try
            [tf3, inl3] = estimateGeometricTransform2D(pts_s_all, pts_o_all,...
                'similarity','MaxDistance',inlierThresh,'MaxNumTrials',2000,'Confidence',99.9);
            if sum(inl3) > bestN, bestN = sum(inl3); bestTf = tf3; bestInl = inl3; end
        catch
        end
    end

    %% STEP 10: weighted refit
    if bestN >= 10 && ~isempty(bestTf)
        inlPts_s = pts_s_all(bestInl,:);
        inlPts_o = pts_o_all(bestInl,:);
        inlConf  = conf(bestInl);
        if useWeightedRefit
            bestTf = weightedAffineFit(inlPts_s, inlPts_o, inlConf);
        else
            try
                bestTf = fitgeotform2d(inlPts_s, inlPts_o, 'affine');
            catch
            end
        end
        pts_t = transformPointsForward(bestTf, inlPts_s);
        geoErrors = sqrt(sum((inlPts_o - pts_t).^2, 2));
        goodMask = geoErrors < inlierThresh;
        if sum(goodMask) >= 10
            finalPts_s = inlPts_s(goodMask,:);
            finalPts_o = inlPts_o(goodMask,:);
            finalConf  = inlConf(goodMask);
            if useWeightedRefit
                bestTf = weightedAffineFit(finalPts_s, finalPts_o, finalConf);
            else
                try, bestTf = fitgeotform2d(finalPts_s, finalPts_o, 'affine'); catch, end
            end
            pts_t2 = transformPointsForward(bestTf, finalPts_s);
            finalErrors = sqrt(sum((finalPts_o - pts_t2).^2, 2));
            finalRMSE = sqrt(mean(finalErrors.^2));
            finalNCM = size(finalPts_s,1);
        else
            finalPts_s = inlPts_s;
            finalPts_o = inlPts_o;
            finalRMSE = sqrt(mean(geoErrors.^2));
            finalNCM = bestN;
        end
        results.NCM = finalNCM;
        results.RMSE = finalRMSE;
        results.matchedPts1 = finalPts_s;
        results.matchedPts2 = finalPts_o;
        results.tform = bestTf;
        results.allMatches = numTotal;
        results.CMR = min(100, (finalNCM / max(1, numTotal)) * 100);
        results.Repeatability = (finalNCM / min(N_s, N_t)) * 100;
        results.success = (finalNCM >= 10 && finalRMSE < 5);
    end

    %% STEP 10b: progressive descriptor refinement
    if useReanchor && results.success && ~isempty(results.tform)
        selD = true(size(pts_s_desc,1),1);
        if cmSelect                                            % keep the most coherent descriptor matches
            cmD = crossModalCoherence(EO_sar, EO_opt, pts_s_desc, pts_o_desc, linearPart(results.tform), cmHalf);
            selD = cmD >= quantile(cmD, 1 - cmKeep);
        end
        T = results.tform; nIn = 0; inD = false(size(pts_s_desc,1),1);
        for g = reanchorThresh
            eD = sqrt(sum((transformPointsForward(T, pts_s_desc) - pts_o_desc).^2, 2));
            inG = eD < g & selD;
            if nnz(inG) < reanchorMin, break; end
            try
                if reanchorRobust
                    idx = find(inG);
                    [~, inl] = estgeotform2d(pts_s_desc(idx,:), pts_o_desc(idx,:), 'affine', ...
                        'MaxDistance', inlierThresh, 'MaxNumTrials', 2000, 'Confidence', 99.9);
                    if nnz(inl) < reanchorMin, break; end
                    inG = false(size(inG)); inG(idx(inl)) = true;
                end
                T = fitgeotform2d(pts_s_desc(inG,:), pts_o_desc(inG,:), 'affine');
                inD = inG; nIn = nnz(inG);
            catch
                break;
            end
        end
        accept = nIn >= reanchorMin;
        if accept && reanchorCheck
            sup0 = nnz(sqrt(sum((transformPointsForward(results.tform, pts_s_desc) - pts_o_desc).^2, 2)) < inlierThresh);
            sup1 = nnz(sqrt(sum((transformPointsForward(T, pts_s_desc) - pts_o_desc).^2, 2)) < inlierThresh);
            accept = sup1 >= sup0;
        end
        if accept
            results.tform = T;
            eF = sqrt(sum((transformPointsForward(T, results.matchedPts1) - results.matchedPts2).^2, 2));
            keepF = eF < inlierThresh;
            M1 = [results.matchedPts1(keepF,:); pts_s_desc(inD,:)];
            M2 = [results.matchedPts2(keepF,:); pts_o_desc(inD,:)];
            [~, iu] = unique(round([M1 M2]*100), 'rows', 'stable');
            results.matchedPts1 = M1(iu,:); results.matchedPts2 = M2(iu,:);
            e = sqrt(sum((transformPointsForward(T, results.matchedPts1) - results.matchedPts2).^2, 2));
            results.NCM = size(results.matchedPts1,1);
            results.RMSE = sqrt(mean(e.^2));
            results.reanchorInliers = nIn;
        end
        if verbose, fprintf('  Re-anchoring: %d descriptor inliers\n', nIn); end
    end

    if results.success && ~isempty(results.tform)
        pd = descPairs; ps = kp_sar(pd(:,1),:); po = kp_opt(pd(:,2),:);
        sup = nnz(sqrt(sum((transformPointsForward(results.tform, ps) - po).^2, 2)) < inlierThresh);
        hyp(end+1) = struct('tform', results.tform, 'm1', results.matchedPts1, 'm2', results.matchedPts2, ...
            'sup', sup, 'cm', cmIf(computeCM, EO_sar, EO_opt, kp_sar, results.tform, cmHalf, rows, cols)); %#ok<AGROW>
        if sup > bestSup, bestSup = sup; bestRes = results; end
    elseif isempty(bestRes)
        bestRes = results;
    end
end
if ~isempty(bestRes), results = bestRes; end
results.bestSupport = bestSup;
results.hyp = hyp;
if results.success && ~isempty(results.tform)
    results.cmScore = cmIf(computeCM, EO_sar, EO_opt, kp_sar, results.tform, cmHalf, rows, cols);
end
results.fineInliers = 0;
fineModes = getParam(params, 'fineModes', {});
if ~isempty(fineModes)                                                         % E19 ablation
    nm = numel(fineModes); results.fineT = cell(1, nm); results.fineInl = zeros(1, nm);
    T0 = results.tform; [results.fineT{:}] = deal(T0);
    if results.success && ~isempty(T0)
        keepB = true(size(EO_sar));
        PCk_s = []; PCk_o = []; st = rng;   % same random state for every criterion
        for j = 1:nm
            md = fineModes{j}; Tf = []; nF = 0; rng(st);
            switch md
                case 'none'
                case 'ncc'
                    [Tf, nF] = fineAlign('ncc', T0, kp_sar, imgSAR_enh, imgOPT_enh, [], [], {}, {}, rows, cols, fineHalf, fineRadius, fineThresh, fineN);
                case 'pck'
                    if isempty(PCk_s)
                        PCk_s = computePhaseCongruency(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
                        PCk_o = computePhaseCongruency(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
                        PCk_s = PCk_s / (max(PCk_s(:)) + 1e-10); PCk_o = PCk_o / (max(PCk_o(:)) + 1e-10);
                    end
                    [Tf, nF] = fineAlign('pc', T0, kp_sar, imgSAR_enh, imgOPT_enh, PCk_s, PCk_o, {}, {}, rows, cols, fineHalf, fineRadius, fineThresh, fineN);
                case 'gamma'
                    [Tf, nF] = fineAlign('pc', T0, kp_sar, imgSAR_enh, imgOPT_enh, PC_sar, PC_opt, {}, {}, rows, cols, fineHalf, fineRadius, fineThresh, fineN);
                case 'absncc'
                    [Tf, nF] = fineAlign('absncc', T0, kp_sar, imgSAR_enh, imgOPT_enh, [], [], {}, {}, rows, cols, fineHalf, fineRadius, fineThresh, fineN);
                case 'mi'
                    [Tf, nF] = fineAlign('mi', T0, kp_sar, imgSAR_enh, imgOPT_enh, [], [], {}, {}, rows, cols, fineHalf, fineRadius, fineThresh, fineN);
                case 'cmpc'
                    [Tf, nF] = fineAlign('cmpc', T0, kp_sar, imgSAR_enh, imgOPT_enh, PC_sar, PC_opt, EO_sar(keepB), EO_opt(keepB), rows, cols, fineHalf, fineRadius, fineThresh, fineN);
                otherwise
                    error('unknown fine mode %s', md);
            end
            if ~isempty(Tf), results.fineT{j} = Tf; results.fineInl(j) = nF; end
        end
    end
end
if isempty(fineModes) && ~strcmp(fineMode, 'none') && results.success && ~isempty(results.tform)   % E9: fine alignment
    keepB = true(size(EO_sar)); keepB(1:min(fineScaleMin-1, size(EO_sar,1)), :) = false;   % EO{scale, orientation}
    [Tf, nF] = fineAlign(fineMode, results.tform, kp_sar, imgSAR_enh, imgOPT_enh, PC_sar, PC_opt, ...
        EO_sar(keepB), EO_opt(keepB), rows, cols, fineHalf, fineRadius, fineThresh, fineN);
    results.fineInliers = nF;
    if ~isempty(Tf), results.tform = Tf; end
end

results.Time = toc;
if verbose
    fprintf('  RESULT: NCM=%d, RMSE=%.2f, CMR=%.1f%%, Rep=%.1f%%\n', ...
        results.NCM, results.RMSE, results.CMR, results.Repeatability);
end
end

%% ==================== HELPERS ====================
function [T, nInl] = fineAlign(mode, T0, kp, Is, Io, PCs, PCo, EOs, EOo, rows, cols, h, R, thr, nMax)
    % E9: shift each predicted correspondence to the similarity maximum, refit affine
    T = []; nInl = 0;
    q0 = transformPointsForward(T0, kp);
    m = h + R + 3;
    in = kp(:,1) > m & kp(:,1) < cols-m & kp(:,2) > m & kp(:,2) < rows-m & ...
         q0(:,1) > m & q0(:,1) < cols-m & q0(:,2) > m & q0(:,2) < rows-m;
    p = kp(in,:); q0 = q0(in,:);
    if size(p,1) < 20, return; end
    if size(p,1) > nMax
        sel = round(linspace(1, size(p,1), nMax)); p = p(sel,:); q0 = q0(sel,:);
    end
    n = size(p,1);
    [S, D] = fineSimilarity2(mode, p, q0, linearPart(T0), h, R, Is, Io, PCs, PCo, EOs, EOo);
    [~, jb] = max(S, [], 2); d = D(jb,:);
    ok = abs(d(:,1)) < R & abs(d(:,2)) < R;                     % peak inside the search window
    w = 2*R + 1; sub = zeros(n,2);
    for i = find(ok)'
        [r, c] = ind2sub([w w], jb(i));                         % r: dy index, c: dx index
        Sm = reshape(S(i,:), w, w);
        sub(i,1) = parab(Sm(r, c-1), Sm(r, c), Sm(r, c+1));
        sub(i,2) = parab(Sm(r-1, c), Sm(r, c), Sm(r+1, c));
    end
    q = q0 + d + sub;
    p = p(ok,:); q = q(ok,:);
    if size(p,1) < 20, return; end
    try
        [~, inl] = estimateGeometricTransform2D(p, q, 'affine', 'MaxDistance', thr, 'MaxNumTrials', 2000, 'Confidence', 99.9);
    catch
        return;
    end
    nInl = nnz(inl);
    if nInl < 20, return; end
    T = fitgeotform2d(p(inl,:), q(inl,:), 'affine');
end

function o = parab(a, b, c)
    den = a - 2*b + c;
    if abs(den) < 1e-12, o = 0; else, o = max(-0.5, min(0.5, 0.5 * (a - c) / den)); end
end

function [tf, inl] = guardedSimilarityRansac(p, q, thr, trials, sRange)
    % E8: RANSAC for a similarity model with degeneracy guards and one-to-one support
    n = size(p,1); tf = []; inl = false(n,1);
    if n < 3, return; end
    kS = round(p(:,1)*10) * 1e6 + round(p(:,2)*10);         % keypoint identity keys
    kO = round(q(:,1)*10) * 1e6 + round(q(:,2)*10);
    P = p'; Q = q'; best = 0; bestM = [];
    for t = 1:trials
        ij = randperm(n, 2); i = ij(1); j = ij(2);
        dp = p(j,:) - p(i,:); dq = q(j,:) - q(i,:);
        np_ = hypot(dp(1), dp(2)); nq_ = hypot(dq(1), dq(2));
        if np_ < 5 || nq_ < 5, continue; end                 % same or adjacent keypoints
        sc = nq_ / np_; if sc < sRange(1) || sc > sRange(2), continue; end
        a = atan2(dq(2), dq(1)) - atan2(dp(2), dp(1));
        R = sc * [cos(a) -sin(a); sin(a) cos(a)];
        tt = q(i,:)' - R * p(i,:)';
        m = sum((R*P + tt - Q).^2, 1)' < thr^2;
        c = nnz(m);
        if c <= best, continue; end                          % one-to-one count <= raw count
        c = min(numel(unique(kS(m))), numel(unique(kO(m))));
        if c > best, best = c; bestM = m; end
    end
    if best < 6, return; end
    for it = 1:2                                             % refit on a one-to-one set
        idx = find(bestM);
        if numel(idx) < 3, tf = []; return; end
        if it == 1
            r = zeros(numel(idx),1);
        else
            r = sqrt(sum((transformPointsForward(tf, p(idx,:)) - q(idx,:)).^2, 2));
        end
        [~, o] = sort(r); idx = idx(o);
        [~, f1] = unique(kS(idx), 'stable'); idx = idx(f1);
        [~, f2] = unique(kO(idx), 'stable'); idx = idx(f2);
        if numel(idx) < 3, tf = []; return; end
        try
            tf = fitgeotform2d(p(idx,:), q(idx,:), 'similarity');
        catch
            tf = []; return;
        end
        L = linearPart(tf); sc = sqrt(abs(det(L)));
        if sc < sRange(1) || sc > sRange(2), tf = []; return; end
        e = sqrt(sum((transformPointsForward(tf, p) - q).^2, 2));
        bestM = e < thr;
    end
    idx = find(bestM); [~, o] = sort(e(idx)); idx = idx(o);  % final one-to-one inlier set
    [~, f1] = unique(kS(idx), 'stable'); idx = idx(f1);
    [~, f2] = unique(kO(idx), 'stable'); idx = idx(f2);
    inl = false(n,1); inl(idx) = true;
    if nnz(inl) < 6, tf = []; inl = false(n,1); end
end

function s = cmIf(doIt, EOs, EOo, kp, tf, h, rows, cols)
    if doIt, s = modelCoherence(EOs, EOo, kp, tf, h, rows, cols); else, s = NaN; end
end

function s = modelCoherence(EOs, EOo, kp, tf, h, rows, cols)
    % cross-modal phase coherence of a whole model: mean over (up to) 400 SAR
    % keypoints mapped into the optical image by tf; 0 if the model maps the
    % points outside the optical image
    n = min(400, size(kp,1)); s = 0;
    if n < 30, return; end
    p = kp(round(linspace(1, size(kp,1), n)), :);
    q = transformPointsForward(tf, p);
    in = q(:,1) > h+1 & q(:,1) < cols-h & q(:,2) > h+1 & q(:,2) < rows-h;
    if nnz(in) < 30, return; end
    s = mean(crossModalCoherence(EOs, EOo, p(in,:), q(in,:), linearPart(tf), h)) * nnz(in) / n;
end

function L = linearPart(tf)
    % 2x2 linear part of any 2-D transformation object (old or new MATLAB classes)
    c0 = transformPointsForward(tf, [0 0]);
    L = [(transformPointsForward(tf, [1 0]) - c0)', (transformPointsForward(tf, [0 1]) - c0)'];
end

function tform = weightedAffineFit(pts1, pts2, weights)
    n = size(pts1, 1);
    if n < 3
        tform = fitgeotform2d(pts1, pts2, 'affine');
        return;
    end
    w = weights(:);
    w = w / (sum(w) + 1e-10) * n;
    w(w < 1e-6) = 1e-6;
    sw = sqrt(w);
    X = pts1(:,1); Y = pts1(:,2);
    Xp = pts2(:,1); Yp = pts2(:,2);
    A = zeros(2*n, 6);
    b = zeros(2*n, 1);
    A(1:2:end, 1) = X;     A(1:2:end, 2) = Y;     A(1:2:end, 3) = 1;
    A(2:2:end, 4) = X;     A(2:2:end, 5) = Y;     A(2:2:end, 6) = 1;
    b(1:2:end) = Xp;
    b(2:2:end) = Yp;
    wRows = zeros(2*n,1);
    wRows(1:2:end) = sw;
    wRows(2:2:end) = sw;
    Aw = A .* wRows;
    bw = b .* wRows;
    theta = Aw \ bw;
    T = [theta(1) theta(2) theta(3); theta(4) theta(5) theta(6); 0 0 1];
    try
        tform = affinetform2d(T);
    catch
        tform = affine2d(T');
    end
end

function val = getParam(p, f, d)
    if isfield(p, f), val = p.(f); else, val = d; end
end
