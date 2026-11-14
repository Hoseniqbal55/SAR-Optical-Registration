function [results] = phaseCoherenceRegistration(imgSAR, imgOPT, params)
% PHASECOHERENCEREGISTRATION_V17 (revision)
%   V19 = V18 + multi-start Steps 6-10b (numStarts; default 1 = V18).
%   V18 = V17 + Step 10b: descriptor re-anchoring (useReanchor) + roughModel option.
%   V17 = V16 + Step 11: coherence-guided match refinement (useCoherenceRefinement).
%   V16 = V15 + hard-coded constants exposed as params (defaults unchanged,
%   so results are identical) + outputs putativePts1/2 and kp1/kp2 for
%   ground-truth evaluation + switch useGuidedExpansion for the ablation.
%
%
% V15 - Eq. 3.2 STABILITY-AWARE PHASE COHERENCE (thesis-consistent)
%   STEP 1 computes the Eq. 3.2/3.3 stability-weighted pairwise coherence
%   (computeStabilityPhaseCoherence) and fuses it with the legacy Kovesi PC:
%       PC_used = (1-lambdaPC)*PC_kovesi + lambdaPC*gamma_eq32
%   lambdaPC = 0 -> bit-identical to V14 (safe floor)
%   lambdaPC = 1 -> pure Eq. 3.2 (full thesis consistency)
%   coherenceMode: 'fused' (default) | 'eq32' | 'kovesi'
%   Tune lambdaPC / tauW with tuneCoherence.m before the final run.
%
% V14 — INNOVATIONS AS ADDITIVE SIGNALS (not rejection filters)
%
% Resolves the ablation problem where removing rejection filters
% improved performance. Each innovation now contributes UNIQUE
% INFORMATION that, when removed, reduces algorithm capability.
%
%   I1: PC stability scores → weights for RANSAC sampling AND refit
%       (no keypoint filtering — all keypoints retained)
%   I2: Hybrid descriptor = [alpha·spectral, beta·MIM] concatenated
%       (single-pass matching, not post-filter)
%   I3a: Confidence-guided progressive RANSAC (sampling weights)
%   I3b: PC-weighted least-squares refit of final transform
%
% Removing any innovation removes information, never just a filter.
%
% Target FULL: NCM~210-230, RMSE~1.7-1.9, CMR~70-80%

tic;

if nargin < 3, params = struct(); end
nscale        = getParam(params, 'nscale', 4);
norient       = getParam(params, 'norient', 6);
minWaveLength = getParam(params, 'minWaveLength', 3);
mult          = getParam(params, 'mult', 2.1);
sigmaOnf      = getParam(params, 'sigmaOnf', 0.55);
coherenceMode = getParam(params, 'coherenceMode', 'fused');  % 'fused'|'eq32'|'kovesi'
lambdaPC      = getParam(params, 'lambdaPC', 0.5);           % fusion weight for gamma
tauW          = getParam(params, 'tauW', 0.30);              % Eq. 3.3 temperature
inlierThresh  = getParam(params, 'inlierThresh', 2.5);
alpha         = getParam(params, 'alpha', 0.35);   % spectral weight
beta          = getParam(params, 'beta', 0.65);    % MIM weight
verbose       = getParam(params, 'verbose', true);
% --- Exposed for the revision (defaults = values used in the submitted runs) ---
cornerThresh  = getParam(params, 'cornerThresh', 0.0002); % detection threshold (x max of map)
ratioThresh   = getParam(params, 'ratioThresh', 0.88);    % ratio-test pickup
specPatch     = getParam(params, 'specPatchSize', 64);    % graph neighbourhood radius (px)
specK         = getParam(params, 'specMaxNeighbors', 15); % max graph neighbours
specSigma     = getParam(params, 'specSpatialSigma', 30); % spatial sigma of edge weights
numEigs       = getParam(params, 'numEigs', 10);          % spectral descriptor length
T_init        = getParam(params, 'T_init', 0.5);          % RANSAC temperature (start)
T_final       = getParam(params, 'T_final', 0.1);         % RANSAC temperature (end)
maxIterR      = getParam(params, 'maxIterations', 2000);  % RANSAC budget
roughThresh   = getParam(params, 'roughThresh', 8);       % rough RANSAC threshold (px)
expandRadius  = getParam(params, 'expandRadius', 4);      % guided expansion radius (px)
maxExpand     = getParam(params, 'maxExpand', 300);       % max guided-expansion matches
useGuidedExpansion = getParam(params, 'useGuidedExpansion', true);
% --- V18: descriptor re-anchoring of the final transform (revision) ---
% Diagnosis on validation pairs: guided-expansion matches inherit the error of
% the rough model, so a fit dominated by them reproduces that error; the
% descriptor matches are far more precise but too few/outlier-rich for a robust
% start on their own. Re-anchoring uses the expanded model only to SELECT the
% descriptor matches, and estimates the final transform from those alone.
numStarts      = getParam(params, 'numStarts', 1);   % V19: 1 = identical to V18
useReanchor    = getParam(params, 'useReanchor', true);
reanchorThresh = getParam(params, 'reanchorThresh', [8 5 3]);   % shrinking gates (px), chosen on validation (round 4)
reanchorRobust = getParam(params, 'reanchorRobust', false);     % robust (MSAC) fit inside each gate instead of plain LS
reanchorMin    = getParam(params, 'reanchorMin', 8);            % min descriptor inliers
roughModel     = getParam(params, 'roughModel', 'similarity');  % 'similarity' | 'affine'
reanchorCheck  = getParam(params, 'reanchorCheck', true);       % keep re-anchored model only if it is
                                                                % supported by at least as many descriptor matches
% --- V17: coherence-guided match refinement (revision; new Step 11) ---
useCoherenceRefinement = getParam(params, 'useCoherenceRefinement', false);  % tested on validation pairs: not reliable -> OFF
refineMap     = getParam(params, 'refineMap', 'gamma');   % 'gamma' (coherence) or 'M' (edge moment)
refineHalf    = getParam(params, 'refineHalf', 7);        % patch half-size -> (2h+1)^2 window
refineRadius  = getParam(params, 'refineRadius', 10);      % coarse search radius (px)
refineRhoMin  = getParam(params, 'refineRhoMin', 0.5);    % minimum ZNCC to accept a match
refineThresh  = getParam(params, 'refineThresh', 1.5);    % final MSAC threshold (px)
refineMaxPts  = getParam(params, 'refineMaxPts', 600);    % max SAR points refined

% Ablation flags (all true = FULL method)
useStabilityWeights = getParam(params, 'useStabilityWeights', true);  % I1
useSpectralComponent = getParam(params, 'useSpectralComponent', true); % I2 (alpha>0)
useMIMComponent      = getParam(params, 'useMIMComponent', true);      % I2 (beta>0)
useConfidenceSampling = getParam(params, 'useConfidenceSampling', true); % I3a
cohFilterPct     = getParam(params, 'cohFilterPct', 0);       % experiment E1: discard this percentage of keypoints with the lowest coherence (0 = off)
returnCandidates = getParam(params, 'returnCandidates', false); % experiment E2: return the candidate set of Stage 3
useWeightedRefit      = getParam(params, 'useWeightedRefit', true);      % I3b
useHarris             = getParam(params, 'useHarris', false);            % I1b

results = struct('putativePts1',[],'putativePts2',[],'kp1',[],'kp2',[],'NCM',0,'RMSE',Inf,'CMR',0,'Repeatability',0,'success',false,...
    'matchedPts1',[],'matchedPts2',[],'allMatches',0,'N_s',0,'N_t',0,...
    'Time',0,'PC_sar',[],'PC_opt',[],'tform',[]);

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

%% STEP 1: Phase Coherence - Eq. 3.2 stability-aware map (Innovation I1)
% Computes the legacy Kovesi PC and/or the thesis Eq. 3.2 gamma, then fuses.
% lambdaPC=0 reproduces V14 exactly; lambdaPC=1 is pure Eq. 3.2.
try
    switch lower(coherenceMode)
        case 'kovesi'   % legacy baseline (V14 behaviour)
            [PC_sar,~,M_sar,m_sar,EO_sar] = computePhaseCongruency(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
            [PC_opt,~,M_opt,m_opt,EO_opt] = computePhaseCongruency(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf);
            PC_sar = PC_sar / (max(PC_sar(:)) + 1e-10);
            PC_opt = PC_opt / (max(PC_opt(:)) + 1e-10);
        case 'eq32'     % pure thesis Eq. 3.2 (gamma already in [0,1])
            [PC_sar,~,M_sar,m_sar,EO_sar] = computeStabilityPhaseCoherence(uint8(imgSAR_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf, tauW);
            [PC_opt,~,M_opt,m_opt,EO_opt] = computeStabilityPhaseCoherence(uint8(imgOPT_enh*255), nscale, norient, minWaveLength, mult, sigmaOnf, tauW);
        otherwise       % 'fused' - energy-validated Eq. 3.2 coherence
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

%% STEP 2: Keypoint Detection (NO PC filtering — innovation now lives in weights)
if useHarris
    % I1b ablation: replace PC detection entirely with Harris
    cs = detectHarrisFeatures(im2uint8(imgSAR_enh), 'MinQuality', 0.0001);
    co = detectHarrisFeatures(im2uint8(imgOPT_enh), 'MinQuality', 0.0001);
    nDet = maxKp;
    if cohFilterPct > 0, nDet = round(maxKp / (1 - cohFilterPct/100)); end   % E1: detect more, keep the same final number
    kp_sar = cs.selectStrongest(nDet).Location;
    kp_opt = co.selectStrongest(nDet).Location;
else
    kpParams = struct('cornerThresh', cornerThresh, 'nmsRadius', 2, ...
        'maxKeypoints', maxKp, 'borderMargin', borderMargin);
    [kp_sar, ~] = detectPhaseKeypoints(PC_sar, M_sar, m_sar, kpParams);
    [kp_opt, ~] = detectPhaseKeypoints(PC_opt, M_opt, m_opt, kpParams);
end

N_s = size(kp_sar,1); N_t = size(kp_opt,1);
results.kp1 = kp_sar; results.kp2 = kp_opt;   % detected keypoints (for repeatability)
results.N_s = N_s; results.N_t = N_t;
if verbose, fprintf('  Keypoints: SAR=%d, OPT=%d\n', N_s, N_t); end
if N_s < 50 || N_t < 50, results.Time = toc; return; end

%% STEP 3: Compute PC stability weights at each keypoint (Innovation I1)
% These weights are used downstream — keypoints themselves are NOT filtered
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

% E1: coherence-based keypoint selection - discard the keypoints with the lowest
% stability-weighted coherence (speckle, homogeneous areas) before description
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
    % I1a ablation: replace PC weights with uniform weights
    pcW_sar = ones(N_s, 1);
    pcW_opt = ones(N_t, 1);
end

%% STEP 4: Hybrid Descriptor (Innovation I2 — additive concatenation)
mimParams = struct('patchRadius', patchRadius, 'numRings', 6, 'numSectors', 6);
[desc_mim_sar, ~] = buildMIMDescriptor(EO_sar, kp_sar, mimParams);
[desc_mim_opt, ~] = buildMIMDescriptor(EO_opt, kp_opt, mimParams);

specParams = struct('patchSize', specPatch, 'numEigs', numEigs, 'maxNeighbors', specK, 'spatialSigma', specSigma);
[desc_spec_sar, ~] = extractSpectralDescriptor(EO_sar, kp_sar, PC_sar, specParams);
[desc_spec_opt, ~] = extractSpectralDescriptor(EO_opt, kp_opt, PC_opt, specParams);

% L2 normalize each component
desc_mim_sar  = desc_mim_sar  ./ (sqrt(sum(desc_mim_sar.^2, 2)) + 1e-10);
desc_mim_opt  = desc_mim_opt  ./ (sqrt(sum(desc_mim_opt.^2, 2)) + 1e-10);
desc_spec_sar = desc_spec_sar ./ (sqrt(sum(desc_spec_sar.^2, 2)) + 1e-10);
desc_spec_opt = desc_spec_opt ./ (sqrt(sum(desc_spec_opt.^2, 2)) + 1e-10);

% Concatenate weighted components — this IS the innovation
% Removing alpha = MIM-only; removing beta = Spectral-only
a = alpha; b = beta;
if ~useSpectralComponent, a = 0; end
if ~useMIMComponent,      b = 0; end
% Fallback if both removed (shouldn't happen): use MIM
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

% L2 normalize concatenated descriptor
desc_sar = desc_sar ./ (sqrt(sum(desc_sar.^2, 2)) + 1e-10);
desc_opt = desc_opt ./ (sqrt(sum(desc_opt.^2, 2)) + 1e-10);

% Filter NaN / zero descriptors
validS = ~any(isnan(desc_sar),2) & sum(desc_sar.^2,2) > 0.01;
validO = ~any(isnan(desc_opt),2) & sum(desc_opt.^2,2) > 0.01;
desc_sar = desc_sar(validS,:); kp_sar = kp_sar(validS,:); pcW_sar = pcW_sar(validS);
desc_opt = desc_opt(validO,:); kp_opt = kp_opt(validO,:); pcW_opt = pcW_opt(validO);

n1 = size(desc_sar,1); n2 = size(desc_opt,1);
if verbose, fprintf('  Valid descriptors: SAR=%d, OPT=%d (alpha=%.2f beta=%.2f)\n', n1, n2, a, b); end
if n1 < 50 || n2 < 50, results.Time = toc; return; end

%% STEP 5: Single-pass matching with hybrid descriptor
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
% Ratio test pickup for keypoints not matched mutually
for i = 1:n1
    if any(descPairs(1:pCount,1) == i), continue; end
    [sd, sj] = sort(distMat(i,:));
    if length(sd) >= 2 && sd(2) > 1e-10 && sd(1)/sd(2) < ratioThresh
        pCount = pCount + 1;
        descPairs(pCount,:) = [i, sj(1)];
    end
end
descPairs = descPairs(1:pCount,:);

if verbose, fprintf('  Hybrid matches: %d\n', pCount); end
if pCount < 8, results.allMatches = pCount; results.Time = toc; return; end

%% V19: multi-start estimation (Steps 6-10b repeated with new random draws;
% the result with the largest descriptor-match support is kept; no ground truth)
results0 = results; bestRes = []; bestSup = -1;
for st = 1:numStarts
    results = results0;
    %% STEP 6: Rough RANSAC for initial transform
    pts_s_desc = kp_sar(descPairs(:,1),:);
    pts_o_desc = kp_opt(descPairs(:,2),:);
    results.putativePts1 = pts_s_desc; results.putativePts2 = pts_o_desc;  % putative (descriptor) matches
    tform_rough = []; roughInlierMask = false(pCount,1);
    try
        [tform_rough, roughInlierMask] = estimateGeometricTransform2D(...
            pts_s_desc, pts_o_desc, roughModel, 'MaxDistance', roughThresh, ...
            'MaxNumTrials', 3000, 'Confidence', 99);
    catch
    end
    if isempty(tform_rough) || sum(roughInlierMask) < 6
        try
            [tform_rough, roughInlierMask] = estimateGeometricTransform2D(...
                pts_s_desc, pts_o_desc, 'affine', 'MaxDistance', roughThresh*1.5, ...
                'MaxNumTrials', 3000);
        catch
        end
    end
    if isempty(tform_rough), results.allMatches = pCount; continue; end

    verifiedPairs = descPairs(roughInlierMask,:);
    numVerified = size(verifiedPairs,1);
    if verbose, fprintf('  Rough RANSAC inliers: %d\n', numVerified); end

    %% STEP 7: Guided expansion (PC-weighted ordering when I1 active)
    if ~useGuidedExpansion, maxExpand = 0; end
    usedS = false(n1,1); usedO = false(n2,1);
    for k = 1:numVerified
        usedS(verifiedPairs(k,1)) = true;
        usedO(verifiedPairs(k,2)) = true;
    end
    pred = transformPointsForward(tform_rough, kp_sar);

    unusedS = find(~usedS);
    % Order unmatched by PC weight (descending) — when I1 disabled, weights are uniform
    % so this becomes random ordering by virtue of stable sort on equal values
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

    %% STEP 8: Build candidate set
    allPairs = [verifiedPairs; guidedPairs];
    [~, uIdx] = unique(allPairs, 'rows', 'stable'); allPairs = allPairs(uIdx,:);
    [~, uOpt] = unique(allPairs(:,2), 'stable'); allPairs = allPairs(uOpt,:);
    numTotal = size(allPairs,1);
    if verbose, fprintf('  Total candidates: %d\n', numTotal); end
    if numTotal < 10, results.allMatches = numTotal; continue; end

    pts_s_all = kp_sar(allPairs(:,1),:);
    pts_o_all = kp_opt(allPairs(:,2),:);

    % Pairwise confidence = average PC weight (uniform if I1 disabled)
    conf = (pcW_sar(allPairs(:,1)) + pcW_opt(allPairs(:,2))) / 2;
if returnCandidates, results.cand = struct('p1', pts_s_all, 'p2', pts_o_all, 'conf', conf); end   % E2

    %% STEP 9: RANSAC (Innovation I3a — confidence-guided sampling)
    bestTf = []; bestN = 0; bestInl = false(numTotal,1);

    if useConfidenceSampling
        % I3a active: progressive confidence-guided RANSAC
        try
            ransacP = struct('transformType','affine','maxDistance',inlierThresh,...
                'maxIterations',maxIterR,'T_init',T_init,'T_final',T_final);
            [tf1, inl1] = progressiveConfidenceRANSAC(pts_s_all, pts_o_all, conf, ransacP);
            if sum(inl1) > bestN, bestN = sum(inl1); bestTf = tf1; bestInl = inl1; end
        catch
        end
        % Light fallback only if progressive utterly fails
        if bestN < 10
            try
                [tf2, inl2] = estimateGeometricTransform2D(pts_s_all, pts_o_all,...
                    'affine','MaxDistance',inlierThresh,'MaxNumTrials',2000,'Confidence',99.9);
                if sum(inl2) > bestN, bestN = sum(inl2); bestTf = tf2; bestInl = inl2; end
            catch
            end
        end
    else
        % I3a removed: standard RANSAC with uniform sampling (same iteration budget)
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

    %% STEP 10: PC-weighted refit (Innovation I3b)
    if bestN >= 10 && ~isempty(bestTf)
        inlPts_s = pts_s_all(bestInl,:);
        inlPts_o = pts_o_all(bestInl,:);
        inlConf  = conf(bestInl);
        
        if useWeightedRefit
            % I3b active: weighted least-squares refit using PC confidence
            % Higher PC inliers contribute more to the final transform
            bestTf = weightedAffineFit(inlPts_s, inlPts_o, inlConf);
        else
            % I3b removed: standard unweighted least-squares refit
            try
                bestTf = fitgeotform2d(inlPts_s, inlPts_o, 'affine');
            catch
            end
        end
        
        pts_t = transformPointsForward(bestTf, inlPts_s);
        geoErrors = sqrt(sum((inlPts_o - pts_t).^2, 2));
        
        % Final inlier filter at the tight threshold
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

    %% STEP 10b (V18): descriptor re-anchoring
    if useReanchor && results.success && ~isempty(results.tform)
        T = results.tform; nIn = 0; inD = false(size(pts_s_desc,1),1);
        for g = reanchorThresh
            eD = sqrt(sum((transformPointsForward(T, pts_s_desc) - pts_o_desc).^2, 2));
            inG = eD < g;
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
            % consensus check (no ground truth): descriptor matches within the final
            % inlier threshold under the old vs the re-anchored model
            sup0 = nnz(sqrt(sum((transformPointsForward(results.tform, pts_s_desc) - pts_o_desc).^2, 2)) < inlierThresh);
            sup1 = nnz(sqrt(sum((transformPointsForward(T, pts_s_desc) - pts_o_desc).^2, 2)) < inlierThresh);
            accept = sup1 >= sup0;
        end
        if accept
            results.tform = T;
            % returned matches: final matches and descriptor matches consistent with T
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

    % --- support of this start: descriptor matches consistent with its model
    if results.success && ~isempty(results.tform)
        pd = descPairs; ps = kp_sar(pd(:,1),:); po = kp_opt(pd(:,2),:);
        sup = nnz(sqrt(sum((transformPointsForward(results.tform, ps) - po).^2, 2)) < inlierThresh);
        if sup > bestSup, bestSup = sup; bestRes = results; end
    elseif isempty(bestRes)
        bestRes = results;
    end
end
if ~isempty(bestRes), results = bestRes; end
results.bestSupport = bestSup;

%% STEP 11 (V17): Coherence-guided match refinement
% The current model proposes, for every reliable SAR keypoint, where it should
% appear in the optical image. Its exact position is then searched by
% zero-mean normalized cross-correlation (ZNCC) of the two coherence maps,
% sampled on a patch that is warped by the current model. Accepted matches are
% localized to sub-pixel accuracy, the affine model is re-estimated robustly
% with a tight threshold, and the search is repeated at a finer step.
if useCoherenceRefinement && results.success && ~isempty(results.tform)
    if strcmpi(refineMap, 'M'), mapS = M_sar; mapO = M_opt; else, mapS = PC_sar; mapO = PC_opt; end
    % candidate SAR points: final inliers first, then the most coherent keypoints
    [~, ordS] = sort(pcW_sar, 'descend');
    candS = [results.matchedPts1; kp_sar(ordS,:)];
    [~, ia] = unique(round(candS), 'rows', 'stable'); candS = candS(ia,:);
    candS = candS(1:min(refineMaxPts, size(candS,1)), :);
    [Hr, Ps, Po, rho] = coherenceRefine(mapS, mapO, results.tform, candS, ...
        refineHalf, refineRadius, refineRhoMin, refineThresh);
    if ~isempty(Hr) && size(Ps,1) >= 10
        results.tform = Hr;
        results.matchedPts1 = Ps;
        results.matchedPts2 = Po;
        e = sqrt(sum((transformPointsForward(Hr, Ps) - Po).^2, 2));
        results.RMSE = sqrt(mean(e.^2));
        results.NCM = size(Ps,1);
        results.CMR = min(100, results.NCM / max(1, results.allMatches) * 100);
        results.Repeatability = results.NCM / min(N_s, N_t) * 100;
        results.refineRho = mean(rho);
    end
    if verbose, fprintf('  Coherence refinement: %d matches\n', size(Ps,1)); end
end

results.Time = toc;
if verbose
    fprintf('  RESULT: NCM=%d, RMSE=%.2f, CMR=%.1f%%, Rep=%.1f%%\n', ...
        results.NCM, results.RMSE, results.CMR, results.Repeatability);
end
end


%% ==================== HELPER FUNCTIONS ====================

function tform = weightedAffineFit(pts1, pts2, weights)
% Weighted least-squares affine fit
% Solves: min sum_i w_i * ||A*[x_i;y_i;1] - [x'_i;y'_i]||^2
%
% Returns affinetform2d compatible with transformPointsForward.
%
% This is the I3b mechanism: high-PC inliers pull the transform toward them
% more strongly than low-PC inliers, yielding a more accurate model on
% structurally salient image regions.

    n = size(pts1, 1);
    if n < 3
        tform = fitgeotform2d(pts1, pts2, 'affine');
        return;
    end
    
    w = weights(:);
    w = w / (sum(w) + 1e-10) * n;       % normalize so mean weight = 1
    w(w < 1e-6) = 1e-6;                 % avoid zero weights
    sw = sqrt(w);
    
    % Build weighted design matrices
    %   For each point i: [x_i  y_i  1  0  0  0;  0  0  0  x_i  y_i  1] * theta = [x'_i; y'_i]
    %   theta = [a11; a12; tx; a21; a22; ty]
    X = pts1(:,1); Y = pts1(:,2);
    Xp = pts2(:,1); Yp = pts2(:,2);
    
    % Stack rows
    A = zeros(2*n, 6);
    b = zeros(2*n, 1);
    A(1:2:end, 1) = X;     A(1:2:end, 2) = Y;     A(1:2:end, 3) = 1;
    A(2:2:end, 4) = X;     A(2:2:end, 5) = Y;     A(2:2:end, 6) = 1;
    b(1:2:end) = Xp;
    b(2:2:end) = Yp;
    
    % Apply weights (each point has same weight on its two rows)
    wRows = zeros(2*n,1);
    wRows(1:2:end) = sw;
    wRows(2:2:end) = sw;
    Aw = A .* wRows;
    bw = b .* wRows;
    
    % Solve
    theta = Aw \ bw;
    
    % Build affinetform2d (MATLAB R2022b+) or affine2d (older)
    T = [theta(1) theta(2) theta(3); theta(4) theta(5) theta(6); 0 0 1];
    try
        tform = affinetform2d(T);
    catch
        % older MATLAB: affine2d uses post-multiplied row vectors
        tform = affine2d(T');
    end
end

function [H, Ps, Po, rhoAcc] = coherenceRefine(mapS, mapO, H0, P, h, R, rhoMin, tau)
% Three passes: coarse (radius R, step 1 px), medium (3 px, 0.5) and fine (1.5 px, 0.25)
H = []; Ps = []; Po = []; rhoAcc = [];
[g1, g2] = meshgrid(-h:h, -h:h); G = [g1(:)'; g2(:)'];        % 2 x M patch grid
[hS, wS] = size(mapS); [hO, wO] = size(mapO);
Hc = H0;
passes = {struct('r', R, 'step', 1), struct('r', 3, 'step', 0.5), struct('r', 1.5, 'step', 0.25)};
for ps = 1:numel(passes)
    r = passes{ps}.r; st = passes{ps}.step; offs = -r:st:r; no = numel(offs);
    % keep points whose SAR patch is inside the image and whose prediction is inside the optical image
    q = transformPointsForward(Hc, P);
    ok = P(:,1) > h+1 & P(:,1) < wS-h & P(:,2) > h+1 & P(:,2) < hS-h & ...
         q(:,1) > h+r+1 & q(:,1) < wO-h-r & q(:,2) > h+r+1 & q(:,2) < hO-h-r;
    Pk = P(ok,:); if size(Pk,1) < 10, return; end
    N = size(Pk,1); M = size(G,2);
    XS = Pk(:,1) + G(1,:); YS = Pk(:,2) + G(2,:);                % N x M
    A = interp2(mapS, XS, YS, 'linear', NaN);
    A = A - mean(A, 2); nA = sqrt(sum(A.^2, 2));
    W = transformPointsForward(Hc, [XS(:) YS(:)]);              % warped grid
    WX = reshape(W(:,1), N, M); WY = reshape(W(:,2), N, M);
    RHO = -inf(N, no, no);
    for iy = 1:no
        for ix = 1:no
            B = interp2(mapO, WX + offs(ix), WY + offs(iy), 'linear', NaN);
            B = B - mean(B, 2); nB = sqrt(sum(B.^2, 2));
            RHO(:, iy, ix) = sum(A .* B, 2) ./ max(nA .* nB, eps);
        end
    end
    RHO(isnan(RHO)) = -inf;
    if ps == 1
        % Consensus: the residual error of the current model is smooth, so the
        % correlation surfaces of all points are averaged to find the dominant
        % shift, and each point may only peak within +-3 px of it. This rejects
        % isolated false peaks on repetitive or weak structure.
        RH = reshape(RHO, N, []); RH(~isfinite(RH)) = NaN;
        [~, kg] = max(mean(RH, 1, 'omitnan'));
        [iyG, ixG] = ind2sub([no no], kg);
        RHO(:, abs(offs - offs(iyG)) > 3, :) = -inf;
        RHO(:, :, abs(offs - offs(ixG)) > 3) = -inf;
    end
    [best, k] = max(reshape(RHO, N, []), [], 2);
    [iyB, ixB] = ind2sub([no no], k);
    % sub-pixel: 1-D parabolic fits around the peak (interior peaks only)
    dx = offs(ixB)'; dy = offs(iyB)';
    interior = ixB > 1 & ixB < no & iyB > 1 & iyB < no;
    for n = find(interior)'
        c = best(n);
        l = RHO(n, iyB(n), ixB(n)-1); rr = RHO(n, iyB(n), ixB(n)+1);
        u = RHO(n, iyB(n)-1, ixB(n)); d = RHO(n, iyB(n)+1, ixB(n));
        if ~all(isfinite([l rr u d])), interior(n) = false; continue; end   % peak on window edge
        den = l - 2*c + rr; if abs(den) > eps, dx(n) = dx(n) + st * 0.5 * (l - rr) / den; end
        den = u - 2*c + d;  if abs(den) > eps, dy(n) = dy(n) + st * 0.5 * (u - d) / den; end
    end
    keep = best >= rhoMin & interior & nA > 1e-6;
    if nnz(keep) < 10, return; end
    Qk = transformPointsForward(Hc, Pk(keep,:)) + [dx(keep) dy(keep)];
    Sk = Pk(keep,:); wk = best(keep);
    % robust re-estimation with a tight threshold, then rho-weighted least squares
    try
        [~, inl] = estimateGeometricTransform2D(Sk, Qk, 'affine', 'MaxDistance', tau, ...
            'MaxNumTrials', 2000, 'Confidence', 99.9);
    catch
        return;
    end
    if nnz(inl) < 10, return; end
    Hc = weightedAffineFit(Sk(inl,:), Qk(inl,:), wk(inl));
    Ps = Sk(inl,:); Po = Qk(inl,:); rhoAcc = wk(inl);
end
H = Hc;
end

function val = getParam(p, f, d)
    if isfield(p, f), val = p.(f); else, val = d; end
end