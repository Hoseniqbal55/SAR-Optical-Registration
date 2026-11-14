function [tform, inliers, stats] = progressiveConfidenceRANSAC(pts1, pts2, confidence, params)
% PROGRESSIVECONFIDENCERANSAC Progressive confidence-weighted RANSAC
%
% This implements the confidence-guided progressive sampling from Algorithm 1:
% - Temperature-annealed sampling that transitions from exploitation to exploration
% - Higher confidence matches are sampled more frequently initially
% - As iterations progress, sampling becomes more uniform (exploration)
%
% Usage:
%   [tform, inliers, stats] = progressiveConfidenceRANSAC(pts1, pts2, confidence)
%   [tform, inliers, stats] = progressiveConfidenceRANSAC(pts1, pts2, confidence, params)
%
% Inputs:
%   pts1       - Nx2 source points
%   pts2       - Nx2 target points
%   confidence - Nx1 match confidence scores (0-1, higher = better)
%   params     - Optional parameters
%
% Outputs:
%   tform   - Estimated geometric transformation
%   inliers - Nx1 logical vector indicating inliers
%   stats   - Structure with algorithm statistics
%
% Parameters:
%   params.transformType  - 'similarity', 'affine', or 'projective' (default: 'affine')
%   params.maxDistance    - Inlier threshold in pixels (default: 3.0)
%   params.maxIterations  - Maximum RANSAC iterations (default: 2000)
%   params.confidence     - Desired confidence level (default: 99.9)
%   params.T_init         - Initial temperature (default: 1.0)
%   params.T_final        - Final temperature (default: 0.1)

%% Default parameters
if nargin < 4, params = struct(); end

transformType = getParam(params, 'transformType', 'affine');
maxDist = getParam(params, 'maxDistance', 3.0);
maxIter = getParam(params, 'maxIterations', 2000);
desiredConf = getParam(params, 'confidence', 99.9);
T_init = getParam(params, 'T_init', 1.0);
T_final = getParam(params, 'T_final', 0.1);
recordTrace = getParam(params, 'recordTrace', false);   % experiment E2: record best inlier COUNT after each iteration

%% Determine minimum sample size
switch lower(transformType)
    case 'similarity'
        minPts = 2;
    case 'affine'
        minPts = 3;
    case 'projective'
        minPts = 4;
    otherwise
        error('Unknown transform type: %s', transformType);
end

N = size(pts1, 1);

%% Check if we have enough points
if N < minPts
    tform = [];
    inliers = false(N, 1);
    stats.iterations = 0;
    stats.success = false;
    stats.message = 'Not enough points for estimation';
    return;
end

%% Normalize confidence to [0,1]
if isempty(confidence)
    confidence = ones(N, 1);
end
confidence = confidence(:);
confidence = (confidence - min(confidence)) / (max(confidence) - min(confidence) + 1e-10);

%% Initialize
bestScore = 0;
bestInliers = false(N, 1);
bestModel = [];

stats.iterations = 0;
stats.sampledSets = [];
bestCnt = 0; trace = zeros(1, maxIter);

%% Main RANSAC loop with temperature annealing
for iter = 1:maxIter
    %% Compute current temperature (exponential decay)
    % T decreases from T_init to T_final over iterations
    progress = (iter - 1) / (maxIter - 1);
    T = T_init * (T_final / T_init) ^ progress;
    
    %% Compute sampling probabilities (Boltzmann distribution)
    % Higher temperature = more uniform sampling (exploration)
    % Lower temperature = concentrate on high-confidence (exploitation)
    weights = exp(confidence / T);
    probs = weights / sum(weights);
    
    %% Sample points using weighted sampling without replacement
    sampleIdx = weightedSampleWithoutReplacement(probs, minPts);
    
    %% Fit transformation model
    try
        samplePts1 = pts1(sampleIdx, :);
        samplePts2 = pts2(sampleIdx, :);
        
        % Use fitgeotform2d for MATLAB R2022b+, otherwise fitgeotrans
        try
            model = fitgeotform2d(samplePts1, samplePts2, transformType);
        catch
            % Fallback for older MATLAB versions
            model = fitgeotrans(samplePts1, samplePts2, transformType);
        end
    catch
        if recordTrace, trace(iter) = bestCnt; end
        continue;  % Degenerate configuration, skip
    end
    
    %% Evaluate model
    [distances, pts1_transformed] = computeTransformError(pts1, pts2, model);
    inlierMask = distances < maxDist;
    
    % Score: weighted sum of inliers (confidence-weighted)
    score = sum(confidence(inlierMask));
    bestCnt = max(bestCnt, sum(inlierMask));          % E2: independent of the scoring rule
    if recordTrace, trace(iter) = bestCnt; end
    
    %% Update best model
    if score > bestScore
        bestScore = score;
        bestInliers = inlierMask;
        bestModel = model;
        
        % Adaptive termination
        inlierRatio = sum(inlierMask) / N;
        if inlierRatio > 0
            requiredIters = log(1 - desiredConf/100) / log(1 - inlierRatio^minPts + 1e-10);
            maxIter = min(maxIter, ceil(requiredIters * 1.5));
        end
    end
    
    stats.iterations = iter;
end

%% Refine using all inliers
if sum(bestInliers) >= minPts
    try
        try
            tform = fitgeotform2d(pts1(bestInliers,:), pts2(bestInliers,:), transformType);
        catch
            tform = fitgeotrans(pts1(bestInliers,:), pts2(bestInliers,:), transformType);
        end
        
        % Recompute inliers with refined model
        distances = computeTransformError(pts1, pts2, tform);
        inliers = distances < maxDist;
    catch
        tform = bestModel;
        inliers = bestInliers;
    end
else
    tform = bestModel;
    inliers = bestInliers;
end

%% Output statistics
stats.success = ~isempty(tform);
stats.numInliers = sum(inliers);
stats.inlierRatio = sum(inliers) / N;
stats.finalScore = bestScore;
if recordTrace, stats.trace = trace; end

end

%% Helper functions
function sampleIdx = weightedSampleWithoutReplacement(weights, k)
    % Weighted sampling without replacement using Efraimidis-Spirakis algorithm
    n = length(weights);
    keys = rand(n, 1) .^ (1 ./ (weights + 1e-10));
    [~, sortIdx] = sort(keys, 'descend');
    sampleIdx = sortIdx(1:min(k, n));
end

function [distances, pts1_transformed] = computeTransformError(pts1, pts2, tform)
    % Compute reprojection error
    pts1_transformed = transformPointsForward(tform, pts1);
    distances = sqrt(sum((pts2 - pts1_transformed).^2, 2));
end

function val = getParam(params, field, default)
    if isfield(params, field)
        val = params.(field);
    else
        val = default;
    end
end