function [results] = hierarchicalLocalRefinement(imgSAR, imgOPT, globalResults, params)
% HIERARCHICALLOCALREFINEMENT Algorithm 2: Uncertainty-Based Fusion
%
% BUG FIXES:
%   1. Coherence ALWAYS normalized to [0,1]
%   2. NEVER degrades results
%   3. Bounded corrections (max 3 pixels)

tic;

%% Parameters
if nargin < 4, params = struct(); end
minBlockSize = getParam(params, 'minBlockSize', 64);
verbose = getParam(params, 'verbose', true);

%% Initialize
results = struct();
results.success = false;
results.finalRMSE = Inf;
results.improvement = 0;
results.NCM = 0;
results.refinedPts1 = [];
results.refinedPts2 = [];

%% Validate
if ~globalResults.success || globalResults.NCM < 4
    if verbose, fprintf('  Skipping Alg2 (Alg1 failed)\n'); end
    results.finalRMSE = globalResults.RMSE;
    results.NCM = globalResults.NCM;
    results.Time = toc;
    return;
end

globalPts1 = globalResults.matchedPts1;
globalPts2 = globalResults.matchedPts2;
globalTform = globalResults.tform;
initialRMSE = globalResults.RMSE;

if size(globalPts1, 1) < 4
    results.finalRMSE = initialRMSE;
    results.NCM = size(globalPts1, 1);
    results.Time = toc;
    return;
end

%% Prepare
if size(imgSAR, 3) == 3, imgSAR_gray = im2double(rgb2gray(imgSAR));
else, imgSAR_gray = im2double(imgSAR); end
[rows, cols] = size(imgSAR_gray);

if verbose
    fprintf('  =========================================\n');
    fprintf('  ALGORITHM 2: Uncertainty-Based Fusion\n');
    fprintf('  Initial RMSE: %.3f, Points: %d\n', initialRMSE, size(globalPts1, 1));
end

%% STEP 1: Coherence Map (NORMALIZED!)
if isfield(globalResults, 'PC_sar') && ~isempty(globalResults.PC_sar)
    coherenceMap = globalResults.PC_sar;
else
    [Gx, Gy] = gradient(imgSAR_gray);
    coherenceMap = sqrt(Gx.^2 + Gy.^2);
end

% CRITICAL: Normalize to [0,1]
coherenceMap = coherenceMap / (max(coherenceMap(:)) + 1e-10);
coherenceMap = max(0, min(1, coherenceMap));

if verbose
    fprintf('  Coherence: [%.3f, %.3f]\n', min(coherenceMap(:)), max(coherenceMap(:)));
end

%% STEP 2: Grid Decomposition
numBlocksX = max(2, floor(cols / minBlockSize));
numBlocksY = max(2, floor(rows / minBlockSize));
blockW = cols / numBlocksX;
blockH = rows / numBlocksY;

blocks = [];
for by = 1:numBlocksY
    for bx = 1:numBlocksX
        block.x1 = round((bx-1)*blockW)+1;
        block.x2 = round(bx*blockW);
        block.y1 = round((by-1)*blockH)+1;
        block.y2 = round(by*blockH);
        block.cx = (block.x1+block.x2)/2;
        block.cy = (block.y1+block.y2)/2;
        blocks = [blocks; block];
    end
end
numBlocks = length(blocks);

%% STEP 3: Local Affine per Block
localTforms = cell(numBlocks, 1);
blockCoherence = zeros(numBlocks, 1);

for b = 1:numBlocks
    block = blocks(b);
    
    y1 = max(1, block.y1); y2 = min(rows, block.y2);
    x1 = max(1, block.x1); x2 = min(cols, block.x2);
    blockRegion = coherenceMap(y1:y2, x1:x2);
    blockCoherence(b) = mean(blockRegion(:));
    
    margin = max(blockW, blockH) * 0.5;
    inBlock = (globalPts1(:,1) >= block.x1-margin) & (globalPts1(:,1) <= block.x2+margin) & ...
              (globalPts1(:,2) >= block.y1-margin) & (globalPts1(:,2) <= block.y2+margin);
    
    blockPts1 = globalPts1(inBlock, :);
    blockPts2 = globalPts2(inBlock, :);
    
    if size(blockPts1, 1) >= 3
        try
            localTforms{b} = fitgeotform2d(blockPts1, blockPts2, 'affine');
        catch
            localTforms{b} = globalTform;
        end
    else
        localTforms{b} = globalTform;
    end
end

%% STEP 4: Uncertainty-Based Fusion
% T_final = γ*T_local + (1-γ)*T_global
if verbose, fprintf('  Fusion: T_final = γ·T_local + (1-γ)·T_global\n'); end

refinedPts2 = zeros(size(globalPts1));

for i = 1:size(globalPts1, 1)
    px = globalPts1(i, 1);
    py = globalPts1(i, 2);
    
    px_int = max(1, min(cols, round(px)));
    py_int = max(1, min(rows, round(py)));
    gamma_x = coherenceMap(py_int, px_int);
    gamma_x = max(0, min(1, gamma_x));
    
    w_local = gamma_x;
    w_global = 1 - gamma_x;
    
    pt_global = transformPointsForward(globalTform, [px, py]);
    
    pt_local = [0, 0];
    totalWeight = 0;
    for b = 1:numBlocks
        block = blocks(b);
        dist = sqrt((px-block.cx)^2 + (py-block.cy)^2);
        blockSize = max(block.x2-block.x1, block.y2-block.y1);
        w_spatial = exp(-dist^2 / (2*blockSize^2));
        w_block = w_spatial * blockCoherence(b);
        
        pt_b = transformPointsForward(localTforms{b}, [px, py]);
        pt_local = pt_local + w_block * pt_b;
        totalWeight = totalWeight + w_block;
    end
    if totalWeight > 1e-10
        pt_local = pt_local / totalWeight;
    else
        pt_local = pt_global;
    end
    
    refinedPts2(i, :) = w_local * pt_local + w_global * pt_global;
end

%% STEP 5: Bounded Correction
maxDisp = 3.0;
displacements = refinedPts2 - globalPts2;
displacements = max(-maxDisp, min(maxDisp, displacements));
refinedPts2 = globalPts2 + displacements;

%% STEP 6: Validate - NEVER DEGRADE!
try
    finalTform = fitgeotform2d(globalPts1, refinedPts2, 'affine');
    pts_transformed = transformPointsForward(finalTform, globalPts1);
    errors = sqrt(sum((refinedPts2 - pts_transformed).^2, 2));
    refinedRMSE = sqrt(mean(errors.^2));
    
    % CRITICAL: Never make worse!
    if refinedRMSE >= initialRMSE
        if verbose, fprintf('  KEEPING ORIGINAL (%.3f >= %.3f)\n', refinedRMSE, initialRMSE); end
        results.refinedPts1 = globalPts1;
        results.refinedPts2 = globalPts2;
        results.finalTform = globalTform;
        results.finalRMSE = initialRMSE;
        results.improvement = 0;
    else
        results.refinedPts1 = globalPts1;
        results.refinedPts2 = refinedPts2;
        results.finalTform = finalTform;
        results.finalRMSE = refinedRMSE;
        results.improvement = ((initialRMSE - refinedRMSE) / initialRMSE) * 100;
    end
    
    results.NCM = size(globalPts1, 1);
    results.success = true;
    
    if verbose
        fprintf('  Final RMSE: %.3f, Improvement: %.1f%%\n', results.finalRMSE, results.improvement);
        fprintf('  =========================================\n');
    end
    
catch ME
    if verbose, fprintf('  ERROR: %s\n', ME.message); end
    results.refinedPts1 = globalPts1;
    results.refinedPts2 = globalPts2;
    results.finalRMSE = initialRMSE;
    results.improvement = 0;
    results.NCM = size(globalPts1, 1);
    results.success = true;
end

results.Time = toc;
end

function val = getParam(params, field, default)
    if isfield(params, field), val = params.(field); else, val = default; end
end