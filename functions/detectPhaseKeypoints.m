function [keypoints, numKps] = detectPhaseKeypoints(PC, M, m, params)
% DETECTPHASEKEYPOINTS - FIXED: More keypoints for better matching

if nargin < 4, params = struct(); end

cornerThresh = getParam(params, 'cornerThresh', 0.0002);  % Very low
nmsRadius = getParam(params, 'nmsRadius', 2);
maxKeypoints = getParam(params, 'maxKeypoints', 6000);
borderMargin = getParam(params, 'borderMargin', 10);

[rows, cols] = size(PC);

%% Combined feature map
PC_norm = PC / (max(PC(:)) + 1e-10);
m_norm = m / (max(m(:)) + 1e-10);
M_norm = M / (max(M(:)) + 1e-10);

featureMap = 0.4 * PC_norm + 0.3 * m_norm + 0.3 * M_norm;

%% Multi-scale detection
scales = [1.0, 0.7, 0.5];
allCandidates_x = [];
allCandidates_y = [];
allResponses = [];

for s = 1:length(scales)
    scale = scales(s);
    
    if scale < 1.0
        featureMap_scaled = imresize(featureMap, scale);
    else
        featureMap_scaled = featureMap;
    end
    
    thresh = cornerThresh * max(featureMap_scaled(:));
    candidateMap = featureMap_scaled > thresh;
    localMax = imregionalmax(featureMap_scaled);
    candidateMap = candidateMap & localMax;
    
    scaledMargin = max(3, round(borderMargin * scale));
    candidateMap(1:scaledMargin, :) = false;
    candidateMap(end-scaledMargin+1:end, :) = false;
    candidateMap(:, 1:scaledMargin) = false;
    candidateMap(:, end-scaledMargin+1:end) = false;
    
    [yCoords, xCoords] = find(candidateMap);
    
    if ~isempty(yCoords)
        if scale < 1.0
            xCoords = round(xCoords / scale);
            yCoords = round(yCoords / scale);
            xCoords = max(1, min(cols, xCoords));
            yCoords = max(1, min(rows, yCoords));
        end
        
        responses = zeros(length(yCoords), 1);
        for i = 1:length(yCoords)
            responses(i) = featureMap(yCoords(i), xCoords(i));
        end
        
        allCandidates_x = [allCandidates_x; xCoords];
        allCandidates_y = [allCandidates_y; yCoords];
        allResponses = [allResponses; responses];
    end
end

xCoords = allCandidates_x;
yCoords = allCandidates_y;
responses = allResponses;

%% Fallback
if isempty(yCoords)
    thresh = 0.0001 * max(featureMap(:));
    candidateMap = featureMap > thresh;
    candidateMap = candidateMap & imregionalmax(featureMap);
    candidateMap(1:borderMargin, :) = false;
    candidateMap(end-borderMargin+1:end, :) = false;
    candidateMap(:, 1:borderMargin) = false;
    candidateMap(:, end-borderMargin+1:end) = false;
    [yCoords, xCoords] = find(candidateMap);
    
    if ~isempty(yCoords)
        responses = zeros(length(yCoords), 1);
        for i = 1:length(yCoords)
            responses(i) = featureMap(yCoords(i), xCoords(i));
        end
    end
end

if isempty(yCoords)
    keypoints = [];
    numKps = 0;
    return;
end

%% Remove duplicates
coords = [xCoords, yCoords];
[coords, uniqueIdx] = unique(coords, 'rows', 'stable');
xCoords = coords(:, 1);
yCoords = coords(:, 2);
responses = responses(uniqueIdx);

%% Sort
[responses, sortIdx] = sort(responses, 'descend');
xCoords = xCoords(sortIdx);
yCoords = yCoords(sortIdx);

%% Grid-based distribution
if nmsRadius > 0
    gridSize = nmsRadius * 2;
    numGridX = ceil(cols / gridSize);
    numGridY = ceil(rows / gridSize);
    maxPerGrid = 10;
    gridCount = zeros(numGridY, numGridX);
    
    keepIdx = false(length(xCoords), 1);
    
    for i = 1:length(xCoords)
        gx = min(ceil(xCoords(i) / gridSize), numGridX);
        gy = min(ceil(yCoords(i) / gridSize), numGridY);
        gx = max(1, gx);
        gy = max(1, gy);
        
        if gridCount(gy, gx) < maxPerGrid
            keepIdx(i) = true;
            gridCount(gy, gx) = gridCount(gy, gx) + 1;
        end
    end
    
    xCoords = xCoords(keepIdx);
    yCoords = yCoords(keepIdx);
end

numKps = min(length(xCoords), maxKeypoints);
keypoints = [xCoords(1:numKps), yCoords(1:numKps)];

end

function val = getParam(params, field, default)
    if isfield(params, field)
        val = params.(field);
    else
        val = default;
    end
end